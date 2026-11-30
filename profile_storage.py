"""Workspace profile routing and explicit, recoverable legacy migration."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
import unicodedata
from uuid import uuid4

from knowledge_store import (
    KnowledgeStore, ProfileIdentity, bind_profile_identity, has_table, normalize, read_profile_identity,
)


_IDENTIFIER = re.compile(r"[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}")
_MIGRATION_VERSION = 1
_REGISTRY_SCHEMA = """
CREATE TABLE IF NOT EXISTS workspace (
    id INTEGER PRIMARY KEY CHECK (id = 1), workspace_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS profiles (
    profile_id TEXT PRIMARY KEY, display_name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS workspace_preferences (
    id INTEGER PRIMARY KEY CHECK (id = 1), automatic_memory INTEGER NOT NULL CHECK (automatic_memory IN (0, 1))
);
CREATE TABLE IF NOT EXISTS legacy_migration (
    id INTEGER PRIMARY KEY CHECK (id = 1), version INTEGER NOT NULL,
    profile_id TEXT NOT NULL, display_name TEXT NOT NULL, state TEXT NOT NULL CHECK (state IN ('pending', 'complete'))
);
CREATE TABLE IF NOT EXISTS document_owners (
    document_id TEXT PRIMARY KEY, profile_id TEXT NOT NULL REFERENCES profiles(profile_id)
);
"""


class ProfileStorageError(ValueError):
    """A profile or migration cannot be safely resolved."""


@dataclass(frozen=True)
class Profile:
    profile_id: str
    display_name: str


def _valid_id(identifier: str) -> str:
    if not isinstance(identifier, str) or not _IDENTIFIER.fullmatch(identifier):
        raise ProfileStorageError("Select a valid profile identifier.")
    return identifier


def _valid_name(name: str) -> str:
    if not isinstance(name, str) or not normalize(name) or len(name.strip()) > 256 or any(
        unicodedata.category(character) in {"Cc", "Cs"} for character in name
    ):
        raise ProfileStorageError("Enter a profile name of 1 to 256 characters without control characters.")
    return name.strip()


@contextmanager
def _storage_errors(message: str):
    try:
        yield
    except (OSError, sqlite3.Error) as exc:
        raise ProfileStorageError(message) from exc


def _direct_path(path: Path) -> Path:
    if path.resolve() != path:
        raise ProfileStorageError("A workspace storage path points outside its expected location.")
    return path


def _read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)


def _legacy_preference(db: sqlite3.Connection) -> bool | None:
    if not has_table(db, "workspace_preferences"):
        return None
    row = db.execute("SELECT automatic_memory FROM workspace_preferences WHERE business_id=1").fetchone()
    return None if row is None else bool(row[0])


class ProfileRegistry:
    """One registry per workspace. Open profile stores within this registry's lifetime."""

    def __init__(self, workspace: Path):
        with _storage_errors("The workspace profile registry could not be opened."):
            self._workspace = Path(workspace).resolve()
            self._workspace.mkdir(parents=True, exist_ok=True)
            self._profiles_dir = _direct_path(self._workspace / "profiles")
            registry_path = _direct_path(self._workspace / "profile_registry.sqlite3")
            self._db = sqlite3.connect(registry_path, timeout=5)
            self._db.row_factory = sqlite3.Row
            try:
                self._db.executescript(_REGISTRY_SCHEMA)
                with self._db:
                    self._db.execute("INSERT OR IGNORE INTO workspace VALUES (1, ?)", (uuid4().hex,))
                    self._workspace_id = _valid_id(self._db.execute("SELECT workspace_id FROM workspace").fetchone()[0])
            except BaseException:
                self._db.close()
                raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._db.close()

    @property
    def workspace_id(self) -> str:
        return self._workspace_id

    @property
    def workspace_path(self) -> Path:
        return self._workspace

    @property
    def registry_path(self) -> Path:
        return _direct_path(self._workspace / "profile_registry.sqlite3")

    def profile_path(self, profile_id: str) -> Path:
        self.get_profile(profile_id)
        path = self._database_path(profile_id)
        if not path.is_file():
            raise ProfileStorageError("The selected profile's knowledge database is missing.")
        return path

    def _database_path(self, profile_id: str) -> Path:
        return _direct_path(self._profiles_dir / _valid_id(profile_id) / "knowledge.sqlite3")

    def _identity(self, profile_id: str) -> ProfileIdentity:
        return ProfileIdentity(self._workspace_id, profile_id)

    def create_profile(self, display_name: str) -> Profile:
        profile = Profile(uuid4().hex, _valid_name(display_name))
        with _storage_errors("The profile could not be created."), self._db:
            self._db.execute("BEGIN IMMEDIATE")
            self._publish_database(profile, legacy=None)
            self._register(profile)
        return profile

    def _register(self, profile: Profile) -> None:
        self._db.execute("INSERT INTO profiles VALUES (?, ?)", (profile.profile_id, profile.display_name))

    def list_profiles(self) -> tuple[Profile, ...]:
        with _storage_errors("The profiles could not be listed."):
            profiles = [Profile(*row) for row in self._db.execute("SELECT profile_id, display_name FROM profiles")]
            return tuple(sorted(profiles, key=lambda profile: (normalize(profile.display_name), profile.profile_id)))

    def search_profiles(self, query: str) -> tuple[Profile, ...]:
        if not isinstance(query, str):
            raise ProfileStorageError("Enter text to search profile names.")
        needle = normalize(query)
        return tuple(profile for profile in self.list_profiles() if needle in normalize(profile.display_name))

    def get_profile(self, profile_id: str) -> Profile:
        with _storage_errors("The selected profile could not be read."):
            row = self._db.execute("SELECT * FROM profiles WHERE profile_id=?", (_valid_id(profile_id),)).fetchone()
            if row is None:
                raise ProfileStorageError("The selected profile was not found in this workspace.")
            return Profile(*row)

    def rename_profile(self, profile_id: str, display_name: str) -> Profile:
        with _storage_errors("The selected profile could not be renamed."), self._db:
            self._db.execute("BEGIN IMMEDIATE")
            profile = Profile(self.get_profile(profile_id).profile_id, _valid_name(display_name))
            self._db.execute("UPDATE profiles SET display_name=? WHERE profile_id=?",
                             (profile.display_name, profile.profile_id))
        return profile

    def open_store(self, profile_id: str) -> KnowledgeStore:
        profile = self.get_profile(profile_id)
        with _storage_errors("The selected profile's knowledge database could not be opened."):
            path = self._database_path(profile.profile_id)
            if not path.is_file():
                raise ProfileStorageError("The selected profile's knowledge database is missing.")
            try:
                return KnowledgeStore(path, None, profile_identity=self._identity(profile_id),
                                      workspace_preferences=self, profile_name=profile.display_name)
            except ValueError as exc:
                raise ProfileStorageError("The selected profile's knowledge database has the wrong identity.") from exc

    def _memory_setting(self) -> bool | None:
        row = self._db.execute("SELECT automatic_memory FROM workspace_preferences WHERE id=1").fetchone()
        return None if row is None else bool(row[0])

    def automatic_memory_preference(self) -> bool:
        with _storage_errors("The workspace's automatic memory setting could not be read."):
            return self._memory_setting() is not False

    def _write_memory_setting(self, enabled: bool) -> None:
        self._db.execute("""INSERT INTO workspace_preferences VALUES (1, ?)
                            ON CONFLICT(id) DO UPDATE SET automatic_memory=excluded.automatic_memory""", (int(enabled),))

    def set_automatic_memory(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise ProfileStorageError("Choose whether automatic memory is enabled.")
        with _storage_errors("The workspace's automatic memory setting could not be saved."), self._db:
            self._write_memory_setting(enabled)

    def _verify_database(self, path: Path, profile: Profile) -> bool | None:
        with closing(_read_only(path)) as db:
            try:
                identity = read_profile_identity(db)
            except ValueError as exc:
                raise ProfileStorageError("The destination database is missing its identity.") from exc
            if identity != self._identity(profile.profile_id):
                raise ProfileStorageError("The destination database has the wrong identity. It was left in place.")
            if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)] or db.execute(
                "PRAGMA foreign_key_check"
            ).fetchone() or not db.execute("SELECT 1 FROM business WHERE id=1").fetchone():
                raise ProfileStorageError("The profile database failed its integrity check.")
            return _legacy_preference(db)

    def _backup_legacy(self, source: Path, destination: Path) -> None:
        if not source.is_file():
            raise ProfileStorageError("The original single-business knowledge database was not found.")
        with closing(_read_only(source)) as original, closing(sqlite3.connect(destination)) as copy:
            original.execute("BEGIN")
            if has_table(original, "profile_identity") or not all(
                has_table(original, table) for table in ("business", "documents", "fact_values", "fact_evidence")
            ) or not original.execute("SELECT 1 FROM business WHERE id=1").fetchone():
                raise ProfileStorageError("The source is not a recognized single-business knowledge database.")
            original.backup(copy)
            copy.execute("PRAGMA journal_mode=DELETE")

    def _publish_database(self, profile: Profile, *, legacy: Path | None) -> bool | None:
        path = self._database_path(profile.profile_id)
        if path.exists() or any(path.with_name(path.name + suffix).exists() for suffix in ("-journal", "-wal", "-shm")):
            raise ProfileStorageError("The destination already contains database files. They were left in place.")
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_name(f".pending-{uuid4().hex}.sqlite3")
        staged.touch(exist_ok=False)
        try:
            if legacy is None:
                with KnowledgeStore(staged, profile.display_name):
                    pass
            else:
                self._backup_legacy(legacy, staged)
            with closing(sqlite3.connect(staged)) as db:
                bind_profile_identity(db, self._identity(profile.profile_id))
            preference = self._verify_database(staged, profile)
            # Publish on the same filesystem without replacing an existing destination.
            path.hardlink_to(staged)
            return preference
        finally:
            staged.unlink(missing_ok=True)

    def _migration_marker(self) -> sqlite3.Row | None:
        row = self._db.execute("SELECT * FROM legacy_migration WHERE id=1").fetchone()
        if row is not None and row["version"] != _MIGRATION_VERSION:
            raise ProfileStorageError("This workspace has a migration record from a different version.")
        return row

    def migrate_legacy_workspace(self, display_name: str) -> Profile:
        """Explicitly copy this workspace's legacy database into one registered profile."""
        name = _valid_name(display_name)
        with _storage_errors("The workspace migration could not finish. The original database was left in place."):
            with self._db:
                self._db.execute("BEGIN IMMEDIATE")
                if self._migration_marker() is None:
                    self._db.execute("INSERT INTO legacy_migration VALUES (1, ?, ?, ?, 'pending')",
                                     (_MIGRATION_VERSION, uuid4().hex, name))

            # Commit the reservation first so a retry keeps the same identity after an interruption.
            with self._db:
                self._db.execute("BEGIN IMMEDIATE")
                marker = self._migration_marker()
                profile = Profile(marker["profile_id"], marker["display_name"])
                path = self._database_path(profile.profile_id)
                if marker["state"] == "complete":
                    self._verify_database(path, profile)
                    return self.get_profile(profile.profile_id)

                if path.exists():
                    preference = self._verify_database(path, profile)
                else:
                    source = _direct_path(self._workspace / "knowledge.sqlite3")
                    preference = self._publish_database(profile, legacy=source)
                if preference is False or (preference is True and self._memory_setting() is None):
                    self._write_memory_setting(preference)
                self._register(profile)
                self._db.execute("UPDATE legacy_migration SET state='complete' WHERE id=1")
                return profile
