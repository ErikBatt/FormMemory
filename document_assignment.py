"""Source-based suggestions and atomic document ownership within one workspace."""

from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import sqlite3

from knowledge_store import (
    ProfileIdentity, ensure_profile_documents, has_table, read_profile_identity, save_document_evidence,
)
from profile_ingestion import AnalyzedDocument, IdentityClue
from profile_storage import ProfileRegistry
from semantic_concepts import normalize


class AssignmentError(ValueError):
    """An assignment could not be safely made or changed."""


@dataclass(frozen=True)
class Suggestion:
    profile_id: str | None
    reason: str


@dataclass(frozen=True)
class AssignmentResult:
    profile_id: str
    status: str


def _clue_value(value: str, kind: str) -> str:
    return normalize(value) if kind == "name" else value


class DocumentAssignments:
    def __init__(self, registry: ProfileRegistry):
        self.registry = registry

    @contextmanager
    def _read_profile(self, profile_id: str):
        path = self.registry.profile_path(profile_id)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
            if read_profile_identity(db) != ProfileIdentity(self.registry.workspace_id, profile_id):
                raise AssignmentError("A profile database could not be verified. Its documents were left in place.")
            yield db

    def _find_owner(self, db: sqlite3.Connection, document_id: str) -> str | None:
        indexed = db.execute("SELECT profile_id FROM document_owners WHERE document_id=?", (document_id,)).fetchone()
        owners = []
        # Explicitly recognize documents already present in a Stage 7M.2 profile without rewriting that store.
        for profile in self.registry.list_profiles():
            with self._read_profile(profile.profile_id) as store:
                row = store.execute("SELECT status FROM documents WHERE content_hash=?", (document_id,)).fetchone()
                if row is not None:
                    if row[0] not in {"completed", "completed_with_warnings"}:
                        raise AssignmentError("An earlier copy is incomplete. Its existing assignment needs review.")
                    owners.append(profile.profile_id)
        if len(owners) > 1 or (indexed and owners != [indexed[0]]):
            raise AssignmentError("Existing copies disagree about this document’s owner. No assignment was changed.")
        return owners[0] if owners else None

    def owner(self, document_id: str) -> str | None:
        try:
            with closing(sqlite3.connect(self.registry.registry_path.as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
                # Lock a consistent view against the registry portion of an ownership commit.
                db.execute("BEGIN")
                return self._find_owner(db, document_id)
        except (sqlite3.Error, OSError) as exc:
            raise AssignmentError("The document’s existing assignment could not be checked.") from exc

    def suggest(self, clues: tuple[IdentityClue, ...]) -> Suggestion:
        try:
            with closing(sqlite3.connect(self.registry.registry_path.as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
                db.execute("BEGIN")
                db.execute("SELECT workspace_id FROM workspace").fetchone()
                return self._suggest(clues)
        except (sqlite3.Error, OSError) as exc:
            raise AssignmentError("Saved identifiers could not be checked safely.") from exc

    def _suggest(self, clues: tuple[IdentityClue, ...]) -> Suggestion:
        incoming = defaultdict(set)
        for clue in clues:
            incoming[clue.kind, clue.label].add(clue.value)
        if not incoming:
            return Suggestion(None, "The document has no clear identifying name or identifier. Choose its destination.")
        if any(len(values) != 1 for values in incoming.values()):
            return Suggestion(None, "The document reports conflicting identities. Choose its destination.")

        matches = defaultdict(set)
        contradicted = set()
        conflicting_hits = False
        try:
            for profile in self.registry.list_profiles():
                with self._read_profile(profile.profile_id) as db:
                    if not has_table(db, "identity_clues"):
                        continue
                    for (kind, label), expected in incoming.items():
                        stored = {row[0] for row in db.execute(
                            "SELECT DISTINCT value FROM identity_clues WHERE kind=? AND label=?", (kind, label))}
                        reviewed = db.execute("""SELECT f.value, r.fact_id FROM fact_values f
                            LEFT JOIN confirmation_review r ON f.id=r.fact_id
                            WHERE f.label=? AND f.confirmed_at IS NOT NULL""", (label,)).fetchall()
                        if reviewed:
                            confirmed, hold = reviewed[0]
                            current = _clue_value(confirmed, kind)
                            if hold or len(reviewed) != 1:
                                contradicted.add(profile.profile_id)
                                continue
                            if current not in expected:
                                contradicted.add(profile.profile_id)
                            stored.intersection_update({current})
                        if stored == expected:
                            matches[kind, label].add(profile.profile_id)
                        elif stored:
                            contradicted.add(profile.profile_id)
                            conflicting_hits |= bool(stored & expected)
        except (sqlite3.Error, OSError) as exc:
            raise AssignmentError("Saved identifiers could not be checked safely.") from exc

        if conflicting_hits:
            return Suggestion(None, "Saved identifiers are conflicting. Choose the intended profile.")
        if not matches:
            return Suggestion(None, "No saved profile has matching source-backed identity. Choose or create a profile.")
        eligible = set.intersection(*matches.values()) - contradicted
        if len(eligible) == 1:
            profile = next(iter(eligible))
            reason = "A source-backed identifier matches this profile." if any(kind == "identifier" for kind, _ in matches) \
                else "A source-backed name matches this profile. Check that it is the intended record."
            return Suggestion(profile, reason)
        if not eligible:
            return Suggestion(None, "Saved identifiers are conflicting or do not establish a destination. Choose a profile.")
        return Suggestion(None, "More than one profile matches the identifying details. Choose the intended profile.")

    @contextmanager
    def _transaction(self, *, destination: str | None = None, origin: str | None = None):
        paths = {"main": self.registry.registry_path}
        if origin:
            paths["origin"] = self.registry.profile_path(origin)
        if destination:
            paths["destination"] = self.registry.profile_path(destination)
        try:
            if len(set(paths.values())) != len(paths) or len({path.stat().st_dev for path in paths.values()}) != 1:
                raise AssignmentError("A safe move needs distinct local SQLite files on the same volume.")
            with closing(sqlite3.connect(paths["main"].as_uri() + "?mode=rw", uri=True, timeout=5)) as db:
                db.execute("PRAGMA foreign_keys=ON")
                for schema, path in paths.items():
                    if schema != "main":
                        db.execute(f"ATTACH DATABASE ? AS {schema}", (path.as_uri() + "?mode=rw",))
                    db.execute(f"PRAGMA {schema}.synchronous=FULL")
                actual = {name: Path(filename).resolve() for _, name, filename in db.execute("PRAGMA database_list") if filename}
                if actual != paths:
                    raise AssignmentError("The assignment databases are not the expected local files.")
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    if any(db.execute(f"PRAGMA {schema}.journal_mode").fetchone() != ("delete",)
                           or db.execute(f"PRAGMA {schema}.synchronous").fetchone() != (2,) for schema in paths):
                        raise AssignmentError("Safe assignment requires rollback journaling on every database. No assignment was changed.")
                    if db.execute("SELECT workspace_id FROM main.workspace WHERE id=1").fetchone() != (self.registry.workspace_id,):
                        raise AssignmentError("This operation belongs to a different workspace.")
                    for schema, profile_id in (("origin", origin), ("destination", destination)):
                        if profile_id:
                            if db.execute(f"SELECT workspace_id,profile_id FROM {schema}.profile_identity WHERE id=1").fetchone() != (
                                self.registry.workspace_id, profile_id
                            ):
                                raise AssignmentError("A profile database has the wrong identity. No assignment was changed.")
                            ensure_profile_documents(db, schema)
                    yield db
        except (sqlite3.Error, OSError) as exc:
            raise AssignmentError("The storage operation did not finish. No assignment changes were committed.") from exc

    def assign(self, document: AnalyzedDocument, profile_id: str, *, workspace_id: str,
               using_suggestion: bool = False) -> AssignmentResult:
        if workspace_id != self.registry.workspace_id or sha256(document.content).hexdigest() != document.document_id:
            raise AssignmentError("The staged document no longer belongs to this workspace or its upload changed.")
        with self._transaction(destination=profile_id) as db:
            owner = self._find_owner(db, document.document_id)
            if owner:
                return AssignmentResult(owner, "already_stored" if profile_id == owner else "different_owner")
            if using_suggestion and self._suggest(document.identities).profile_id != profile_id:
                raise AssignmentError("The saved identity evidence changed. Review the destination again.")
            key = document.document_id
            status = "completed_with_warnings" if document.warnings else "completed"
            date_fields = document.document_date or (None, None, None, None)
            db.execute("""INSERT INTO destination.documents (id,business_id,filename,content_hash,status,
                          document_date,date_page,date_evidence,date_source_kind,warnings) VALUES (?,1,?,?,?,?,?,?,?,?)""",
                       (key, document.filename, key, status, *date_fields, document.warnings))
            db.execute("INSERT INTO destination.document_archive VALUES (?,?)", (key, document.content))
            save_document_evidence(db, key, document.pages, document.facts, profile=True, schema="destination")
            db.executemany("INSERT INTO destination.identity_clues VALUES (?,?,?,?)",
                           [(key, clue.label, clue.value, clue.kind) for clue in document.identities if not document.identity_conflict])
            db.execute("INSERT INTO document_owners VALUES (?,?)", (key, profile_id))
            self._touch(db, "destination")
        return AssignmentResult(profile_id, "assigned")

    @staticmethod
    def _touch(db: sqlite3.Connection, schema: str) -> None:
        db.execute(f"""INSERT INTO {schema}.document_revision VALUES(1,1)
                       ON CONFLICT(id) DO UPDATE SET revision=revision+1""")
        if db.execute(f"PRAGMA {schema}.foreign_key_check").fetchone():
            raise AssignmentError("An evidence relationship could not be verified. No assignment was changed.")

    @staticmethod
    def _affected_labels(db: sqlite3.Connection, document_id: str) -> tuple[str, ...]:
        return tuple(row[0] for row in db.execute("""SELECT DISTINCT f.label FROM origin.fact_values f
                     JOIN origin.fact_evidence e ON e.fact_id=f.id WHERE e.document_id=?""", (document_id,)))

    @staticmethod
    def _invalidate_mappings(db: sqlite3.Connection, schema: str, labels: tuple[str, ...]) -> None:
        db.executemany(f"DELETE FROM {schema}.approved_field_mappings WHERE semantic_label=?", [(label,) for label in labels])

    def _remove_origin(self, db: sqlite3.Connection, document_id: str, labels: tuple[str, ...]) -> None:
        db.execute("""INSERT OR IGNORE INTO origin.confirmation_review SELECT s.fact_id
                      FROM origin.confirmation_sources s WHERE s.document_id=?""", (document_id,))
        db.executemany("""INSERT OR IGNORE INTO origin.confirmation_review SELECT f.id
                       FROM origin.fact_values f JOIN origin.confirmation_details c ON c.fact_id=f.id
                       LEFT JOIN origin.confirmation_tracking t ON t.fact_id=f.id
                       WHERE f.label=? AND f.confirmed_at IS NOT NULL AND t.fact_id IS NULL""", [(label,) for label in labels])
        self._invalidate_mappings(db, "origin", labels)
        if db.execute("DELETE FROM origin.documents WHERE id=?", (document_id,)).rowcount != 1:
            raise AssignmentError("The document no longer belongs to the expected profile.")
        db.execute("""DELETE FROM origin.fact_values WHERE confirmed_at IS NULL
                   AND NOT EXISTS (SELECT 1 FROM origin.fact_evidence WHERE fact_id=fact_values.id)""")
        self._touch(db, "origin")

    @staticmethod
    def _copy_document(db: sqlite3.Connection, key: str) -> None:
        original = db.execute("SELECT pdf FROM origin.document_archive WHERE document_id=?", (key,)).fetchone()
        if not original or sha256(original[0]).hexdigest() != key:
            raise AssignmentError("The original PDF could not be verified. Its assignment was left in place.")
        for table, column in (("documents", "id"), ("document_archive", "document_id"),
                              ("document_pages", "document_id"), ("identity_clues", "document_id")):
            db.execute(f"INSERT INTO destination.{table} SELECT * FROM origin.{table} WHERE {column}=?", (key,))
        db.execute("""INSERT OR IGNORE INTO destination.fact_values (business_id,label,value,normalized_value)
                      SELECT DISTINCT 1,f.label,f.value,f.normalized_value FROM origin.fact_values f
                      JOIN origin.fact_evidence e ON f.id=e.fact_id WHERE e.document_id=?""", (key,))
        db.execute("""INSERT INTO destination.fact_evidence
                      SELECT d.id,e.document_id,e.page,e.quotation,e.source_kind FROM origin.fact_evidence e
                      JOIN origin.fact_values f ON f.id=e.fact_id JOIN destination.fact_values d
                      ON d.label=f.label AND d.normalized_value=f.normalized_value WHERE e.document_id=?""", (key,))

    def reassign(self, document_id: str, origin: str, destination: str) -> None:
        if origin == destination or not re.fullmatch(r"[0-9a-f]{64}", document_id):
            raise AssignmentError("Choose a different destination for this document.")
        with self._transaction(origin=origin, destination=destination) as db:
            if self._find_owner(db, document_id) != origin:
                raise AssignmentError("The document is no longer assigned to that profile. Refresh and check its owner.")
            labels = self._affected_labels(db, document_id)
            self._copy_document(db, document_id)
            self._invalidate_mappings(db, "destination", labels)
            self._touch(db, "destination")
            self._remove_origin(db, document_id, labels)
            db.execute("INSERT INTO document_owners VALUES (?,?) ON CONFLICT(document_id) DO UPDATE SET profile_id=excluded.profile_id",
                       (document_id, destination))

    def remove(self, document_id: str, profile_id: str) -> None:
        with self._transaction(origin=profile_id) as db:
            if self._find_owner(db, document_id) != profile_id:
                raise AssignmentError("The original document is no longer in this profile.")
            self._remove_origin(db, document_id, self._affected_labels(db, document_id))
            db.execute("DELETE FROM document_owners WHERE document_id=?", (document_id,))
