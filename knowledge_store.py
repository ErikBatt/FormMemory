"""Local SQLite archive and source-linked knowledge for one business."""

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, datetime
import hashlib
from pathlib import Path
import sqlite3
from time import time
from typing import Literal, Protocol
from uuid import uuid4

from credential_safety import contains_credential
from semantic_concepts import normalize, value_key


PROCESSING_LEASE_SECONDS = 300
_PROFILE_IDENTITY_SCHEMA = """
CREATE TABLE profile_identity (
    id INTEGER PRIMARY KEY CHECK (id = 1), workspace_id TEXT NOT NULL, profile_id TEXT NOT NULL
)
"""
_SCHEMA = """
CREATE TABLE IF NOT EXISTS business (
    id INTEGER PRIMARY KEY CHECK (id = 1), name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS workspace_preferences (
    business_id INTEGER PRIMARY KEY REFERENCES business(id),
    automatic_memory INTEGER NOT NULL CHECK (automatic_memory IN (0, 1))
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, business_id INTEGER NOT NULL REFERENCES business(id),
    filename TEXT NOT NULL, content_hash TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL CHECK (status IN ('pending','processing','completed','completed_with_warnings','failed')),
    uploaded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, document_date TEXT,
    date_page INTEGER, date_evidence TEXT, date_source_kind TEXT, error TEXT, warnings INTEGER NOT NULL DEFAULT 0,
    claim TEXT, lease_until REAL
);
CREATE TABLE IF NOT EXISTS document_archive (
    document_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    pdf BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS document_pages (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER NOT NULL, text TEXT NOT NULL, acroform_json TEXT NOT NULL,
    PRIMARY KEY (document_id, page)
);
CREATE TABLE IF NOT EXISTS fact_values (
    id INTEGER PRIMARY KEY, business_id INTEGER NOT NULL REFERENCES business(id),
    label TEXT NOT NULL, value TEXT NOT NULL, normalized_value TEXT NOT NULL, confirmed_at TEXT,
    UNIQUE (business_id, label, normalized_value)
);
CREATE TABLE IF NOT EXISTS fact_evidence (
    fact_id INTEGER NOT NULL REFERENCES fact_values(id) ON DELETE CASCADE,
    document_id TEXT NOT NULL, page INTEGER NOT NULL, quotation TEXT NOT NULL, source_kind TEXT NOT NULL,
    PRIMARY KEY (fact_id, document_id, page, quotation, source_kind),
    FOREIGN KEY (document_id, page) REFERENCES document_pages(document_id, page) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS evidence_by_document ON fact_evidence(document_id, page);
CREATE TABLE IF NOT EXISTS confirmation_details (
    fact_id INTEGER PRIMARY KEY REFERENCES fact_values(id) ON DELETE CASCADE,
    provenance TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reviewed_conflict_sources (
    fact_id INTEGER NOT NULL REFERENCES confirmation_details(fact_id) ON DELETE CASCADE,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    PRIMARY KEY (fact_id, document_id)
);
CREATE TABLE IF NOT EXISTS approved_field_mappings (
    business_id INTEGER NOT NULL REFERENCES business(id), scope_kind TEXT NOT NULL CHECK (scope_kind IN ('issuer','form_type')),
    scope_name TEXT NOT NULL, scope_key TEXT NOT NULL, field_id TEXT NOT NULL, field_label TEXT NOT NULL,
    label_key TEXT NOT NULL, semantic_label TEXT NOT NULL, approved_at TEXT NOT NULL,
    PRIMARY KEY (business_id, scope_kind, scope_key, field_id, label_key)
);
"""

_PROFILE_DOCUMENT_TABLES = {
    "identity_clues": """document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        label TEXT NOT NULL, value TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('identifier','name')),
        PRIMARY KEY(document_id,label,value,kind)""",
    "confirmation_tracking": "fact_id INTEGER PRIMARY KEY REFERENCES confirmation_details(fact_id) ON DELETE CASCADE",
    "confirmation_sources": """fact_id INTEGER NOT NULL REFERENCES confirmation_tracking(fact_id) ON DELETE CASCADE,
        document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE, PRIMARY KEY(fact_id,document_id)""",
    "confirmation_review": "fact_id INTEGER PRIMARY KEY REFERENCES confirmation_details(fact_id) ON DELETE CASCADE",
    "document_revision": "id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL",
}


def ensure_profile_documents(db: sqlite3.Connection, schema: Literal["main", "origin", "destination"] = "main") -> None:
    for table, definition in _PROFILE_DOCUMENT_TABLES.items():
        db.execute(f"CREATE TABLE IF NOT EXISTS {schema}.{table} ({definition})")


def save_document_evidence(db: sqlite3.Connection, document_id: str, pages, facts, *,
                           profile: bool, schema: Literal["main", "destination"] = "main") -> None:
    db.executemany(f"INSERT INTO {schema}.document_pages VALUES (?,?,?,?)",
                   [(document_id, page.page, page.text, page.acroform_json) for page in pages])
    for fact in facts:
        if any(contains_credential(text) for text in (fact.label, fact.value, fact.quotation)):
            continue
        key = value_key(fact.label, fact.value, profile=profile)
        db.execute(f"INSERT OR IGNORE INTO {schema}.fact_values (business_id,label,value,normalized_value) VALUES (1,?,?,?)",
                   (fact.label, fact.value, key))
        db.execute(f"""INSERT OR IGNORE INTO {schema}.fact_evidence
                       SELECT id,?,?,?,? FROM {schema}.fact_values WHERE business_id=1 AND label=? AND normalized_value=?""",
                   (document_id, fact.page, fact.quotation, fact.source_kind, fact.label, key))


@dataclass(frozen=True)
class ProfileIdentity:
    workspace_id: str
    profile_id: str


class WorkspacePreferences(Protocol):
    def automatic_memory_preference(self) -> bool: ...

    def set_automatic_memory(self, enabled: bool) -> None: ...


class StaleDocumentRevision(ValueError):
    """A form was reviewed against earlier document history."""


def has_table(db: sqlite3.Connection, name: str) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def read_profile_identity(db: sqlite3.Connection) -> ProfileIdentity | None:
    if not has_table(db, "profile_identity"):
        return None
    row = db.execute("SELECT workspace_id, profile_id FROM profile_identity WHERE id=1").fetchone()
    if row is None:
        raise ValueError("The profile database is missing its identity.")
    return ProfileIdentity(*row)


def bind_profile_identity(db: sqlite3.Connection, identity: ProfileIdentity) -> None:
    """Stamp a new, unpublished copy. An existing stamp cannot be replaced."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(_PROFILE_IDENTITY_SCHEMA)
        db.execute("INSERT INTO profile_identity VALUES (1, ?, ?)", (identity.workspace_id, identity.profile_id))


@dataclass(frozen=True)
class ArchivedDocument:
    id: str
    filename: str
    content_hash: str
    status: str
    uploaded_at: str
    document_date: str | None
    date_page: int | None
    date_evidence: str | None
    date_source_kind: str | None
    error: str | None
    warnings: int


@dataclass(frozen=True)
class StoredPage:
    page: int
    text: str
    acroform_json: str


@dataclass(frozen=True)
class SourceReference:
    document_id: str
    filename: str
    document_date: str | None
    page: int
    quotation: str
    source_kind: str


@dataclass(frozen=True)
class GroundedFact:
    label: str
    value: str
    page: int
    quotation: str
    source_kind: str


@dataclass(frozen=True)
class FactRecord:
    label: str
    value: str
    status: str
    confirmed_at: str | None
    sources: tuple[SourceReference, ...]
    id: int
    confirmation_provenance: str | None = None


MappingScope = Literal["issuer", "form_type"]


@dataclass(frozen=True)
class FormScope:
    """Issuer/form type explicitly supplied by the person using this form."""

    issuer: str | None = None
    form_type: str | None = None


@dataclass(frozen=True)
class FieldMapping:
    scope_kind: MappingScope
    scope_name: str
    field_id: str
    field_label: str
    semantic_label: str
    approved_at: str | None = None

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.scope_kind, normalize(self.scope_name), self.field_id, normalize(self.field_label))


@dataclass(frozen=True)
class ConfirmationUpdate:
    label: str
    value: str
    provenance: str
    # None allows a caller explicitly managing a fact to review all current evidence.
    reviewed_document_ids: tuple[str, ...] | None = None
    # None means historical or otherwise insufficient provenance. An empty tuple is documented independent entry.
    supporting_document_ids: tuple[str, ...] | None = None


def _verified_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class KnowledgeStore:
    def __init__(self, path: Path, business_name: str | None, *, profile_identity: ProfileIdentity | None = None,
                 workspace_preferences: WorkspacePreferences | None = None, profile_name: str | None = None):
        path = Path(path)
        if profile_identity is None:
            if workspace_preferences is not None:
                raise ValueError("Only a profile store can use shared workspace preferences.")
            business_name = (business_name or "").strip()
            if not business_name or len(business_name) > 256:
                raise ValueError("Provide a business name of 1 to 256 characters.")
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(path, timeout=5)
        else:
            if workspace_preferences is None:
                raise ValueError("A profile store requires its workspace preferences.")
            self._db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=5)
        self._db.row_factory = sqlite3.Row
        self._profile_identity = profile_identity
        self._workspace_preferences = workspace_preferences
        try:
            if read_profile_identity(self._db) != profile_identity:
                raise ValueError("This database does not belong to the selected profile.")
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.execute("PRAGMA secure_delete = ON")
            if profile_identity is not None and not self._db.execute("SELECT 1 FROM business WHERE id=1").fetchone():
                raise ValueError("The profile database is missing its knowledge record.")
            self._db.executescript(_SCHEMA)
            with self._db:
                if profile_identity is not None:
                    ensure_profile_documents(self._db)
                if profile_identity is None:
                    self._db.execute("INSERT OR IGNORE INTO business (id, name) VALUES (1, ?)", (business_name,))
                stored_name = self._db.execute("SELECT name FROM business WHERE id = 1").fetchone()["name"]
                if profile_identity is None and normalize(stored_name) != normalize(business_name):
                    raise ValueError("This database belongs to a different business.")
            self.business_name = stored_name
            self.profile_name = profile_name or stored_name
        except BaseException:
            self._db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._db.close()

    @property
    def profile_identity(self) -> ProfileIdentity | None:
        return self._profile_identity

    def document_revision(self) -> int:
        if self.profile_identity is None:
            return 0
        row = self._db.execute("SELECT revision FROM document_revision WHERE id=1").fetchone()
        return row[0] if row else 0

    def claim_document(self, filename: str, content: bytes, *, retry_failed: bool) -> tuple[str, str, str | None]:
        """Archive and claim once. A stale claim can be recovered on re-upload."""
        digest = hashlib.sha256(content).hexdigest()
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            row = self._db.execute("SELECT status, lease_until FROM documents WHERE id = ?", (digest,)).fetchone()
            if row is None:
                self._db.execute(
                    "INSERT INTO documents (id,business_id,filename,content_hash,status) VALUES (?,1,?,?,'pending')",
                    (digest, filename, digest),
                )
                self._db.execute("INSERT INTO document_archive VALUES (?,?)", (digest, content))
            else:
                status = row["status"]
                if status.startswith("completed"):
                    return digest, "duplicate", None
                if status == "processing" and row["lease_until"] > time():
                    return digest, "in_progress", None
                if status == "failed" and not retry_failed:
                    return digest, "previously_failed", None

            claim = uuid4().hex
            self._db.execute(
                "UPDATE documents SET status='processing', claim=?, lease_until=?, error=NULL WHERE id=?",
                (claim, time() + PROCESSING_LEASE_SECONDS, digest),
            )
        return digest, "processing", claim

    def complete_document(
        self, document_id: str, claim: str, pages: list[StoredPage], facts: list[GroundedFact],
        document_date: tuple[str, int, str, str] | None, warnings: int,
    ) -> bool:
        status = "completed_with_warnings" if warnings else "completed"
        date_fields = document_date or (None, None, None, None)
        with self._db:
            updated = self._db.execute(
                """UPDATE documents SET status=?, document_date=?, date_page=?, date_evidence=?, date_source_kind=?,
                   warnings=?, claim=NULL, lease_until=NULL WHERE id=? AND claim=?""",
                (status, *date_fields, warnings, document_id, claim),
            )
            if not updated.rowcount:
                return False
            save_document_evidence(self._db, document_id, pages, facts, profile=self.profile_identity is not None)
        return True

    def fail_document(self, document_id: str, claim: str, message: str) -> bool:
        with self._db:
            updated = self._db.execute(
                "UPDATE documents SET status='failed', error=?, claim=NULL, lease_until=NULL WHERE id=? AND claim=?",
                (message, document_id, claim),
            )
        return bool(updated.rowcount)

    def documents(self) -> list[ArchivedDocument]:
        return [ArchivedDocument(**dict(row)) for row in self._db.execute(
            """SELECT id,filename,content_hash,status,uploaded_at,document_date,date_page,date_evidence,date_source_kind,error,warnings
               FROM documents ORDER BY uploaded_at, rowid""",
        )]

    def original_pdf(self, document_id: str) -> bytes | None:
        row = self._db.execute("SELECT pdf FROM document_archive WHERE document_id=?", (document_id,)).fetchone()
        return row["pdf"] if row else None

    def pages(self, document_id: str) -> list[StoredPage]:
        return [StoredPage(**dict(row)) for row in self._db.execute(
            "SELECT page,text,acroform_json FROM document_pages WHERE document_id=? ORDER BY page", (document_id,),
        )]

    def _fact_id(self, label: str, value: str) -> int:
        normalized = value_key(label, value, profile=self.profile_identity is not None)
        self._db.execute(
            "INSERT OR IGNORE INTO fact_values (business_id,label,value,normalized_value) VALUES (1,?,?,?)",
            (label, value, normalized),
        )
        return self._db.execute(
            "SELECT id FROM fact_values WHERE business_id=1 AND label=? AND normalized_value=?", (label, normalized),
        ).fetchone()["id"]

    def record_confirmation(self, label: str, value: str) -> None:
        """Record a direct user decision after reviewing the current evidence."""
        self.apply_review((ConfirmationUpdate(label, value, "User confirmation in the knowledge store.",
                                              supporting_document_ids=()),), ())

    def _remove_confirmation(self, fact_id: int) -> bool:
        changed = self._db.execute(
            "UPDATE fact_values SET confirmed_at=NULL WHERE id=? AND confirmed_at IS NOT NULL", (fact_id,),
        ).rowcount
        if changed:
            self._db.execute("DELETE FROM confirmation_details WHERE fact_id=?", (fact_id,))
            self._db.execute("DELETE FROM fact_values WHERE id=? AND NOT EXISTS (SELECT 1 FROM fact_evidence WHERE fact_id=?)",
                             (fact_id, fact_id))
        return bool(changed)

    def _confirm(self, update: ConfirmationUpdate, timestamp: str) -> None:
        if any(contains_credential(text) for text in (update.label, update.value, update.provenance)):
            raise ValueError("Credential-like information cannot be saved as a fact.")
        fact_id = self._fact_id(update.label, update.value)
        old = self._db.execute(
            "SELECT id FROM fact_values WHERE business_id=1 AND label=? AND confirmed_at IS NOT NULL",
            (update.label,),
        ).fetchall()
        reviewed = {row["document_id"] for row in self._db.execute(
            """SELECT r.document_id FROM reviewed_conflict_sources r JOIN fact_values f ON f.id=r.fact_id
               WHERE f.business_id=1 AND f.label=? AND f.confirmed_at IS NOT NULL""", (update.label,),
        )}
        alternatives = {row["document_id"] for row in self._db.execute(
            """SELECT e.document_id FROM fact_evidence e JOIN fact_values f ON f.id=e.fact_id
               WHERE f.business_id=1 AND f.label=? AND f.id<>?""", (update.label, fact_id),
        )}
        if update.reviewed_document_ids is not None:
            reviewed.update(update.reviewed_document_ids)
            alternatives.intersection_update(reviewed)
        for row in old:
            if row["id"] != fact_id:
                self._remove_confirmation(row["id"])
        self._db.execute("UPDATE fact_values SET confirmed_at=? WHERE id=?", (timestamp, fact_id))
        self._db.execute("""INSERT INTO confirmation_details VALUES (?,?)
                            ON CONFLICT(fact_id) DO UPDATE SET provenance=excluded.provenance""",
                         (fact_id, update.provenance))
        self._db.execute("DELETE FROM reviewed_conflict_sources WHERE fact_id=?", (fact_id,))
        self._db.executemany("INSERT INTO reviewed_conflict_sources VALUES(?,?)",
                             [(fact_id, document_id) for document_id in alternatives])
        if self.profile_identity is not None:
            self._db.execute("DELETE FROM confirmation_review WHERE fact_id=?", (fact_id,))
            self._db.execute("DELETE FROM confirmation_tracking WHERE fact_id=?", (fact_id,))
            if update.supporting_document_ids is not None:
                self._db.execute("INSERT INTO confirmation_tracking VALUES (?)", (fact_id,))
                self._db.executemany("INSERT INTO confirmation_sources VALUES (?,?)",
                                     [(fact_id, document_id) for document_id in dict.fromkeys(update.supporting_document_ids)])

    def automatic_memory_preference(self) -> bool:
        if self._workspace_preferences is not None:
            return self._workspace_preferences.automatic_memory_preference()
        row = self._db.execute("SELECT automatic_memory FROM workspace_preferences WHERE business_id=1").fetchone()
        return row is None or bool(row["automatic_memory"])

    def set_automatic_memory(self, enabled: bool) -> None:
        if self._workspace_preferences is not None:
            self._workspace_preferences.set_automatic_memory(enabled)
            return
        with self._db:
            self._db.execute("""INSERT INTO workspace_preferences VALUES (1, ?)
                                ON CONFLICT(business_id) DO UPDATE SET automatic_memory=excluded.automatic_memory""",
                             (int(enabled),))

    def apply_review(self, confirmations: tuple[ConfirmationUpdate, ...], mappings: tuple[FieldMapping, ...], *,
                     automatic: bool = False, expected_document_revision: int | None = None,
                     new_facts_only: bool = False, expected_conflict: tuple[FactRecord, ...] = (),
                     expected_confirmation: FactRecord | None = None) -> bool:
        """Save explicitly approved changes together or roll all of them back."""
        labels = {}
        for item in confirmations:
            value = value_key(item.label, item.value, profile=self.profile_identity is not None)
            if not item.label.strip() or not value or not item.provenance.strip():
                raise ValueError("A confirmation needs a fact label, value, and provenance.")
            if labels.setdefault(item.label, value) != value:
                raise ValueError("The review approves different values for the same business fact.")
        for mapping in mappings:
            if mapping.scope_kind not in {"issuer", "form_type"} or not all((
                normalize(mapping.scope_name), mapping.field_id, normalize(mapping.field_label), mapping.semantic_label.strip(),
            )):
                raise ValueError("An approved mapping needs a scope, field, and semantic label.")
        timestamp = _verified_now()
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            if expected_document_revision is not None and self.document_revision() != expected_document_revision:
                raise StaleDocumentRevision("Saved documents changed. Refresh this form before confirming the answer.")
            if expected_conflict and self.unresolved_conflicts().get(expected_conflict[0].label) != expected_conflict:
                raise StaleDocumentRevision("Saved alternatives changed. Refresh this form before resolving the conflict.")
            if expected_confirmation is not None and expected_confirmation not in self.confirmations():
                raise StaleDocumentRevision("The saved answer changed. Refresh this form before correcting it.")
            if automatic and not self.automatic_memory_preference():
                confirmations = ()
            if new_facts_only:
                existing = {row["label"] for row in self._db.execute("SELECT DISTINCT label FROM fact_values")}
                confirmations = tuple(item for item in confirmations if item.label not in existing)
            for item in confirmations:
                self._confirm(item, timestamp)
            for mapping in mappings:
                scope_kind, scope_key, field_id, label_key = mapping.key
                self._db.execute(
                    """INSERT INTO approved_field_mappings VALUES (1,?,?,?,?,?,?,?,?)
                       ON CONFLICT(business_id,scope_kind,scope_key,field_id,label_key)
                       DO UPDATE SET semantic_label=excluded.semantic_label, approved_at=excluded.approved_at""",
                    (scope_kind, mapping.scope_name, scope_key, field_id, mapping.field_label, label_key,
                     mapping.semantic_label, timestamp),
                )
        return bool(confirmations)

    def confirmations(self) -> list[FactRecord]:
        return [fact for fact in self.facts() if fact.status == "confirmed"]

    def remove_confirmation(self, fact_id: int) -> bool:
        with self._db:
            return self._remove_confirmation(fact_id)

    def correct_confirmation(self, fact_id: int, value: str) -> None:
        if not normalize(value):
            raise ValueError("A corrected fact needs a value.")
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            row = self._db.execute("SELECT label FROM fact_values WHERE id=? AND confirmed_at IS NOT NULL", (fact_id,)).fetchone()
            if row is None:
                raise ValueError("There is no confirmed fact to correct.")
            self._confirm(ConfirmationUpdate(row["label"], value, "User verification in the knowledge store.",
                                             supporting_document_ids=()), _verified_now())

    def approved_mappings(self, scope: FormScope | None = None) -> list[FieldMapping]:
        query = "SELECT scope_kind,scope_name,field_id,field_label,semantic_label,approved_at FROM approved_field_mappings WHERE business_id=1"
        if scope is None:
            rows = self._db.execute(query)
        else:
            rows = self._db.execute(query + " AND ((scope_kind='issuer' AND scope_key=?) OR (scope_kind='form_type' AND scope_key=?))",
                                    (normalize(scope.issuer or ""), normalize(scope.form_type or "")))
        return [FieldMapping(**dict(row)) for row in rows]

    def correct_mapping(self, mapping: FieldMapping, semantic_label: str) -> FieldMapping:
        semantic_label = semantic_label.strip()
        if not semantic_label:
            raise ValueError("A corrected mapping needs a semantic label.")
        timestamp = _verified_now()
        with self._db:
            changed = self._db.execute(
                """UPDATE approved_field_mappings SET semantic_label=?, approved_at=?
                   WHERE business_id=1 AND scope_kind=? AND scope_key=? AND field_id=? AND label_key=?""",
                (semantic_label, timestamp, *mapping.key),
            ).rowcount
            if not changed:
                raise ValueError("There is no approved mapping to correct.")
        return replace(mapping, semantic_label=semantic_label, approved_at=timestamp)

    def remove_mapping(self, mapping: FieldMapping) -> bool:
        with self._db:
            changed = self._db.execute(
                """DELETE FROM approved_field_mappings WHERE business_id=1 AND scope_kind=? AND scope_key=?
                   AND field_id=? AND label_key=?""", mapping.key,
            ).rowcount
        return bool(changed)

    def facts(self) -> list[FactRecord]:
        grouped = {}
        pending = ("EXISTS (SELECT 1 FROM confirmation_review WHERE fact_id=f.id)"
                   if self.profile_identity is not None else "0")
        for row in self._db.execute(
            f"""SELECT f.id,f.label,f.value,f.confirmed_at,e.document_id,d.filename,d.document_date,e.page,e.quotation,e.source_kind,c.provenance,
                      {pending} AS needs_review
               FROM fact_values f LEFT JOIN fact_evidence e ON f.id=e.fact_id LEFT JOIN documents d ON e.document_id=d.id
               LEFT JOIN confirmation_details c ON c.fact_id=f.id
               ORDER BY f.label,f.id,d.document_date,d.filename,e.page,e.quotation,e.source_kind""",
        ):
            _, sources = grouped.setdefault(row["id"], (row, []))
            if row["document_id"] is not None:
                sources.append(SourceReference(*(row[key] for key in (
                    "document_id", "filename", "document_date", "page", "quotation", "source_kind",
                ))))
        return [FactRecord(row["label"], row["value"], "needs_review" if row["needs_review"] else
                           "confirmed" if row["confirmed_at"] else "candidate",
                           row["confirmed_at"], tuple(sources), row["id"], row["provenance"])
                for row, sources in grouped.values()]

    def unresolved_conflicts(self, facts: list[FactRecord] | None = None) -> dict[str, tuple[FactRecord, ...]]:
        by_label = defaultdict(list)
        for fact in self.facts() if facts is None else facts:
            by_label[fact.label].append(fact)
        unresolved = {}
        for label, alternatives in by_label.items():
            if len(alternatives) < 2:
                continue
            confirmed = [fact for fact in alternatives if fact.status == "confirmed"]
            if len(confirmed) != 1:
                unresolved[label] = tuple(alternatives)
                continue
            accepted = confirmed[0]
            reviewed = {row[0] for row in self._db.execute(
                "SELECT document_id FROM reviewed_conflict_sources WHERE fact_id=?", (accepted.id,),
            )}
            if any(source.document_id not in reviewed for fact in alternatives if fact.id != accepted.id for source in fact.sources):
                unresolved[label] = tuple(alternatives)
        return unresolved

    def delete_document(self, document_id: str) -> bool:
        """Remove the original and its evidence as one transaction."""
        with self._db:
            deleted = self._db.execute("DELETE FROM documents WHERE id=?", (document_id,))
            self._db.execute(
                """DELETE FROM fact_values WHERE confirmed_at IS NULL
                   AND NOT EXISTS (SELECT 1 FROM fact_evidence WHERE fact_id=fact_values.id)""",
            )
        return bool(deleted.rowcount)
