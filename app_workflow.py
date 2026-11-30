"""Local workspace, request boundaries, and the active browser review."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from hashlib import sha256
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
from tempfile import TemporaryDirectory
from uuid import uuid4

from ai_client import AIClient, AIError
from document_ingestion import MAX_PDF_BYTES, IngestionResult, ingest_documents
from form_completion import FormMatcher, create_draft
from form_review import FormReviewSession, Question, ReviewError, ReviewExport
from knowledge_store import FormScope, KnowledgeStore, ProfileIdentity
from pdf_forms import PdfFormError, UnsupportedPdfError, inspect_pdf
from profile_storage import ProfileRegistry
from profile_ingestion import ProfileExtractor, analyze_document
from semantic_concepts import value_key


APP_DATA = Path(__file__).resolve().parent / "data" / "app"
INGEST_OUTPUT_LIMIT = 1800
MATCH_OUTPUT_LIMIT = 3000
PROFILE_MATCH_MODEL = "gpt-6.2-astra"
PROFILE_MATCH_OUTPUT_LIMIT = 4000

_AI_MESSAGES = {
    "missing_credentials": "OpenAI is not connected. Start FormMemory with your project key using the README instructions.",
    "configuration": "FormMemory could not use its OpenAI settings. Restart with the documented settings.",
    "authentication": "OpenAI could not accept the project key. Check it and restart FormMemory.",
    "permission": "This OpenAI project cannot process the request. Check the project’s access.",
    "not_found": "The configured OpenAI model is unavailable to this project. Check the project’s model access.",
    "network": "FormMemory could not reach OpenAI. Check your internet connection and try again.",
    "timeout": "Processing took too long. Please try again.",
    "rate_limit": "OpenAI is busy with too many requests. Wait a moment before trying again.",
    "service": "OpenAI is temporarily unavailable. Please try again later.",
    "insufficient_credit": "Check the OpenAI project’s available credit and spending limit.",
}


def ai_message(kind: str) -> str:
    return _AI_MESSAGES.get(kind, "OpenAI could not finish processing this file. Please try again.")


def open_workspace() -> KnowledgeStore:
    workspace = os.environ.get("FORMMEMORY_WORKSPACE", "main")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", workspace):
        raise ValueError("Invalid workspace name.")
    business = os.environ.get("FORMMEMORY_BUSINESS_NAME", "My business")
    return KnowledgeStore(APP_DATA / workspace / "knowledge.sqlite3", business)


def open_profile_registry(name: str) -> ProfileRegistry:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", name):
        raise ValueError("Invalid profile workspace name.")
    return ProfileRegistry(APP_DATA.parent / "profile-app" / name)


@dataclass(frozen=True)
class ProfileSelection:
    identity: ProfileIdentity
    token: str = field(default_factory=lambda: uuid4().hex)


def memory_snapshot(store: KnowledgeStore) -> tuple:
    return (store.document_revision(), tuple(doc.id for doc in store.documents() if doc.status.startswith("completed")),
            tuple(store.facts()), tuple(store.approved_mappings()))


@contextmanager
def _requester(output_limit: int, **client_options):
    """Create a client only when the backend needs a request for valid input."""
    client = None

    class Requester:
        error: AIError | None = None

        def structured(self, *args, **kwargs):
            nonlocal client
            try:
                if client is None:
                    client = AIClient(max_output_tokens=output_limit, max_retries=0, **client_options)
                return client.structured(*args, **kwargs)
            except AIError as error:
                self.error = error
                raise
            except ValueError:
                self.error = AIError("configuration", "OpenAI connection settings could not be used.")
                raise self.error from None

    try:
        yield Requester()
    finally:
        if client is not None:
            client.close()


def process_uploads(store: KnowledgeStore, uploads) -> list[IngestionResult]:
    with _requester(INGEST_OUTPUT_LIMIT) as extractor:
        return ingest_documents(store, extractor, uploads, retry_failed=True)


def analyze_profile_upload(upload, extractor: ProfileExtractor | None = None):
    with (_requester(INGEST_OUTPUT_LIMIT) if extractor is None else nullcontext(extractor)) as request:
        return analyze_document(request, upload)


def form_filename(name: str) -> str:
    name = PurePosixPath(name.replace("\\", "/")).name
    stem = re.sub(r'[<>:"|?*\x00-\x1f]', "_", Path(name).stem).strip(" .")[:150] or "Form"
    if re.fullmatch(r"(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])(?:\..*)?", stem, re.I):
        stem = "Form-" + stem
    return stem + ".pdf"


@dataclass
class ActiveForm:
    session: FormReviewSession
    name: str
    content_hash: bytes
    memory: tuple
    temporary: TemporaryDirectory
    token: str = field(default_factory=lambda: uuid4().hex)
    needs_refresh: bool = False
    revision: int = 0
    versions: dict[str, int] = field(default_factory=dict)
    prepared_pdf: ReviewExport | None = None
    questions: tuple[Question, ...] = field(init=False)
    question_index: int = 0
    answer_drafts: dict[str, str] = field(default_factory=dict)
    selected_suggestions: dict[str, str | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.questions = self.session.question_queue

    def advance_question(self) -> None:
        unresolved = {question.field_id: question.skipped for question in self.session.question_queue}
        indexes = (*range(self.question_index + 1, len(self.questions)), *range(self.question_index))
        pending = [index for index in indexes if self.questions[index].field_id in unresolved]
        if pending:
            self.question_index = min(pending, key=lambda index: unresolved[self.questions[index].field_id])

    def check_memory(self, store: KnowledgeStore) -> None:
        self.check_store(store)
        if memory_snapshot(store) != self.memory and not self.needs_refresh:
            self.needs_refresh = True
            self.invalidate_exports()

    def invalidate_exports(self) -> None:
        if self.prepared_pdf:
            self.prepared_pdf.path.unlink(missing_ok=True)
            self.prepared_pdf = None
        self.revision += 1

    def edited(self, field_id: str) -> None:
        self.invalidate_exports()
        self.versions[field_id] = self.versions.get(field_id, 0) + 1

    def confirm_answer(self, field_id: str, value: str, store: KnowledgeStore, *, mapping=None):
        self.check_memory(store)
        if self.needs_refresh:
            raise ReviewError("Refresh the form to use the current saved information before confirming an answer.")
        result = self.session.confirm_workspace_answer(field_id, value, store, mapping=mapping,
                                                       expected_document_revision=self.memory[0])
        self.answer_drafts.pop(field_id, None)
        self.selected_suggestions.pop(field_id, None)
        if result.reusable_label or result.mapping:
            self.memory = memory_snapshot(store)
        if result.reusable_label and any(
            item.resolution == "automatic_proposal" and item.interpretation.semantic_label == result.reusable_label
            and isinstance(item.value, str) and value_key(result.reusable_label, item.value, profile=store.profile_identity is not None)
            != value_key(result.reusable_label, value, profile=store.profile_identity is not None) for item in self.session.review
        ):
            self.needs_refresh = True
        return result

    def check_store(self, store: KnowledgeStore) -> None:
        if self.session.draft.profile_identity != store.profile_identity:
            raise ReviewError("This form belongs to a different profile. Prepare it again in the active profile.")

    def make_pdf(self, store: KnowledgeStore) -> None:
        self.check_memory(store)
        if self.needs_refresh:
            raise PdfFormError("Refresh the form using the current saved information before exporting.")
        if self.prepared_pdf is not None:
            return
        path = Path(self.temporary.name) / f"export-{self.revision}.pdf"
        try:
            self.prepared_pdf = self.session.export_current(path)
        except (OSError, ValueError):
            path.unlink(missing_ok=True)
            raise

    def download_bytes(self, store: KnowledgeStore) -> bytes:
        self.check_store(store)
        return self.prepared_pdf.path.read_bytes() if self.prepared_pdf else b""

    def checked_download(self, registry: ProfileRegistry):
        """Reopen storage on click. A browser may still show an old button in another tab."""
        identity, export, snapshot = self.session.draft.profile_identity, self.prepared_pdf, self.memory
        workspace = registry.workspace_path

        def read_current() -> bytes:
            try:
                if identity is None or export is None or self.prepared_pdf is not export or self.needs_refresh:
                    raise ReviewError("The PDF is no longer current.")
                with ProfileRegistry(workspace) as current, current.open_store(identity.profile_id) as store:
                    self.check_store(store)
                    if memory_snapshot(store) != snapshot:
                        raise ReviewError("Saved information changed. Refresh the form and prepare a new PDF.")
                    data = export.path.read_bytes()
                    if self.prepared_pdf is not export or memory_snapshot(store) != snapshot:
                        raise ReviewError("The PDF is no longer current.")
                    return data
            except (OSError, sqlite3.Error, ValueError) as exc:
                raise ReviewError("This PDF is no longer available. Refresh the form and prepare it again.") from exc

        return read_current

    @property
    def has_unsaved_review(self) -> bool:
        return self.needs_refresh or self.prepared_pdf is None or bool(self.session.required_warnings)


def prepare_form(store: KnowledgeStore, filename: str, content: bytes, scope: FormScope | None = None, *,
                 matcher: FormMatcher | None = None) -> ActiveForm:
    if len(content) > MAX_PDF_BYTES:
        raise PdfFormError("This form exceeds 16 MB. Please choose a smaller copy.")
    name = form_filename(filename)
    temp = TemporaryDirectory(prefix="formmemory-review-")
    try:
        root = Path(temp.name)
        source_dir = root / "original"
        source_dir.mkdir()
        source = source_dir / name
        source.write_bytes(content)
        try:
            fields = inspect_pdf(source)
        except UnsupportedPdfError as error:
            message = ("This PDF is locked. Please choose an unlocked copy." if str(error).startswith("Encrypted")
                       else "Choose a standard fillable PDF with editable text boxes.")
            raise PdfFormError(message) from None
        if not any(field.fillable for field in fields):
            raise PdfFormError("Choose a fillable PDF with editable text boxes.")
        if any(field.field_type == "/Sig" and field.value is not None for field in fields):
            raise PdfFormError("This PDF already has a digital signature. Please choose an unsigned copy.")
        memory = memory_snapshot(store)
        profile_matching = matcher is None and store.profile_identity is not None
        if profile_matching:
            requester = _requester(PROFILE_MATCH_OUTPUT_LIMIT, model=PROFILE_MATCH_MODEL,
                                   reasoning_effort="medium", timeout_seconds=120)
        elif matcher is None:
            requester = _requester(MATCH_OUTPUT_LIMIT)
        else:
            requester = nullcontext(matcher)
        with requester as request:
            draft = create_draft(source, root / "initial.pdf", store, request, scope=scope,
                                 semantic_autofill=profile_matching)
            if matcher is None and request.error is not None and (
                store.profile_identity is None or request.error.kind != "missing_credentials"
            ):
                raise request.error
        active = ActiveForm(FormReviewSession(draft), name, sha256(content).digest(), memory, temp)
        active.check_memory(store)
        return active
    except BaseException:
        temp.cleanup()
        raise
