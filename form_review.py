"""Deterministic clarification, review, and explicitly approved knowledge reuse."""

from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
from typing import Literal

from credential_safety import redact_credentials
from form_completion import DraftResult, FieldReview, allows_mapping, profile_reusable_answer, reusable_fact_value
from knowledge_store import ConfirmationUpdate, FactRecord, FieldMapping, KnowledgeStore, MappingScope, StaleDocumentRevision, normalize
from pdf_forms import PdfFormError, fill_pdf, inspect_pdf
from semantic_concepts import value_key


Reuse = Literal["form_only", "business_fact"]
ExportState = Literal["incomplete_draft", "complete", "human_reviewed"]


class ReviewError(ValueError):
    """An edit, approval, or export was blocked by a review rule."""


@dataclass(frozen=True)
class MappingApproval:
    scope: MappingScope
    semantic_label: str


@dataclass(frozen=True)
class Question:
    field_id: str
    label: str
    requiredness: str
    text: str
    alternatives: tuple[FactRecord, ...]
    suggested_answer: str | None
    skipped: bool


@dataclass(frozen=True)
class ReviewEntry:
    interpretation: FieldReview
    value: str | tuple[str, ...] | None
    resolution: str
    provenance: str
    reuse: Reuse = "form_only"
    reusable_label: str | None = None
    mapping: FieldMapping | None = None
    reuse_note: str | None = None


@dataclass(frozen=True)
class ReviewExport:
    path: Path
    state: ExportState
    required_warnings: tuple[str, ...]


def _has_value(value: str | tuple[str, ...] | None) -> bool:
    return bool(value.strip()) if isinstance(value, str) else bool(value)


class FormReviewSession:
    def __init__(self, draft: DraftResult):
        self.draft = draft
        self._entries: dict[str, ReviewEntry] = {}
        for row in draft.fields:
            field = row.field.field
            status = "automatic_proposal" if row.status == "supported" else row.status
            value = row.proposed_value if row.status == "supported" else field.value
            self._entries[field.name] = ReviewEntry(row, value, status, row.explanation)
        self._approved = False
        self._committed = False

    @property
    def review(self) -> tuple[ReviewEntry, ...]:
        return tuple(self._entries.values())

    @property
    def approved(self) -> bool:
        return self._approved

    @property
    def required_warnings(self) -> tuple[str, ...]:
        return tuple(f"Required field remains unresolved: {entry.interpretation.field.label}"
                     for entry in self.review
                     if entry.interpretation.field.requiredness == "required"
                     and entry.resolution not in {"human_only", "office_only"} and not _has_value(entry.value))

    @property
    def question_queue(self) -> tuple[Question, ...]:
        questions = []
        for field_id, entry in self._entries.items():
            row = entry.interpretation
            if _has_value(entry.value) or entry.resolution in {"human_only", "office_only", "optional_blank", "not_applicable"}:
                continue
            if row.question is None and row.field.requiredness != "required" and entry.resolution != "skipped":
                continue
            suggestion = row.related_fact.value if row.related_fact else row.proposed_value
            if suggestion is None and row.status == "potentially_stale" and len(row.facts) == 1:
                suggestion = row.facts[0].value
            questions.append(Question(field_id, row.field.label, row.field.requiredness,
                                      row.question or f"How should {row.field.label} be completed?",
                                      row.facts, suggestion, entry.resolution == "skipped"))
        return tuple(sorted(questions, key=lambda question: question.skipped))

    @property
    def current_question(self) -> Question | None:
        return next((item for item in self.question_queue if not item.skipped), None)

    @property
    def remaining_question_count(self) -> int:
        return len(self.question_queue)

    def _editable(self, field_id: str) -> ReviewEntry:
        if field_id not in self._entries:
            raise ReviewError("This field is not in the review.")
        entry = self._entries[field_id]
        row = entry.interpretation
        if not row.field.field.fillable or row.status in {"human_only", "office_only", "preserved"}:
            raise ReviewError("This field is reserved for a person, already filled in the original, or unsupported.")
        return entry

    def _replace(self, field_id: str, entry: ReviewEntry) -> None:
        self._entries[field_id] = entry
        self._approved = False
        self._committed = False

    def _mapping(self, row: FieldReview, approval: MappingApproval | None) -> tuple[FieldMapping | None, str | None]:
        if approval is None:
            return None, None
        scope_names = {"issuer": self.draft.scope.issuer, "form_type": self.draft.scope.form_type}
        name = scope_names.get(approval.scope)
        if not name or not name.strip() or not allows_mapping(row.field, approval.semantic_label,
                                                             profile=self.draft.profile_identity is not None):
            return None, "The field meaning or scope could not be safely established for the approved mapping."
        return FieldMapping(approval.scope, name, row.field.field.name, row.field.label, approval.semantic_label), None

    def answer(self, field_id: str, value: str, *, reuse: Reuse = "form_only",
               mapping: MappingApproval | None = None) -> ReviewEntry:
        result = self._answer_entry(field_id, value, reuse, mapping)
        self._replace(field_id, result)
        return result

    def _answer_entry(self, field_id: str, value: str, reuse: Reuse,
                      mapping: MappingApproval | None) -> ReviewEntry:
        entry = self._editable(field_id)
        row = entry.interpretation
        if reuse not in {"form_only", "business_fact"}:
            raise ReviewError("Choose form-only use or explicit business-fact reuse.")
        value = value.strip()
        if not value:
            raise ReviewError("Enter a value or choose to leave the field unresolved.")
        if ((row.field.max_length and len(value) > row.field.max_length)
                or any(not char.isprintable() and not (row.field.multiline and char == "\n") for char in value)):
            raise ReviewError("The answer does not fit this field's text constraints.")
        approved_mapping, note = self._mapping(row, mapping)
        reusable_label = approved_mapping.semantic_label if approved_mapping else row.reusable_label
        if reuse == "business_fact" and reusable_label and self.draft.profile_identity is not None and (
            not profile_reusable_answer(reusable_label, value) or self._uses_saved_value(row, value)
            or row.status == "conflict" or approved_mapping is not None
        ):
            reuse = "form_only"
        if reuse == "business_fact" and (not reusable_label or note or
                                         (reusable_label == "employee_count" and not (value.isascii() and value.isdigit()))):
            note = note or "This answer stays on this form because its meaning or format is unclear for future reuse."
            reuse = "form_only"

        if row.proposed_value is not None:
            resolution = "user_confirmed" if value == row.proposed_value else "user_correction"
        else:
            resolution = "user_correction" if _has_value(entry.value) and value != entry.value else "user_answer"
        provenance = {"user_confirmed": "User confirmed the proposed answer on this form.",
                      "user_correction": "User corrected the answer on this form.",
                      "user_answer": "User supplied an answer on this form."}[resolution]
        return ReviewEntry(row, value, resolution, provenance, reuse,
                           reusable_label if reuse == "business_fact" else None, approved_mapping, note)

    def confirm_workspace_answer(self, field_id: str, value: str, store: KnowledgeStore, *,
                                 mapping: MappingApproval | None = None,
                                 expected_document_revision: int | None = None) -> ReviewEntry:
        """Persist an eligible human answer when the workspace has authorized it."""
        if self.draft.profile_identity is not None or store.profile_identity is not None:
            self._check_store_identity(store)
        result = self._answer_entry(field_id, value, "form_only", mapping)
        row = result.interpretation
        label = row.reusable_label
        profile = store.profile_identity is not None
        update = ()
        conflict = ()
        previous = None
        if mapping is None and label and isinstance(result.value, str) and store.automatic_memory_preference():
            if profile:
                used_saved_value = self._uses_saved_value(row, result.value)
                if row.status == "conflict" and used_saved_value:
                    conflict = row.facts
                if profile_reusable_answer(label, result.value) and (conflict or not used_saved_value):
                    prior = self._entries[field_id]
                    if prior.reusable_label == label and isinstance(prior.value, str):
                        previous = next((fact for fact in store.confirmations() if fact.label == label and
                                         fact.confirmation_provenance == self._confirmation_update(prior, label, prior.value).provenance
                                         and value_key(label, fact.value, profile=True)
                                         == value_key(label, prior.value, profile=True)), None)
                    update = (self._confirmation_update(result, label, result.value),)
            elif label == row.semantic_label and reusable_fact_value(label, result.value):
                update = (self._confirmation_update(result, label, result.value),)
        if update or result.mapping is not None:
            self._check_reuse_source(store)
            try:
                saved = store.apply_review(update, (result.mapping,) if result.mapping else (), automatic=True,
                                           expected_document_revision=expected_document_revision,
                                           new_facts_only=profile and not (conflict or previous),
                                           expected_conflict=conflict, expected_confirmation=previous)
            except StaleDocumentRevision as exc:
                raise ReviewError(str(exc)) from exc
            if saved:
                result = replace(result, reuse="business_fact", reusable_label=label)
            elif profile and update:
                result = replace(result, reuse_note="You can correct an existing fact in Manage saved information.")
        self._replace(field_id, result)
        return result

    @staticmethod
    def _uses_saved_value(row: FieldReview, value: str) -> bool:
        cited = (row.related_fact,) if row.related_fact else row.facts
        return any(value_key(fact.label, fact.value, profile=True) ==
                   value_key(fact.label, value, profile=True) for fact in cited)

    def confirm_proposal(self, field_id: str, *, reuse: Reuse = "form_only",
                         mapping: MappingApproval | None = None) -> ReviewEntry:
        entry = self._editable(field_id)
        value = entry.interpretation.proposed_value
        if entry.resolution != "automatic_proposal" or value is None:
            raise ReviewError("This field has no current automatic proposal to confirm.")
        return self.answer(field_id, value, reuse=reuse, mapping=mapping)

    def skip(self, field_id: str) -> None:
        row = self._editable(field_id).interpretation
        self._replace(field_id, ReviewEntry(row, None, "skipped", "Deferred by the user. The field remains unresolved."))

    def leave_blank(self, field_id: str, *, not_applicable_reason: str | None = None) -> None:
        row = self._editable(field_id).interpretation
        if row.field.requiredness != "optional":
            raise ReviewError("Only a field established as optional can be marked blank or not applicable.")
        if not_applicable_reason is not None and not not_applicable_reason.strip():
            raise ReviewError("Give a reason for marking this field not applicable.")
        status = "not_applicable" if not_applicable_reason is not None else "optional_blank"
        note = not_applicable_reason.strip() if not_applicable_reason is not None else "Optional blank chosen for this form."
        self._replace(field_id, ReviewEntry(row, None, status, note))

    def approve_review(self) -> None:
        if self.required_warnings:
            raise ReviewError("Resolve all required data fields before approving the review.")
        self._approved = True

    def _original_bytes(self) -> bytes:
        data = self.draft.source.read_bytes()
        if hashlib.sha256(data).digest() != self.draft.source_sha256:
            raise ReviewError("The original form changed. Start a new review with the current original.")
        return data

    def _check_store_identity(self, store: KnowledgeStore) -> None:
        if self.draft.profile_identity != store.profile_identity:
            raise ReviewError("The review belongs to a different profile.")
        if self.draft.profile_identity is None and normalize(store.business_name) != normalize(self.draft.business_name):
            raise ReviewError("The review belongs to a different business.")

    def _check_reuse_source(self, store: KnowledgeStore) -> None:
        self._check_store_identity(store)
        self._original_bytes()

    def _confirmation_update(self, entry: ReviewEntry, label: str, value: str) -> ConfirmationUpdate:
        row = entry.interpretation
        if label == "employee_count":
            value = value.lstrip("0") or "0"
        reviewed = tuple(dict.fromkeys(source.document_id for fact in row.facts if fact.label == label
                                       for source in fact.sources))
        supporting = tuple(dict.fromkeys(source.document_id for fact in row.facts if fact.label == label and (
            value_key(label, fact.value, profile=self.draft.profile_identity is not None)
            == value_key(label, value, profile=self.draft.profile_identity is not None)) for source in fact.sources))
        provenance = f"Human approval of {self.draft.source.name}, field {row.field.field.name}. {entry.provenance}"
        if self.draft.profile_identity is not None:
            filename = redact_credentials(self.draft.source.name)
            wording = redact_credentials(row.field.label)
            provenance = f'Human approval of {filename}, field “{wording}”. {entry.provenance}'
        return ConfirmationUpdate(label, value, provenance, reviewed, supporting)

    def commit_reusable_knowledge(self, store: KnowledgeStore) -> None:
        if not self._approved:
            raise ReviewError("Approve the final review before committing reusable knowledge.")
        self._check_reuse_source(store)
        if self._committed:
            return
        updates = []
        mappings = []
        for entry in self.review:
            if entry.reuse == "business_fact" and entry.reusable_label and isinstance(entry.value, str):
                updates.append(self._confirmation_update(entry, entry.reusable_label, entry.value))
            if entry.mapping is not None:
                mappings.append(entry.mapping)
        store.apply_review(tuple(updates), tuple(mappings), new_facts_only=store.profile_identity is not None)
        self._committed = True

    def _export(self, destination: str | Path, *, state: ExportState) -> ReviewExport:
        original = self._original_bytes()
        draft = state == "incomplete_draft"
        destination = Path(destination)
        if destination.exists() or destination.resolve() == self.draft.source:
            raise ReviewError("Choose a new PDF path so the original and earlier exports remain intact.")
        values = {field_id: entry.value for field_id, entry in self._entries.items()
                  if entry.resolution in {"automatic_proposal", "user_confirmed", "user_answer", "user_correction"}
                  and isinstance(entry.value, str)}
        if values or draft:
            fill_pdf(self.draft.source, destination, values, draft=draft, preserve_existing=True,
                     unresolved_required=len(self.required_warnings))
        else:
            with destination.open("xb") as file:
                file.write(original)
        expected = {field_id: entry.interpretation.field.field.value for field_id, entry in self._entries.items()}
        expected.update(values)
        if {field.name: field.value for field in inspect_pdf(destination)} != expected:
            raise PdfFormError("PDF readback did not match the reviewed fields.")
        return ReviewExport(destination, state, self.required_warnings)

    def export_current(self, destination: str | Path) -> ReviewExport:
        state = "incomplete_draft" if self.required_warnings else "complete"
        return self._export(destination, state=state)

    def export_draft(self, destination: str | Path) -> ReviewExport:
        return self._export(destination, state="incomplete_draft")

    def export_reviewed(self, destination: str | Path) -> ReviewExport:
        if not self._approved:
            raise ReviewError("A human must explicitly approve the completed review before export.")
        return self._export(destination, state="human_reviewed")
