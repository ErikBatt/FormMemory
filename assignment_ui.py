"""Browser-session staging and explicit assignment choices for historical PDFs."""

from dataclasses import dataclass, field
from hashlib import sha256
import re
from uuid import uuid4

import streamlit as st

from app_workflow import ProfileSelection, ai_message, analyze_profile_upload
from document_assignment import AssignmentError, DocumentAssignments, Suggestion
from document_ingestion import DocumentError, DocumentUpload, MAX_PDF_BYTES, upload_filename
from profile_ingestion import AnalyzedDocument
from profile_storage import ProfileStorageError
from profile_ui import profile_key, profile_options, selection


MAX_PENDING = 8
MAX_STAGED_BYTES = 64 * 1024 * 1024


@dataclass
class Pending:
    filename: str
    document: AnalyzedDocument | None = None
    duplicate: str | None = None
    suggestion: Suggestion | None = None
    manual: str | None = None
    choice_version: int = 0


@dataclass
class AssignmentBatch:
    scope: ProfileSelection
    token: str = field(default_factory=lambda: uuid4().hex)
    pending: dict[str, Pending] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.pending)

    def check(self, service: DocumentAssignments) -> None:
        if (self.scope != selection() or self.scope.identity.workspace_id != service.registry.workspace_id
                or st.session_state.get("assignment_batch") is not self):
            raise AssignmentError("This upload session is no longer active. Select the original profile and upload again.")


def _feedback(success: bool, text: str) -> None:
    st.session_state.setdefault("assignment_feedback", []).append((success, text))


def stage_uploads(service: DocumentAssignments, files, extractor) -> None:
    scope = selection()
    if scope is None or scope.identity.workspace_id != service.registry.workspace_id:
        raise AssignmentError("Choose an active profile before analyzing uploads.")
    batch = st.session_state.get("assignment_batch")
    if batch is None:
        batch = st.session_state["assignment_batch"] = AssignmentBatch(scope)
    batch.check(service)
    if len(files) > MAX_PENDING:
        st.error("Choose up to eight historical PDFs at a time.")
        return
    total = sum(len(item.document.content) for item in batch.pending.values() if item.document is not None)
    with st.spinner("Checking and analyzing historical PDFs…", show_time=True):
        for file in files:
            content = file.getvalue()
            filename = upload_filename(file.name)
            key = sha256(content).hexdigest()
            if key in batch.pending:
                continue
            if len(batch.pending) >= MAX_PENDING or total + len(content) > MAX_STAGED_BYTES or len(content) > MAX_PDF_BYTES:
                _feedback(False, f"{filename} could not be staged. Assign or discard pending files, or choose a smaller PDF.")
                continue
            try:
                owner = service.owner(key)
                if owner:
                    item = Pending(filename, duplicate=owner)
                else:
                    document = analyze_profile_upload(DocumentUpload(filename, content), extractor)
                    item = Pending(filename, document=document, suggestion=service.suggest(document.identities))
            except (DocumentError, AssignmentError, ProfileStorageError) as error:
                message = str(error)
                if message.startswith("AI extraction failed ("):
                    message = ai_message(message.removeprefix("AI extraction failed (").removesuffix(")."))
                _feedback(False, f"{filename}: {message}")
                continue
            batch.check(service)
            batch.pending[key] = item
            if item.document:
                total += len(content)


def _choose_profile(label: str, labels: dict[str, str], key: str, preferred: str | None = None) -> str | None:
    ids = list(labels)
    return st.selectbox(label, ids, index=ids.index(preferred) if preferred in labels else None,
                        placeholder="Search profile names", filter_mode="contains", format_func=labels.__getitem__,
                        key=profile_key(key))


def reassign_control(service: DocumentAssignments, document_id: str, origin: str, key: str) -> bool:
    started_in = selection()
    labels = profile_options(service.registry)
    labels.pop(origin, None)
    if not labels:
        st.caption("Create another profile to reassign this document.")
        return False
    destination = _choose_profile("New destination profile", labels, key + ":destination")
    if not st.button("Reassign document", disabled=destination is None, key=profile_key(key + ":reassign")):
        return False
    try:
        if started_in is None or started_in != selection() or started_in.identity.workspace_id != service.registry.workspace_id:
            raise AssignmentError("The active profile changed. Open the document again before reassigning it.")
        service.reassign(document_id, origin, destination)
    except (AssignmentError, ProfileStorageError) as error:
        st.error(str(error))
        return False
    _feedback(True, f"Document reassigned to {labels[destination]}.")
    return True


def review_assignments(service: DocumentAssignments) -> None:
    for success, message in st.session_state.pop("assignment_feedback", ()):
        (st.success if success else st.error)(re.sub(r"([\\`*_{}\[\]()<>#+\-.!|~:$])", r"\\\1", message))
    batch = st.session_state.get("assignment_batch")
    if not batch:
        return
    batch.check(service)
    labels = profile_options(service.registry)
    resolved = {}
    with st.expander("Review document assignments", expanded=True):
        for key, item in tuple(batch.pending.items()):
            with st.container(border=True):
                handle = f"assignment:{batch.token}:{key}"
                st.text(item.filename)
                if item.duplicate:
                    st.caption("Already stored. Reassign it explicitly to move the original.")
                    st.text(labels[item.duplicate])
                    if reassign_control(service, key, item.duplicate, handle):
                        del batch.pending[key]
                        st.rerun()
                else:
                    st.caption(item.suggestion.reason)
                    if item.document.warnings:
                        st.caption(f"{item.document.warnings} candidate details could not be verified.")
                    if not item.document.facts:
                        st.caption("This PDF can be kept as a record. It will add no reusable facts.")
                    if item.suggestion.profile_id:
                        st.text(f"Suggested: {labels[item.suggestion.profile_id]}")
                    preferred = item.manual or item.suggestion.profile_id
                    choice = _choose_profile("Assign to profile", labels, f"{handle}:pick:{item.choice_version}", preferred)
                    if choice is None:
                        st.caption("Assignment unresolved. This document will stay pending.")
                    else:
                        resolved[key] = choice
                    with st.popover("Create destination profile"):
                        with st.form(profile_key(handle + ":new")):
                            name = st.text_input("New destination name", max_chars=256)
                            create = st.form_submit_button("Create and select profile")
                        if create:
                            try:
                                batch.check(service)
                                profile = service.registry.create_profile(name)
                            except (AssignmentError, ProfileStorageError) as error:
                                st.error(str(error))
                            else:
                                item.manual = profile.profile_id
                                item.choice_version += 1
                                st.rerun()
                if st.button("Discard pending document", key=profile_key(handle + ":discard")):
                    batch.check(service)
                    del batch.pending[key]
                    st.rerun()
        if st.button("Confirm resolved assignments", type="primary", disabled=not resolved,
                     key=profile_key(f"assign:{batch.token}")):
            for key, destination in resolved.items():
                batch.check(service)
                item = batch.pending[key]
                try:
                    suggested = item.manual is None and item.suggestion.profile_id == destination
                    result = service.assign(item.document, destination, workspace_id=batch.scope.identity.workspace_id,
                                            using_suggestion=suggested)
                except (AssignmentError, ProfileStorageError) as error:
                    _feedback(False, f"{item.filename}: {error}")
                    if suggested:
                        try:
                            revised = service.suggest(item.document.identities)
                        except (AssignmentError, ProfileStorageError):
                            revised = Suggestion(None, "Saved identity evidence could not be checked. Choose a destination.")
                        if revised != item.suggestion:
                            item.suggestion = revised
                            item.choice_version += 1
                    continue
                if result.status == "different_owner":
                    item.duplicate, item.document = result.profile_id, None
                    _feedback(False, f"{item.filename} is already stored in a different profile. Use Reassign document to move it.")
                    continue
                verb = "assigned to" if result.status == "assigned" else "already stored in"
                _feedback(True, f"{item.filename} {verb} {labels[result.profile_id]}.")
                del batch.pending[key]
            st.rerun()
