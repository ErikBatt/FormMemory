"""FormMemory's local Streamlit interface."""

from contextlib import ExitStack
from datetime import date, datetime
from hashlib import sha256
import os
from pathlib import Path
import re
import sqlite3

import streamlit as st
from pypdf import PdfReader

from ai_client import AIError
from app_workflow import ai_message, form_filename, open_profile_registry, open_workspace, prepare_form, process_uploads
from assignment_ui import reassign_control, review_assignments, stage_uploads
from document_assignment import AssignmentError, DocumentAssignments
from document_ingestion import DocumentUpload
from form_completion import reusable_fact_value
from form_review import ReviewError
from pdf_forms import PdfFormError
from pdf_preview import preview_page
from profile_ui import profile_key, select_profile, selection, verify_store


TAGLINE = "Upload what you already have. Complete what you need."
DOC_STATUS = {
    "completed": "Processed",
    "completed_with_warnings": "Processed with warnings",
    "duplicate": "Already in memory",
    "failed": "Could not process",
    "previously_failed": "Could not process",
    "pending": "Waiting to be processed",
    "processing": "Processing or interrupted",
    "in_progress": "Already processing",
    "superseded": "Processing changed. Check the saved status.",
}
FIELD_STATUS = {
    "automatic_proposal": "Filled from a source document",
    "user_confirmed": "Confirmed by you",
    "user_answer": "Entered by you",
    "user_correction": "Corrected by you",
    "optional_blank": "Optional blank",
    "not_applicable": "Not applicable",
    "human_only": "For you to sign or attest",
    "office_only": "Reserved for the form issuer",
    "preserved": "Already on the original form",
    "unsupported": "Requires manual entry",
    "skipped": "Unresolved · skipped for now",
    "conflict": "Unresolved · sources disagree",
    "missing": "Unresolved · needs an answer",
    "ambiguous": "Unresolved · needs review",
    "potentially_stale": "Unresolved · may be out of date",
}
REQUIREDNESS = {"required": "Required", "optional": "Optional", "unknown": "Unspecified"}


def literal(value) -> str:
    """Show file names and document-derived content as text rather than Markdown."""
    return re.sub(r"([\\`*_{}\[\]()<>#+\-.!|~:$])", r"\\\1", str(value))


def fact_name(label: str) -> str:
    return {"dba": "Operating name (DBA)", "email": "Email address", "employee_count": "Employee count"}.get(
        label, label.replace("_", " ").capitalize(),
    )


def field_name(label: str) -> str:
    return re.sub(r"\s*\((?:required|optional)\)\s*$", "", label, flags=re.I) or label


def date_label(value: str | None) -> str:
    if not value:
        return "Date unknown"
    try:
        parsed = date.fromisoformat(value) if len(value) == 10 else datetime.fromisoformat(value).date()
    except ValueError:
        return "Date unknown"
    return f"{parsed:%b} {parsed.day}, {parsed.year}"


def flash(kind: str, message: str) -> None:
    st.session_state["notice"] = (kind, message)
    st.rerun()


def document_error(message: str | None) -> str | None:
    if message and (match := re.fullmatch(r"AI extraction failed \(([a-z_]+)\)\.", message)):
        return ai_message(match[1])
    if message and message.startswith("The AI"):
        return "OpenAI could not finish processing this file. Please try again."
    return message


def document_status(name: str, status: str, error: str | None = None, warnings: int = 0) -> None:
    line = f"{literal(name)} · {DOC_STATUS.get(status, 'Needs attention')}"
    if warnings:
        line += " · Some details could not be verified."
    if detail := document_error(error):
        st.error(f"{line}. {literal(detail)}")
    else:
        st.caption(line)


def document_panel(store, assignments, extractor) -> None:
    profile = store.profile_identity is not None
    with st.container():
        st.subheader("Existing documents")
        st.caption("Add completed forms or records you already have." if profile
                   else "Add completed forms or records your business already has.")
        files = st.file_uploader("Drop existing documents here.", type="pdf", accept_multiple_files=True,
                                 max_upload_size=16, key=profile_key("source_upload"), label_visibility="collapsed")
        process = st.button("Process documents", type="primary", width="stretch", disabled=not files,
                            key=profile_key("process_documents"))
        if process and assignments and files:
            verify_store(store)
            stage_uploads(assignments, files, extractor)
        elif process and not profile and files:
            progress = st.progress(0, text="Preparing documents…")

            def pending_uploads():
                for index, file in enumerate(files):
                    progress.progress(index / len(files), text=f"Checking document {index + 1} of {len(files)}…")
                    yield DocumentUpload(file.name, file.getvalue())

            try:
                st.session_state["document_results"] = process_uploads(store, pending_uploads())
            finally:
                progress.empty()
    if assignments:
        st.caption("Check each destination before confirming. Analyzing a PDF does not save it to a profile.")
        review_assignments(assignments)
    documents = store.documents()
    count = sum(item.status.startswith("completed") for item in documents)
    st.caption(f"{count} {'document' if count == 1 else 'documents'} in memory")
    results = st.session_state.get("document_results", ())
    if results:
        with st.expander("Latest processing results", expanded=True):
            for result in results:
                document_status(result.filename, result.status, result.error, result.warnings)
    if documents:
        with st.expander("Previously added documents"):
            for item in documents:
                document_status(item.filename, item.status, item.error, item.warnings)


def run_preparation(store, name: str, content: bytes, matcher) -> None:
    verify_store(store)
    started_in = selection()
    previous = st.session_state.get("active_form")
    try:
        with st.spinner("Preparing the form using your saved information…", show_time=True):
            active = prepare_form(store, name, content, matcher=matcher)
    except AIError as error:
        st.error(ai_message(error.kind))
        return
    except (PdfFormError, OSError) as error:
        message = str(error) if isinstance(error, PdfFormError) else "FormMemory could not open or save this PDF. Try another copy."
        st.error(literal(message))
        return
    if selection() != started_in or st.session_state.get("active_form") is not previous:
        active.temporary.cleanup()
        st.warning("The active profile or form changed while preparation was running. The result was discarded.")
        st.stop()
    try:
        active.check_store(store)
    except ReviewError:
        active.temporary.cleanup()
        raise
    st.session_state["active_form"] = active
    st.session_state.pop("pending_form_action", None)
    if previous is not None:
        previous.temporary.cleanup()
    flash("success", "Form prepared. Review the answers and any questions below.")


def form_panel(store, matcher) -> None:
    active = st.session_state.get("active_form")
    if active:
        active.check_memory(store)
    with st.container():
        st.subheader("Forms to complete")
        st.caption("Add a fillable PDF and review what FormMemory can fill in.")
        uploaded = st.file_uploader("Drop a blank form here.", type="pdf", max_upload_size=16, key=profile_key("target_upload"),
                                    label_visibility="collapsed")
        prepare = st.button("Prepare form", type="primary", width="stretch", disabled=uploaded is None,
                            key=profile_key("prepare_form"))

    selected = None if uploaded is None else (form_filename(uploaded.name), sha256(uploaded.getvalue()).digest())
    if prepare and uploaded is not None:
        if active and selected == (active.name, active.content_hash):
            st.info("This form is already open. Continue the review below.")
        elif active and active.has_unsaved_review:
            st.session_state["pending_form_action"] = ("replace", selected)
        else:
            run_preparation(store, uploaded.name, uploaded.getvalue(), matcher)

    if active is None:
        return
    st.markdown(f"**Active form:** {literal(active.name)}")
    if active.session.draft.omitted_profile_facts:
        st.warning("Some eligible saved information was left out of this match because of the request size limit. "
                   "Check any fields that still need an answer.")
    required = [item for item in active.session.review if item.interpretation.field.requiredness == "required"
                and item.resolution not in {"human_only", "office_only"}]
    complete = len(required) - len(active.session.required_warnings)
    if required:
        st.progress(complete / len(required), text=f"{complete} of {len(required)} required fields filled")
    else:
        st.caption("This PDF identifies no required data fields.")
    remaining = active.session.remaining_question_count
    st.caption(f"{remaining} {'question' if remaining == 1 else 'questions'} remaining")

    if active.needs_refresh:
        st.warning("Saved information changed. Refresh this form before downloading it.")
        if st.button("Refresh form proposals", key=f"{active.token}:refresh"):
            st.session_state["pending_form_action"] = ("refresh", active.token)
    if st.button("Close current form", type="tertiary", key=f"{active.token}:close"):
        st.session_state["pending_form_action"] = ("close", active.token)

    pending = st.session_state.get("pending_form_action")
    if pending is None:
        return
    action, source = pending
    if source != (selected if action == "replace" else active.token):
        st.session_state.pop("pending_form_action", None)
        return
    action_label = {"replace": "Replace current form", "refresh": "Refresh and restart review", "close": "Close form"}[action]
    if active.has_unsaved_review:
        st.warning("Continuing will discard this open review. Answers already saved in memory will still be available.")
    confirm, cancel = st.columns(2)
    if cancel.button("Keep current review", key=f"{active.token}:keep"):
        st.session_state.pop("pending_form_action", None)
        st.rerun()
    if confirm.button(action_label, type="primary", key=f"{active.token}:form-action:{action}"):
        if action == "close":
            active.temporary.cleanup()
            del st.session_state["active_form"]
            st.session_state.pop("pending_form_action", None)
            flash("info", "The form was closed. Your saved business information is still available.")
        if action == "refresh":
            run_preparation(store, active.name, active.session.draft.source.read_bytes(), matcher)
        else:
            run_preparation(store, uploaded.name, uploaded.getvalue(), matcher)


def source_references(facts, *, concise=False) -> None:
    for fact in facts:
        st.caption(f"Saved as {literal(fact_name(fact.label))}")
        if fact.status == "confirmed":
            st.caption(f"{literal(fact.value)} · Confirmed by you · {date_label(fact.confirmed_at)}")
            if fact.confirmation_provenance:
                st.caption(literal(fact.confirmation_provenance))
        for source in (fact.sources[:1] if concise else fact.sources):
            st.caption(f"{literal(fact.value)} · {literal(source.filename)} · {date_label(source.document_date)} · page {source.page}")


def edit_defaults(active, item, prefix: str):
    field = item.interpretation.field.field.name
    key = f"{active.token}:{prefix}:{field}:{active.versions.get(field, 0)}"
    return field, key


def apply_edit(active, store, field: str, operation, *args, advance=False, **kwargs) -> None:
    try:
        verify_store(store)
        active.check_store(store)
        result = operation(field, *args, **kwargs)
    except ReviewError as error:
        st.error(literal(error))
        return
    active.edited(field)
    if advance:
        active.advance_question()
    if result is not None and result.reuse_note:
        flash("warning", f"Answer confirmed for this form only. {result.reuse_note}")
    if result is not None:
        if result.reusable_label:
            flash("success", "Answer confirmed and saved for future forms.")
        elif result.mapping:
            flash("success", "Answer confirmed for this form. The scoped field meaning was saved.")
        elif not result.reuse_note:
            flash("success", "Answer confirmed for this form only.")
    st.rerun()


def answer_input(item, label: str, key: str, *, value: str = "", **kwargs) -> str:
    widget = st.text_area if item.interpretation.field.multiline else st.text_input
    return widget(label, value=value, max_chars=item.interpretation.field.max_length, key=key, **kwargs)


def optional_blank(active, store, field: str, key: str) -> None:
    reason = st.text_input("Reason if not applicable (optional)", key=key + ":reason")
    if st.button("Leave optional field blank", key=key + ":blank"):
        apply_edit(active, store, field, active.session.leave_blank, not_applicable_reason=reason.strip() or None)


def keep_question_input(values, field: str, widget_key: str) -> None:
    values[field] = st.session_state[widget_key]


def questions_panel(active, store) -> None:
    session = active.session
    st.subheader("Questions")
    if store.automatic_memory_preference():
        subject = " for this profile" if store.profile_identity else ""
        st.caption(f"Reusable answers you confirm are saved automatically{subject}. Change this in Manage saved information.")
    else:
        st.caption("Confirmed answers apply to this form. Automatic memory is off for this workspace.")
    if not active.questions:
        st.success("No clarification questions remain. Check the answers before downloading.")
        return
    position = active.question_index
    total = len(active.questions)
    if total > 1:
        selected = st.selectbox("Go to question", range(total), index=position, width=380,
                                format_func=lambda index: f"{index + 1}. {field_name(active.questions[index].label)}",
                                key=f"{active.token}:go-to:{position}")
        if selected != position:
            active.question_index = selected
            st.rerun()
    question = active.questions[position]
    item = next(row for row in session.review if row.interpretation.field.field.name == question.field_id)
    field, key = edit_defaults(active, item, "assistant")
    label = field_name(question.label)
    with st.chat_message("assistant", avatar=":material/description:"):
        st.caption(f"Question {position + 1} of {total} · {session.remaining_question_count} remaining")
        st.markdown(f"**{literal(label)}** · {REQUIREDNESS[question.requiredness]}")
        st.write(literal(question.text.replace(question.label, label, 1)))
        if item.resolution == "skipped":
            st.warning("This question was skipped and is still unresolved.")
        elif item.resolution in {"user_answer", "user_correction", "user_confirmed"}:
            st.caption("Confirmed · you can edit this answer below.")
        elif item.resolution in {"optional_blank", "not_applicable"}:
            st.caption("Left blank")
        else:
            st.caption("Unanswered")
        related = item.interpretation.related_fact
        source_references((related,) if related else question.alternatives, concise=related is not None)
        values = tuple(dict.fromkeys(fact.value for fact in question.alternatives))
        if not related and question.suggested_answer and question.suggested_answer not in values:
            values = (question.suggested_answer, *values)
        chosen = None
        if values:
            suggestions = [None, *values]
            radio_key = key + ":choice"
            chosen = st.radio("Use a value from your records", suggestions,
                              index=suggestions.index(active.selected_suggestions.get(field)),
                              format_func=lambda value: "Enter my own answer" if value is None else value,
                              key=radio_key, on_change=keep_question_input,
                              args=(active.selected_suggestions, field, radio_key))
        input_key = key + ":answer"
        initial_answer = item.value or (question.suggested_answer if related else "")
        answer = chosen if chosen is not None else answer_input(
            item, "Your answer", input_key, value=active.answer_drafts.get(field, initial_answer or ""),
            on_change=keep_question_input, args=(active.answer_drafts, field, input_key),
        )
        submit, later = st.columns([2, 1])
        if submit.button("Confirm answer", key=key + ":confirm", type="primary", width="stretch"):
            apply_edit(active, store, field, active.confirm_answer, answer, store, advance=True)
        if not item.value and item.resolution != "skipped" and later.button("Skip for now", key=key + ":skip", width="stretch"):
            apply_edit(active, store, field, session.skip, advance=True)
        if question.requiredness == "optional":
            optional_blank(active, store, field, key)
        previous, following = st.columns(2)
        if previous.button("Previous question", disabled=position == 0, width="stretch", key=key + ":previous"):
            active.question_index -= 1
            st.rerun()
        if following.button("Next question", disabled=position + 1 == total, width="stretch", key=key + ":next"):
            active.question_index += 1
            st.rerun()


def field_status(item) -> str:
    if item.resolution == "automatic_proposal" and any(fact.status == "confirmed" for fact in item.interpretation.facts):
        return "Filled from information you confirmed"
    return FIELD_STATUS[item.resolution]


def review_panel(active, store) -> None:
    session = active.session
    st.subheader("Review answers")
    st.dataframe([
        {"Form field": field_name(item.interpretation.field.label),
         "Answer": ", ".join(item.value) if isinstance(item.value, tuple) else item.value or "",
         "Requirement": REQUIREDNESS[item.interpretation.field.requiredness],
         "Status": field_status(item)}
        for item in session.review
    ], hide_index=True, width="stretch", height="content", column_config={
        "Form field": st.column_config.TextColumn(width=255),
        "Answer": st.column_config.TextColumn(width=460),
        "Requirement": st.column_config.TextColumn(width=120),
        "Status": st.column_config.TextColumn(width=290),
    })
    if any(item.interpretation.field.requiredness == "unknown" and not item.value
           and item.resolution not in {"human_only", "office_only"} for item in session.review):
        st.caption("Some blank fields have unspecified requirements. Check the original form before downloading.")
    with st.expander("See sources or correct an answer"):
        rows = {item.interpretation.field.field.name: item for item in session.review}
        field = st.selectbox("Form field", list(rows), format_func=lambda field_id: field_name(rows[field_id].interpretation.field.label),
                             key=active.token + ":review_field")
        item = rows[field]
        row = item.interpretation
        _, key = edit_defaults(active, item, "review")
        st.caption(literal(item.provenance))
        source_references((row.related_fact,) if row.related_fact else row.facts)
        if not row.field.field.fillable or row.status in {"human_only", "office_only", "preserved"}:
            return
        answer = answer_input(item, "Answer for this field", key + ":answer", value=item.value or "")
        if store.automatic_memory_preference():
            st.caption("Eligible edits are saved for future forms when you confirm them.")
        if st.button("Confirm edited answer", key=key + ":save", type="primary"):
            apply_edit(active, store, field, active.confirm_answer, answer, store)
        if row.field.requiredness == "optional":
            optional_blank(active, store, field, key)


def export_panel(active, store, assignments) -> None:
    verify_store(store)
    active.check_memory(store)
    session = active.session
    st.subheader("Preview and download")
    st.caption("Review the information before signing or submitting the PDF.")
    if session.required_warnings:
        st.warning(f"{len(session.required_warnings)} required {'field is' if len(session.required_warnings) == 1 else 'fields are'} still blank. You can download a draft for review.")
        for warning in session.required_warnings:
            st.caption(literal(warning))
    prepared = active.prepared_pdf
    prepare, download = st.columns(2)
    if prepare.button("Prepare draft PDF", type="primary", disabled=active.needs_refresh or prepared is not None,
                      width="stretch", key=f"{active.token}:prepare:{active.revision}"):
        try:
            active.make_pdf(store)
        except (ReviewError, PdfFormError, OSError):
            st.error("FormMemory could not verify this PDF for download. Check the answers or try another copy of the form.")
        else:
            st.rerun()
    suffix = "DRAFT" if prepared and prepared.required_warnings else "filled"
    data = active.checked_download(assignments.registry) if assignments and prepared else active.download_bytes(store)
    download.download_button("Download PDF", data=data,
                             file_name=f"{Path(active.name).stem}-{suffix}.pdf", mime="application/pdf",
                             disabled=prepared is None, on_click="ignore", width="stretch",
                             key=f"{active.token}:download:{active.revision}")
    if prepared is None:
        with st.expander("PDF preview"):
            st.caption("Prepare the PDF to see it here.")
        return
    with st.expander("PDF preview", expanded=True, key=f"{active.token}:preview:{active.revision}",
                     on_change="rerun") as panel:
        if panel.open:
            count = len(PdfReader(prepared.path).pages)
            page = st.number_input("Page", 1, count, step=1, key=f"{active.token}:page:{active.revision}",
                                   width=125) if count > 1 else 1
            try:
                st.image(preview_page(prepared.path, page), caption=f"Page {page} of {count}", width=850)
            except PdfFormError as error:
                st.warning(literal(error))


def manage_facts(store) -> None:
    profile = store.profile_identity is not None
    facts = {fact.id: fact for fact in store.facts()}
    conflicts = store.unresolved_conflicts(list(facts.values()))
    if not facts:
        st.caption("No facts have been saved for this profile yet." if profile else "No business facts have been saved yet.")
        return
    st.dataframe([
        {"Profile information" if profile else "Business information": fact_name(fact.label), "Value": fact.value,
         "Status": " · ".join(filter(None, ({"confirmed": "Confirmed by you", "needs_review": "Needs renewed review"}
                                              .get(fact.status, "Extracted from documents"),
                                               "Needs correction before reuse" if fact.status == "confirmed"
                                               and not reusable_fact_value(fact.label, fact.value, profile=profile) else None,
                                               "Conflict needs review" if fact.label in conflicts else None)))}
        for fact in facts.values()
    ], hide_index=True, width="stretch")
    chosen = st.selectbox("Inspect a saved value", list(facts), index=None, placeholder="Choose a saved value",
                          format_func=lambda key: f"{fact_name(facts[key].label)} · {facts[key].value}", key=profile_key("inspect_fact"))
    if chosen is None:
        return
    fact = facts[chosen]
    source_references((fact,))
    if fact.status not in {"confirmed", "needs_review"}:
        st.caption("You can remove its supporting document below. Other sources may still support this value.")
        return
    key = f"manage_fact:{fact.id}:{fact.confirmed_at}"
    if fact.status == "needs_review":
        st.warning("A supporting document was removed or reassigned. Check the value before confirming it for future forms.")
    value = st.text_input("Correct the confirmed value", value=fact.value, key=profile_key(key + ":value")).strip()
    save = "Confirm this value again" if fact.status == "needs_review" else "Save confirmed correction"
    if st.button(save, key=profile_key(key + ":correct"), disabled=not value or (value == fact.value and fact.status == "confirmed")):
        verify_store(store)
        if not reusable_fact_value(fact.label, value, profile=profile):
            st.error("Enter a usable value for this field before saving it for future forms.")
            return
        if fact.label == "employee_count":
            value = value.lstrip("0") or "0"
        store.correct_confirmation(fact.id, value)
        flash("success", "The confirmed information was updated.")
    confirmed = st.checkbox("Remove this confirmation and keep its independent source evidence", key=profile_key(key + ":confirm"))
    remove = st.button("Remove confirmation", key=profile_key(key + ":remove"), disabled=not confirmed)
    if confirmed and remove:
        verify_store(store)
        store.remove_confirmation(fact.id)
        flash("success", "The confirmation was removed. Independent source evidence is still available.")


def manage_documents(store, assignments) -> None:
    documents = {item.id: item for item in store.documents()}
    if not documents:
        st.caption("No uploaded documents are stored yet.")
        return
    label = "Choose a document" if assignments else "Choose a document to remove"
    chosen = st.selectbox(label, list(documents), index=None, placeholder="Choose a document",
                          format_func=lambda key: f"{documents[key].filename} · {date_label(documents[key].document_date)}",
                          key=profile_key("remove_document_choice"))
    if chosen is None:
        return
    if assignments:
        original = store.profile_identity.profile_id
        if reassign_control(assignments, chosen, original, f"history:{chosen}"):
            st.rerun()
    st.caption("Removing this file removes its evidence. Information supported by another file or confirmed by you stays saved.")
    confirmed = st.checkbox("I understand and want to remove this document", key=profile_key(f"remove_document:{chosen}:confirm"))
    remove = st.button("Remove document", key=profile_key(f"remove_document:{chosen}:delete"), disabled=not confirmed)
    if confirmed and remove:
        verify_store(store)
        if assignments:
            try:
                assignments.remove(chosen, original)
            except AssignmentError as error:
                st.error(str(error))
                return
        else:
            store.delete_document(chosen)
        st.session_state["document_results"] = [item for item in st.session_state.get("document_results", ())
                                                if item.document_id != chosen]
        flash("success", "The document and its evidence were removed.")


def manage_mappings(store) -> None:
    mappings = {item.key: item for item in store.approved_mappings()}
    if not mappings:
        st.caption("No field meanings are saved for an issuer or form type.")
        return
    st.dataframe([
        {"Form field": item.field_label, "Meaning": fact_name(item.semantic_label), "Scope": item.scope_name,
         "Approved": date_label(item.approved_at)} for item in mappings.values()
    ], hide_index=True, width="stretch")
    chosen = st.selectbox("Choose a saved field meaning to remove", list(mappings), index=None,
                          format_func=lambda key: f"{mappings[key].field_label} · {mappings[key].scope_name}",
                          key=profile_key("remove_mapping_choice"))
    if chosen is None:
        return
    key = repr(chosen)
    confirmed = st.checkbox("Remove this saved field meaning", key=profile_key(f"remove_mapping:{key}:confirm"))
    remove = st.button("Remove field meaning", key=profile_key(f"remove_mapping:{key}:delete"), disabled=not confirmed)
    if confirmed and remove:
        verify_store(store)
        store.remove_mapping(mappings[chosen])
        flash("success", "The saved field meaning was removed.")


def workspace_panels(store, matcher, assignments, extractor) -> None:
    verify_store(store)
    notice = st.session_state.pop("notice", None)
    answer_notice = notice if (notice and notice[1].startswith("Answer confirmed")
                               and st.session_state.get("active_form") is not None) else None
    if notice and not answer_notice:
        kind, message = notice
        getattr(st, kind)(literal(message))
    with st.container(key="workflow_intake"):
        left, right = st.columns(2, gap="large")
        with left:
            document_panel(store, assignments, extractor)
        with right:
            form_panel(store, matcher)
    if active := st.session_state.get("active_form"):
        active.check_store(store)
        with st.container(key="workflow_review"):
            if answer_notice:
                kind, message = answer_notice
                getattr(st, kind)(literal(message))
            questions_panel(active, store)
            review_panel(active, store)
        with st.container(key="workflow_preview"):
            export_panel(active, store, assignments)
    st.divider()
    with st.expander("Manage saved information"):
        preference = store.automatic_memory_preference()
        field = "confirmed reusable answers" if store.profile_identity else "confirmed business answers"
        enabled = st.toggle(f"Automatically save {field}", value=preference,
                            key=profile_key(f"automatic_memory:{preference}"))
        st.caption("This workspace setting affects future confirmations. You can still review or remove saved facts below.")
        if enabled != preference:
            verify_store(store)
            store.set_automatic_memory(enabled)
            flash("success", f"Automatic memory is {'on' if enabled else 'off'} for this workspace.")
        facts, documents, mappings = st.tabs(("Profile facts" if store.profile_identity else "Business facts",
                                             "Documents", "Field meanings"))
        with facts:
            manage_facts(store)
        with documents:
            manage_documents(store, assignments)
        with mappings:
            manage_mappings(store)


def main(*, preview_matcher=None, preview_extractor=None) -> None:
    st.set_page_config(page_title="FormMemory", layout="wide")
    st.html(Path(__file__).resolve().parent / ".streamlit" / "workspace.css")
    with st.container(key="workspace_header", gap=None):
        st.title("FormMemory")
        st.markdown(TAGLINE)

    render_workspace(preview_matcher, preview_extractor)

    with st.container(key="workspace_footer", gap=None):
        st.caption("Offline preview · Fictional test data and simulated matching." if preview_matcher is not None else
                   "Demonstration prototype · Use fictional or authorized nonsensitive documents. "
                   "Processing sends relevant document and form information to OpenAI.")


def render_workspace(preview_matcher, preview_extractor) -> None:
    profile_workspace = os.environ.get("FORMMEMORY_PROFILE_WORKSPACE")
    if (preview_matcher is not None or preview_extractor is not None) and (
        not profile_workspace or not profile_workspace.startswith(("stage7m2-preview-", "stage7m3-preview-"))
    ):
        st.error("Start the offline preview with the PowerShell instructions in the README.")
        return
    try:
        with ExitStack() as resources:
            assignments = None
            if profile_workspace is None and os.environ.get("FORMMEMORY_LEGACY_MODE") == "1":
                store = resources.enter_context(open_workspace())
            else:
                registry = resources.enter_context(open_profile_registry("main" if profile_workspace is None else profile_workspace))
                active = select_profile(registry)
                if active is None:
                    return
                store = resources.enter_context(registry.open_store(active.identity.profile_id))
                assignments = DocumentAssignments(registry)
            workspace_panels(store, preview_matcher, assignments, preview_extractor or preview_matcher)
    except (OSError, sqlite3.Error, ValueError):
        st.error("FormMemory could not open saved information or complete this local action. Check the startup instructions or try restarting.")


if __name__ == "__main__":
    main()
