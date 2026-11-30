"""Streamlit profile selection and the lifetime of profile-specific widgets."""

from collections import Counter
from uuid import uuid4

import streamlit as st

from app_workflow import ProfileSelection
from form_review import ReviewError
from knowledge_store import KnowledgeStore, ProfileIdentity, normalize
from profile_storage import ProfileRegistry, ProfileStorageError


def selection() -> ProfileSelection | None:
    return st.session_state.get("profile_selection")


def profile_key(name: str) -> str:
    active = selection()
    return f"{name}-{active.token}" if active else name


def verify_store(store: KnowledgeStore) -> None:
    active = selection()
    if store.profile_identity != (active.identity if active else None):
        raise ReviewError("The active profile changed. Open the form again in the correct profile.")


def _change_profile(active: ProfileSelection | None) -> None:
    old = selection()
    form = st.session_state.pop("active_form", None)
    if form:
        form.temporary.cleanup()
    for key in ("pending_form_action", "document_results", "notice", "assignment_batch", "assignment_feedback"):
        st.session_state.pop(key, None)
    for key in tuple(st.session_state):
        if (old and key.endswith(f"-{old.token}")) or (form and key.startswith(f"{form.token}:")):
            del st.session_state[key]
    st.session_state["profile_selection"] = active
    _reset_selector()


def _reset_selector() -> None:
    st.session_state["profile_selector_token"] = uuid4().hex
    st.rerun()


def profile_options(registry: ProfileRegistry) -> dict[str, str]:
    profiles = {profile.profile_id: profile for profile in registry.list_profiles()}
    name_counts = Counter(normalize(profile.display_name) for profile in profiles.values())
    return {profile.profile_id: (f"{profile.display_name} · {profile.profile_id}"
                                 if name_counts[normalize(profile.display_name)] > 1 else profile.display_name)
            for profile in profiles.values()}


def select_profile(registry: ProfileRegistry) -> ProfileSelection | None:
    active = selection()
    if active and active.identity.workspace_id != registry.workspace_id:
        _change_profile(None)

    labels = profile_options(registry)
    active_id = active.identity.profile_id if active else None
    if active_id is not None and active_id not in labels:
        _change_profile(None)

    ids = list(labels)
    choose, manage = st.columns([4, 1], vertical_alignment="bottom")
    with choose:
        requested = st.selectbox("Active profile", ids, index=ids.index(active_id) if active_id in labels else None,
                                 placeholder="Find a profile by name", disabled=not labels, filter_mode="contains",
                                 format_func=labels.__getitem__,
                                 key=f"profile_selector:{registry.workspace_id}:{st.session_state.get('profile_selector_token', '')}")

    with manage.popover("Manage profiles", width="stretch"):
        with st.form("create_profile"):
            new_name = st.text_input("New profile name", max_chars=256)
            create = st.form_submit_button("Create profile")
        if create:
            try:
                profile = registry.create_profile(new_name)
            except ProfileStorageError as error:
                st.error(str(error))
            else:
                if active is None:
                    _change_profile(ProfileSelection(ProfileIdentity(registry.workspace_id, profile.profile_id)))
                st.session_state["notice"] = ("success", "Profile created. Choose it in Active profile when you are ready.")
                _reset_selector()
        if active_id is not None:
            with st.form(profile_key("rename_profile")):
                updated = st.text_input("Active profile name", value=registry.get_profile(active_id).display_name, max_chars=256)
                rename = st.form_submit_button("Rename profile")
            if rename:
                try:
                    registry.rename_profile(active_id, updated)
                except ProfileStorageError as error:
                    st.error(str(error))
                else:
                    st.session_state["notice"] = ("success", "Profile renamed. Its saved information is still available.")
                    _reset_selector()

    if requested is not None and requested != active_id:
        replacement = ProfileSelection(ProfileIdentity(registry.workspace_id, requested))
        if active and (st.session_state.get("active_form") or st.session_state.get("assignment_batch")
                       or st.session_state.get(profile_key("source_upload"))
                       or st.session_state.get(profile_key("target_upload"))):
            st.text(f"Currently active: {labels[active_id]} · Requested: {labels[requested]}")
            warning, switch, cancel = st.columns([5, 2, 2], vertical_alignment="center")
            warning.warning("Switching profiles will discard this open form, pending uploads, and any prepared PDF. Saved information will stay in its original profile.")
            request_key = f"{active.token}:{requested}:{st.session_state.get('profile_selector_token', '')}"
            if switch.button("Switch profile", type="primary", key="switch:" + request_key):
                _change_profile(replacement)
            if cancel.button("Keep current profile", key="cancel:" + request_key):
                _reset_selector()
        else:
            _change_profile(replacement)
    if not labels:
        st.info("Create your first profile in Manage profiles to get started.")
    elif active is None:
        st.info("Select a profile to open its documents, saved information, and form tools.")
    return active
