"""Session preferences and safe developer diagnostics. No API calls."""
import streamlit as st

from bankassist.config import (
    AVAILABLE_PROVIDERS, DEFAULT_PROVIDER, FREE_TIER_ONLY,
    EMBEDDING_MODEL, get_provider_config,
)
from bankassist.graph import get_case_state
from ui.workspace import (
    pagehead, band, PROVIDER_LABELS, initialize_workspace, render_usage, render_trace,
)


def render_settings():
    initialize_workspace()
    pagehead("AI settings", "Provider and system settings", "Manage the preferred provider and inspect actual execution diagnostics.")
    default = st.session_state.get("bankassist_preferred_provider", DEFAULT_PROVIDER)
    if default not in AVAILABLE_PROVIDERS:
        default = DEFAULT_PROVIDER
    left, right = st.columns([1, 1])
    with left:
        with st.container(border=True):
            st.subheader("Preferred provider")
            choice = st.radio("Provider for new requests", AVAILABLE_PROVIDERS,
                              index=AVAILABLE_PROVIDERS.index(default), format_func=lambda p: PROVIDER_LABELS.get(p,p))
            if st.button("Save preference", type="primary", width="stretch"):
                st.session_state.bankassist_preferred_provider = choice
                st.rerun()
            st.caption("Session preference only. Active cases retain their original provider. No automatic provider fallback.")
    with right:
        with st.container(border=True):
            st.subheader("Local configuration")
            rows = []
            for provider in AVAILABLE_PROVIDERS:
                try:
                    config = get_provider_config(provider)
                    rows.append({"Provider": PROVIDER_LABELS.get(provider,provider), "API key": "Configured" if config.get("api_key") else "Missing", "Requested model": config.get("model") or "Not configured"})
                except (ValueError, TypeError, KeyError):
                    rows.append({"Provider": provider, "API key": "Configuration unavailable", "Requested model": "Unknown"})
            st.dataframe(rows, width="stretch", hide_index=True)
            st.caption("Key presence does not verify authentication, availability or billing. Keys are never displayed.")
            band("Free-tier-only guard enabled." if FREE_TIER_ONLY else "Free-tier-only guard is disabled. Check configuration before making requests.", "green" if FREE_TIER_ONLY else "amber")
            st.caption(f"Local embeddings: {EMBEDDING_MODEL}")
    st.caption("Provider rate limits and free-model availability vary. Reported costs may be unavailable; free-tier policy is not independent billing verification.")
    st.divider()
    st.subheader("Current session diagnostics")
    config = st.session_state.bankassist_config
    if config is None:
        st.info("Start a banking request to see actual API usage and execution traces.")
        return
    state = get_case_state(st.session_state.bankassist_graph, config)
    st.caption(f"Active provider: {state.provider} · Case status: {state.status}")
    usage, trace = st.tabs(["API usage", "Execution trace"])
    with usage:
        render_usage(state.usage)
    with trace:
        render_trace(state)
