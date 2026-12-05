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

    pagehead(
        "Application preferences",
        "AI Settings",
        "Choose the AI provider used to process your banking requests.",
    )

    st.write(
        "BankAssist uses three specialized agents powered "
        "by your selected AI provider. You do not need to "
        "configure a different model for each agent."
    )

    default = st.session_state.get(
        "bankassist_preferred_provider",
        DEFAULT_PROVIDER,
    )

    if default not in AVAILABLE_PROVIDERS:
        default = DEFAULT_PROVIDER

    left, right = st.columns([1.2, 1])

    with left, st.container(border=True):

        st.subheader("Preferred AI provider")

        choice = st.radio(
            "Choose a provider for new requests",
            AVAILABLE_PROVIDERS,
            index=AVAILABLE_PROVIDERS.index(default),
            format_func=lambda p: PROVIDER_LABELS.get(p, p),
            key="settings_provider_choice",
        )

        descriptions = {
            "groq": (
                "An AI inference service providing access "
                "to supported language models."
            ),
            "gemini": (
                "Google's generative AI service. "
                "BankAssist uses the model configured locally."
            ),
            "openrouter": (
                "A service providing access to language models "
                "from different model providers."
            ),
        }

        st.caption(descriptions.get(choice, ""))

        if st.button(
            "Save preference",
            type="primary",
            width="stretch",
        ):

            st.session_state.bankassist_preferred_provider = choice
            st.rerun()

        st.caption(
            "Your selection applies to new requests. "
            "Existing cases retain their original provider."
        )

    with right, st.container(border=True):

        st.subheader("Current preference")

        st.markdown(
            f"**{PROVIDER_LABELS.get(default, default)}**"
        )

        st.write(
            "BankAssist uses the same banking workflow "
            "regardless of the selected provider."
        )

        band(
            "Free-tier-only configuration guard enabled."
            if FREE_TIER_ONLY else
            "Free-tier-only guard disabled. "
            "Review your provider configuration.",
            "green" if FREE_TIER_ONLY else "amber",
        )

        st.caption(
            "Provider availability, model support and rate "
            "limits can vary. BankAssist does not automatically "
            "switch providers when an API request fails."
        )

    st.divider()

    with st.expander("Provider configuration and API information"):

        st.write(
            "Inspect whether each provider has an API key "
            "and a model configured in the local environment."
        )

        rows = []

        for provider in AVAILABLE_PROVIDERS:

            try:

                config = get_provider_config(provider)

                rows.append({
                    "Provider": PROVIDER_LABELS.get(
                        provider, provider
                    ),
                    "API key configuration": (
                        "Configured"
                        if config.get("api_key")
                        else "Missing"
                    ),
                    "Requested model": (
                        config.get("model")
                        or "Not configured"
                    ),
                })

            except (ValueError, TypeError, KeyError):

                rows.append({
                    "Provider": provider,
                    "API key configuration": "Unavailable",
                    "Requested model": "Unknown",
                })

        st.dataframe(
            rows,
            width="stretch",
            hide_index=True,
        )

        st.caption(
            "Configured means a key exists locally. "
            "It does not confirm authentication, available "
            "quota, API availability or billing status."
        )

        st.caption(
            "API keys are never displayed. "
            "This page does not perform an API connection test."
        )

        st.caption(f"Local embedding model: {EMBEDDING_MODEL}")

        st.caption(
            "The free-tier guard is a local configuration "
            "safeguard, not independent billing verification."
        )

    with st.expander("Developer diagnostics — current session"):

        st.write(
            "Technical information for inspecting the "
            "multi-agent workflow and measuring API usage."
        )

        config = st.session_state.bankassist_config

        if config is None:

            st.info(
                "Submit a banking request or run a fictional "
                "demonstration to see actual execution metrics."
            )

        else:

            state = get_case_state(
                st.session_state.bankassist_graph,
                config,
            )

            st.caption(
                f"Case: {str(state.case_id)[:8]} · "
                f"Provider: {state.provider} · "
                f"Status: {state.status}"
            )

            usage, trace = st.tabs([
                "API usage",
                "Agent execution",
            ])

            with usage:
                render_usage(state.usage)

            with trace:
                render_trace(state)

    st.caption(
        "Changing AI providers does not change the supported "
        "regulatory jurisdiction or grant access to bank accounts."
    )
