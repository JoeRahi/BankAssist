"""BankAssist landing page and banking service examples."""

import streamlit as st

from bankassist.config import SUPPORTED_INTENTS
from tools.intent_search import get_intent_categories

from ui.workspace import (
    initialize_workspace,
    reset_workspace,
)


SERVICES = [
    (
        "Card payments",
        "Duplicate or unfamiliar charges",
        "💳",
        "#E7EFFB",
        "#234C82",
        "I was charged twice for the same debit card purchase. "
        "What should I do?",
        "debit_card",
    ),
    (
        "Card security",
        "Lost, stolen or compromised cards",
        "🛡",
        "#FCECE8",
        "#A44132",
        "My debit card was stolen. "
        "How can I protect my account?",
        "debit_card",
    ),
    (
        "ATM withdrawals",
        "Unrecognized cash withdrawals",
        "ATM",
        "#FFF1DA",
        "#8A540B",
        "My bank statement shows a cash withdrawal from an ATM "
        "that I did not make. What should I do?",
        "atm",
    ),
    (
        "Domestic transfers",
        "Missing or failed transfers",
        "↔",
        "#E3F3EF",
        "#087F75",
        "I transferred money, but the recipient has not received it. "
        "What should I do?",
        "domestic_transfer",
    ),
    (
        "Direct debits",
        "Unexpected account deductions",
        "▤",
        "#EEEBFA",
        "#5145A6",
        "A direct debit appeared on my account that I did not authorize. "
        "How can I report it?",
        "direct_debit",
    ),
    (
        "International transfers",
        "Problems with cross-border payments",
        "◎",
        "#E5F1F8",
        "#246384",
        "I sent an international money transfer, but the recipient "
        "has not received it. What should I do?",
        "international_transfer",
    ),
]


GENERAL_EXAMPLE = (
    "Banking knowledge",
    "Understand banking terminology",
    "📖",
    "#E3F3EF",
    "#087F75",
    "What is an IBAN?",
    "unknown",
)


def start_service(service=None):
    """Start a new banking request, optionally using an example."""

    initialize_workspace()
    reset_workspace()

    if service is not None:
        st.session_state.bankassist_starter = {
            "description": service[5],
            "payment_method": service[6],
        }

    st.session_state.bankassist_page = "Banking assistant"


def navigate_to(page):
    """Open another portal page without resetting the current case."""

    st.session_state.bankassist_page = page


def render_home():
    """Display the banking portal introduction."""

    initialize_workspace()

    # --------------------------------------------------
    # Welcome section
    # --------------------------------------------------

    st.markdown(
        """
        <div class="bank-pagehead">
            <div class="bank-kicker">Your banking support center</div>
            <h1>Welcome to BankAssist</h1>
            <p>
                Understand banking, get help with transactions,
                and explore your available options.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="bank-overview">
            <strong>How can we help you today?</strong>
            <p>
                Ask a banking question in your own words.
                BankAssist automatically selects the appropriate
                type of assistance for your request.
                You do not need to know banking regulations
                or technical terminology.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    primary, example = st.columns([1.4, 1])

    with primary:
        st.button(
            "Ask a banking question →",
            type="primary",
            width="stretch",
            on_click=start_service,
            key="home_ask_question",
        )

    with example:
        st.button(
            "Try an example: What is an IBAN?",
            width="stretch",
            on_click=start_service,
            args=(GENERAL_EXAMPLE,),
            key="home_iban_example",
        )

    st.caption(
        "Starting a new question or example replaces your current session case."
    )

    st.divider()

    # --------------------------------------------------
    # Explain the three assistance modes
    # --------------------------------------------------

    st.subheader("How can BankAssist help?")

    st.caption(
        "The assistant automatically chooses one of these three modes."
    )

    general, practical, regulatory = st.columns(3)

    with general, st.container(border=True):
        st.markdown("#### 📖 Understand banking")

        st.write(
            "Learn about banking terminology, accounts, cards, "
            "transfers and financial services."
        )

        st.markdown("**Example**")
        st.write("What is an IBAN?")

        st.caption("International general banking knowledge.")

    with practical, st.container(border=True):
        st.markdown("#### 💬 Solve a banking problem")

        st.write(
            "Receive practical guidance when you experience "
            "payment, account or transaction difficulties."
        )

        st.markdown("**Example**")
        st.write("My debit card was charged twice in Lebanon.")

        st.caption(
            "International practical assistance. "
            "Bank-specific procedures may vary."
        )

    with regulatory, st.container(border=True):
        st.markdown("#### 🛡 Investigate a dispute")

        st.write(
            "Explore official regulatory evidence, conditional "
            "findings and a dispute draft when applicable."
        )

        st.markdown("**Example**")
        st.write("My US debit card was charged twice.")

        st.caption(
            "Supported US consumer banking cases only."
        )

    st.info(
        "General and practical assistance provide educational guidance. "
        "Regulatory investigations use official US references within "
        "the system's supported scope."
    )

    st.divider()

    # --------------------------------------------------
    # Common banking services
    # --------------------------------------------------

    st.subheader("Common banking problems")

    st.caption(
        "Choose a sample question to help you describe your issue. "
        "You can edit the question before submitting it."
    )

    for start in range(0, len(SERVICES), 2):

        columns = st.columns(2)

        for column, service in zip(
            columns,
            SERVICES[start:start + 2],
        ):

            title, description, icon, background, color, _, _ = service

            with column, st.container(border=True):

                st.markdown(
                    f"""
                    <div class="bank-service">
                        <div
                            class="bank-service-icon"
                            style="background:{background};color:{color}"
                        >
                            {icon}
                        </div>
                        <div>
                            <strong>{title}</strong>
                            <small>{description}</small>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.button(
                    "Use this example →",
                    key=f"service_{title}",
                    width="stretch",
                    on_click=start_service,
                    args=(service,),
                )

    st.caption(
        "These are editable demonstration questions, "
        "not real customer records."
    )

    st.divider()

    # --------------------------------------------------
    # Explain the other portal pages
    # --------------------------------------------------

    st.subheader("Explore BankAssist")

    library, analytics, settings = st.columns(3)

    with library, st.container(border=True):

        st.markdown("#### 📚 Banking Library")

        st.write(
            "Search authentic banking intent examples and "
            "official US consumer banking references."
        )

        st.caption(
            "Use this page to explore the underlying knowledge "
            "sources rather than submit a customer request."
        )

        st.button(
            "Open banking library →",
            key="home_open_library",
            width="stretch",
            on_click=navigate_to,
            args=("Knowledge center",),
        )

    with analytics, st.container(border=True):

        st.markdown("#### 📊 Complaint Analytics")

        st.write(
            "Explore complaint categories, reported issues "
            "and response trends from real CFPB data."
        )

        st.caption(
            "US complaint statistics, not individual account "
            "records or verified bank misconduct."
        )

        st.button(
            "Explore complaint data →",
            key="home_open_analytics",
            width="stretch",
            on_click=navigate_to,
            args=("Banking insights",),
        )

    with settings, st.container(border=True):

        st.markdown("#### ⚙ AI Settings")

        st.write(
            "Choose the AI provider used to process banking "
            "questions and inspect its configuration."
        )

        st.caption(
            "You do not need to change these settings "
            "before every request."
        )

        st.button(
            "Open AI settings →",
            key="home_open_settings",
            width="stretch",
            on_click=navigate_to,
            args=("AI settings",),
        )

    st.divider()

    # --------------------------------------------------
    # Explain the multi-agent workflow
    # --------------------------------------------------

    st.subheader("How your request is handled")

    st.caption(
        "Three specialized AI agents work together "
        "before your final answer is presented."
    )

    understand, analyze, review, report = st.columns(4)

    with understand, st.container(border=True):

        st.markdown("**01 · Understand**")
        st.caption("Triage Agent")

        st.write(
            "Identifies your banking question and selects "
            "the appropriate assistance mode."
        )

    with analyze, st.container(border=True):

        st.markdown("**02 · Prepare answer**")
        st.caption("Investigator Agent")

        st.write(
            "Generates guidance or retrieves official regulatory "
            "evidence when applicable."
        )

    with review, st.container(border=True):

        st.markdown("**03 · Review**")
        st.caption("Reviewer Agent")

        st.write(
            "Checks the proposed answer for relevance, "
            "unsupported claims and safety concerns."
        )

    with report, st.container(border=True):

        st.markdown("**04 · Present result**")
        st.caption("Report finalization")

        st.write(
            "Displays the approved answer, recommended next "
            "steps and important limitations."
        )

    st.caption(
        "Automated AI review does not guarantee factual "
        "or legal correctness."
    )

    # --------------------------------------------------
    # Optional technical information
    # --------------------------------------------------

    with st.expander("About the system and its coverage"):

        try:
            categories = len(get_intent_categories())

            left, middle, right = st.columns(3)

            left.metric(
                "Banking intent categories",
                categories,
            )

            middle.metric(
                "Supported regulatory intents",
                len(SUPPORTED_INTENTS),
            )

            right.metric(
                "AI agents",
                3,
            )

        except (OSError, ValueError):

            st.warning(
                "The local intent inventory is unavailable. "
                "Check the dataset configuration."
            )

        st.caption(
            "These are system coverage counts, "
            "not measured accuracy results."
        )

        st.write(
            "BankAssist combines LangGraph, Pydantic structured "
            "outputs, semantic vector retrieval, custom banking "
            "tools and automated AI review."
        )

        st.write(
            "A controlled demonstration is available inside "
            "Ask BankAssist for inspecting the regulatory workflow, "
            "tool execution and developer diagnostics."
        )

    st.divider()

    st.caption(
        "Privacy reminder: BankAssist does not access bank accounts, "
        "make payments, verify transactions or submit disputes. "
        "Never enter passwords, account numbers, card numbers, "
        "security codes or sensitive personal information."
    )
