"""Session-local banking support portal connected to the existing LangGraph backend."""
from datetime import date
from html import escape
import streamlit as st
from langchain_core.messages import AIMessage, ToolMessage

from bankassist.config import AVAILABLE_PROVIDERS, DEFAULT_PROVIDER
from bankassist.schemas import CaseInput, CaseContext
from bankassist.graph import (
    build_graph,
    start_case,
    start_followup,
    resume_case,
    get_case_state,
    get_pending_questions,
)
from bankassist.privacy import PRIVACY_NOTICE, screen_text, get_urgent_actions
from bankassist.usage import summarize_usage
from bankassist.messages import message_to_record
from main import create_demo_case

PROVIDER_LABELS = {"groq": "Groq", "gemini": "Google Gemini", "openrouter": "OpenRouter"}
METHODS = ["unknown", "debit_card", "credit_card", "atm", "direct_debit",
           "domestic_transfer", "international_transfer", "other"]
STATUSES = ["unknown", "posted", "pending", "failed", "declined", "not_applicable"]
LABELS = {
    "US": "United States",
    "OTHER": "Outside the US",
    "UNKNOWN": "Not sure / not specified",
    "unknown": "Not sure / not specified",
    "consumer": "Personal / household",
    "business": "Business",
    "atm": "ATM withdrawal",
    "not_applicable": "Not applicable",
    "general": "General banking assistance",
    "practical": "Practical banking assistance",
    "regulatory": "Regulatory investigation",
}
INTENTS = {"card_payment_not_recognised": "Unrecognized card payment",
           "transaction_charged_twice": "Duplicate payment", "compromised_card": "Compromised card",
           "lost_or_stolen_card": "Lost or stolen card", "cash_withdrawal_not_recognised": "Unrecognized ATM withdrawal",
           "direct_debit_payment_not_recognised": "Unrecognized direct debit",
           "transfer_not_received_by_recipient": "Missing transfer", "failed_transfer": "Failed transfer",
           "unknown": "Not yet identified", "out_of_domain": "Outside banking scope"}
STATUS_STYLE = {
    "completed": (
        "Assistance completed", "#E8F5ED", "#19724C"
    ),
    "awaiting_clarification": (
        "Information needed", "#FFF1DA", "#8A540B"
    ),
    "incomplete": (
        "Assistance incomplete", "#FFF1DA", "#8A540B"
    ),
    "referred": (
        "Referred", "#E9EFF8", "#234C82"
    ),
    "in_progress": (
        "In progress", "#E9EFF8", "#234C82"
    ),
    "new": (
        "New request", "#E9EFF8", "#234C82"
    ),
}

def readable(value):
    return LABELS.get(value, str(value).replace("_", " ").capitalize())


def select_field(label, choices, current, key):
    return st.selectbox(label, choices, index=choices.index(current), format_func=readable, key=key)


def optional_boolean(label, current, key):
    choices = [None, True, False]
    return st.selectbox(label, choices, index=choices.index(current), key=key,
                        format_func=lambda v: "Not sure" if v is None else "Yes" if v else "No")


def pagehead(kicker, title, subtitle):
    st.markdown(f'<div class="bank-pagehead"><div class="bank-kicker">{escape(kicker)}</div>'
                f'<h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>', unsafe_allow_html=True)


def panelhead(number, title, subtitle, bg="#E3F3EF", color="#087F75"):
    st.markdown(f'<div class="bank-panelhead"><span style="background:{bg};color:{color}">{escape(number)}</span>'
                f'<div><strong>{escape(title)}</strong><small>{escape(subtitle)}</small></div></div>',
                unsafe_allow_html=True)


def band(text, tone="gray"):
    st.markdown(f'<div class="bank-band {tone}">{escape(str(text))}</div>', unsafe_allow_html=True)


def initialize_workspace():
    if "bankassist_graph" not in st.session_state:
        st.session_state.bankassist_graph = build_graph()
    if "bankassist_config" not in st.session_state:
        st.session_state.bankassist_config = None
    if "bankassist_demo" not in st.session_state:
        st.session_state.bankassist_demo = False
    if "bankassist_form_version" not in st.session_state:
        st.session_state.bankassist_form_version = 0
    if "bankassist_previous_cases" not in st.session_state:

        st.session_state.bankassist_previous_cases = []

def reset_workspace():

    # Remove widget data from the previous conversation.
    for key in list(st.session_state.keys()):

        if key.startswith((
            "ba_new_",
            "ba_clarify_",
            "ba_mode_",
            "ba_form_",
            "ba_follow_",
            "new_",
            "clarify_",
            "description_",
            "case_mode_",
            "new_case_form_",
        )):

            st.session_state.pop(key, None)

    st.session_state.pop("bankassist_starter", None)
    st.session_state.bankassist_graph = build_graph()
    st.session_state.bankassist_config = None
    st.session_state.bankassist_demo = False
    st.session_state.bankassist_form_version += 1
    st.session_state.bankassist_previous_cases = []
    st.session_state.pop("bankassist_consent_provider", None)

    st.session_state.pop("bankassist_fictional_conversation", None)

def render_context_fields(context: CaseContext, prefix: str) -> dict:
    """Collect optional country and confirmed banking context."""

    country_code = st.text_input(
        "Country code (optional)",
        value=context.country_code or "",
        max_chars=2,
        placeholder="LB, US, FR, GB...",
        key=prefix+"_country",
        help="Enter a two-letter country code if relevant.",
    ).strip().upper() or None

    st.caption(
        "Country does not automatically determine "
        "the applicable regulatory jurisdiction."
    )

    a, b = st.columns(2)

    with a:
        jurisdiction = select_field(
            "Regulatory jurisdiction",
            ["UNKNOWN", "US", "OTHER"],
            context.jurisdiction,
            prefix+"_jurisdiction",
        )

        method = select_field(
            "Payment method",
            METHODS,
            context.payment_method,
            prefix+"_method",
        )

    with b:
        purpose = select_field(
            "Account use",
            ["unknown", "consumer", "business"],
            context.account_purpose,
            prefix+"_purpose",
        )

        status = select_field(
            "Transaction status",
            STATUSES,
            context.transaction_status,
            prefix+"_status",
        )

    values = {
        "country_code": country_code,
        "jurisdiction": jurisdiction,
        "account_purpose": purpose,
        "payment_method": method,
        "transaction_status": status,
    }


    with st.container():
        st.divider()
        st.markdown("**Further transaction information**")
        st.caption("Leave these fields empty unless relevant.")
        
        a, b = st.columns(2)
        
        with a:
            amount = st.text_input("Disputed amount", value=str(context.amount) if context.amount is not None else "", max_chars=24, key=prefix+"_amount")
            values["amount"] = amount.strip() or None
        with b:
            currency = st.text_input("Currency (e.g. USD)", value=context.currency or "", max_chars=3, key=prefix+"_currency")
            values["currency"] = currency.strip().upper() or None
        date_fields = [("transaction_on", "Transaction date"), ("discovered_on", "Date discovered"),
                       ("first_statement_sent_on", "First statement sent date"), ("notice_received_on", "Date bank received notice"),
                       ("transfer_expected_on", "Expected transfer date"), ("transfer_received_on", "Actual receipt date")]
        for field, label in date_fields:
            values[field] = st.date_input(label, value=getattr(context, field), min_value=date(1900,1,1),
                                          max_value=date(2100,12,31), format="YYYY-MM-DD", key=prefix+"_"+field)
        for field, label in [("authorized", "Did you authorize the transaction?"), ("bank_contacted", "Have you contacted the bank?"),
                             ("card_lost_or_stolen", "Was the card lost or stolen?"), ("card_still_in_possession", "Is the card still with you?"),
                             ("transfer_received", "Was the transfer received?")]:
            values[field] = optional_boolean(label, getattr(context, field), prefix+"_"+field)
        st.caption("Leave unknown unless the ordinary periodic statement scenario is explicitly confirmed.")
        values["ordinary_statement_rule_confirmed"] = optional_boolean("Ordinary statement scenario confirmed?", context.ordinary_statement_rule_confirmed, prefix+"_ordinary")
    return values


def render_new_case():

    version = st.session_state.bankassist_form_version
    prefix = f"ba_new_{version}"

    starter = st.session_state.get(
        "bankassist_starter", {}
    )

    pagehead(
        "Banking support",
        "Ask BankAssist",
        "Ask a banking question or describe a problem. "
        "We automatically select the appropriate assistance.",
    )

    mode = st.radio(
        "What would you like to do?",
        ["Banking assistance", "Controlled demonstration"],
        format_func=lambda value: {
            "Banking assistance": "Ask a banking question",
            "Controlled demonstration": "Run a fictional demonstration",
        }[value],
        horizontal=True,
        key=f"ba_mode_{version}",
    )

    demo = mode == "Controlled demonstration"

    default = st.session_state.get(
        "bankassist_preferred_provider",
        DEFAULT_PROVIDER,
    )

    if default not in AVAILABLE_PROVIDERS:
        default = DEFAULT_PROVIDER

    with st.form(f"ba_form_{version}_{demo}"):

        if demo:

            demo_case = create_demo_case()
            c = demo_case.context

            band(
                "University project demonstration — "
                "not a real customer record.",
                "indigo",
            )

            st.subheader("Sample debit card dispute")

            st.write(demo_case.description)

            a, b, d = st.columns(3)

            a.metric("Country", "United States")

            b.metric(
                "Disputed amount",
                f"{c.amount} {c.currency}",
            )

            d.metric(
                "Payment method",
                readable(c.payment_method),
            )

            st.caption(
                "This fictional case demonstrates official "
                "regulatory retrieval, automated review, "
                "timeline assessment and dispute drafting."
            )

            with st.expander("View sample case information"):
                st.json(c.model_dump(mode="json"))

        else:

            st.subheader("What can we help you with?")

            description = st.text_area(
                "Your banking question",
                value=starter.get("description", ""),
                height=150,
                max_chars=4000,
                placeholder="Type your question here...",
                key=prefix+"_description",
                label_visibility="collapsed",
            )

            st.caption(
                "Examples: What is an IBAN? · "
                "Why is my transfer pending? · "
                "My card was charged twice."
            )

            st.caption(
                "You can ask a general question without "
                "providing any account or transaction details."
            )

            with st.expander(
                "Additional banking details (optional)",
                expanded=False,
            ):

                st.write(
                    "Complete these fields only if they are "
                    "relevant to your banking problem."
                )

                context_values = render_context_fields(
                    CaseContext(
                        payment_method=starter.get(
                            "payment_method", "unknown"
                        )
                    ),
                    prefix,
                )

        st.divider()

        st.caption(
            "Preferred AI provider: "
            + PROVIDER_LABELS.get(default, default)
            + " · Manage your preference in AI Settings."
        )

        with st.expander("Change AI provider for this request"):

            provider = st.selectbox(
                "AI provider",
                AVAILABLE_PROVIDERS,
                index=AVAILABLE_PROVIDERS.index(default),
                format_func=lambda v: PROVIDER_LABELS[v],
                key=prefix+"_provider_"+str(demo),
            )

        st.divider()

        st.markdown("**Privacy and consent**")

        band(
            "Never enter account numbers, card numbers, "
            "passwords, PINs or sensitive personal information.",
            "amber",
        )

        with st.expander("How your information is handled"):

            st.write(PRIVACY_NOTICE)

            st.caption(
                "BankAssist provides international banking "
                "guidance and specialized US regulatory assistance. "
                "It does not access your bank account or submit disputes."
            )

        consent = st.checkbox(
            "I consent to sending non-sensitive questions "
            "and relevant conversation context to the "
            "selected external AI provider during this conversation.",
            key=prefix+"_consent_"+str(demo),
        )

        submitted = st.form_submit_button(
            "Run controlled demonstration"
            if demo else "Get banking assistance →",
            type="primary",
            width="stretch",
        )


    if not submitted:
        return

    if not consent:

        st.warning(
            "Please confirm consent before continuing."
        )

        return

    try:

        if demo:

            case = demo_case

        else:

            screened = screen_text(description)

            if screened.blocked:

                st.error(
                    "Enter a valid banking question or "
                    "description without sensitive "
                    "or unsafe information."
                )

                return

            context = CaseContext.model_validate(
                context_values
            )

            case = CaseInput(
                description=screened.safe_text,
                context=context,
            )

        for action in get_urgent_actions(
            case.description,
            case.context,
        ):

            st.warning(action)

        with st.spinner(
            "Understanding and reviewing your banking request…"
        ):

            config, _ = start_case(
                st.session_state.bankassist_graph,
                case,
                provider=provider,
            )

        st.session_state.bankassist_config = config
        st.session_state.bankassist_demo = demo
        st.session_state.bankassist_preferred_provider = provider
        st.session_state.bankassist_consent_provider = provider

        st.session_state.bankassist_fictional_conversation = demo

        st.rerun()

    except (ValueError, TypeError):

        st.error(
            "Please check the supplied banking information."
        )

    except Exception:

        st.error(
            "The request could not be completed. "
            "Check local setup and provider configuration. "
            "No approved result is available."
        )


def render_clarification(state):

    graph = st.session_state.bankassist_graph
    config = st.session_state.bankassist_config

    questions = get_pending_questions(graph, config)

    band(
        "BankAssist needs a little more information.",
        "amber",
    )

    prefix = (
        f"ba_clarify_{state.case_id}_"
        f"{state.clarification_count}"
    )

    with st.form(prefix+"_form"):

        st.subheader("Help us understand your request")

        st.caption(
            f"Clarification round "
            f"{state.clarification_count + 1}"
        )

        for n, question in enumerate(questions, 1):

            with st.container(border=True):

                st.text(f"{n}. {question}")

        answer = st.text_area(
            "Your response",
            max_chars=4000,
            height=120,
            placeholder="Enter your answer here...",
            key=prefix+"_answer",
        )

        st.caption(
            "Do not enter sensitive account or "
            "personal information."
        )

        if state.assistance_mode == "regulatory":

            st.info(
                "Regulatory investigations require explicitly "
                "confirmed banking details. If the questions "
                "concern jurisdiction, account use or payment "
                "method, please select the corresponding "
                "values below as well."
            )

        with st.expander(
            "Confirm or update banking details",
            expanded=state.assistance_mode == "regulatory",
        ):

            st.caption(
                "Update these details only if they "
                "are relevant to the question above."
            )

            values = render_context_fields(
                state.context,
                prefix,
            )

        st.caption(
            "You can answer in your own words or "
            "update the relevant banking details."
        )

        submitted = st.form_submit_button(
            "Continue banking assistance →",
            type="primary",
            width="stretch",
        )

    if not submitted:
        return

    try:

        updated = CaseContext.model_validate(
            values
        ).model_dump(mode="json")

        current = state.context.model_dump(
            mode="json"
        )

        changes = {
            k: v
            for k, v in updated.items()
            if v != current[k]
        }

        with st.spinner(
            "Continuing your banking request…"
        ):

            resume_case(
                graph,
                config,
                answer=answer,
                context_updates=changes,
            )

        st.rerun()

    except (ValueError, TypeError):

        st.error(
            "Please provide a valid non-sensitive "
            "answer or update the relevant fields."
        )

    except Exception:

        st.error(
            "The case could not be resumed. "
            "No new approved result is available."
        )




def render_usage(records):
    usage = summarize_usage(records)

    tokens = usage["known_total_tokens"]
    latency = usage["api_latency_seconds"]

    for col, (name, value) in zip(st.columns(3), [
        ("API attempts", usage["attempts"]),
        ("Reported tokens", f"{tokens:,}" if tokens is not None else "N/A"),
        ("API latency", f"{latency:.2f} s" if latency is not None else "N/A"),
    ]):
        col.metric(name, value)

    st.caption(f'Successful: {usage["successful_requests"]} · Failed: {usage["failed_requests"]} · Rate-limited: {usage["rate_limited_requests"]}')
    st.caption("Reported tokens only; API latency excludes local processing and is not total case duration.")
    cost = usage["known_reported_cost"]
    st.caption(f"Known reported cost: {cost}" if cost is not None else "Provider-reported cost unavailable.")
    st.caption(f'Unknown token usage: {usage["requests_with_unknown_token_usage"]} requests · Unknown cost: {usage["requests_with_unknown_cost"]} requests')
    if records:
        st.dataframe([r.model_dump(mode="json") for r in records], hide_index=True, width="stretch")


def render_claims(claims, empty="No approved findings are available."):
    if not claims:
        st.caption(empty)
        return
    for n, claim in enumerate(claims, 1):
        with st.container(border=True):
            st.text(f"{n}. {claim.text}")
            st.caption(("Conditional · " if claim.conditional else "") + "Evidence: " + ", ".join(claim.evidence_ids))


def render_evidence(evidence):
    band("Official CFPB source passages · automated retrieval is not legal verification.", "indigo")
    if not evidence:
        st.caption("No approved evidence collection is available.")
    for item in evidence:
        with st.expander(f"{item.title} · {item.id}"):
            st.caption(f"{item.publisher} · {readable(item.kind)} · {readable(item.family)}")
            st.caption(f"Content review: {item.review_status}")
            st.text(f"Extracted section label: {item.section}")
            st.caption("Section labels may be imperfect. Check the original source.")
            st.text(item.text)
            st.link_button("Open official source", item.url)
            st.caption(f"Cosine distance: {item.distance:.4f} · Tokens: {item.token_count}")
            st.caption(f"Source SHA-256: {item.source_sha256}")
            st.caption(f"Passage SHA-256: {item.text_sha256}")


def render_timeline(timeline):
    if timeline is None:
        band("No reviewed timeline is available.", "gray")
        return
    band("Conditional notice timing only — not a determination of rights or liability.", "amber")
    st.text(timeline.explanation)
    if timeline.status == "conditional":
        st.metric("Conditional notice date", str(timeline.conditional_deadline))
        st.text(f"Rule: {timeline.rule_reference}\nComparison: {readable(timeline.comparison)}")
        st.caption("Evidence: " + ", ".join(timeline.evidence_ids))
    else:
        st.info("Insufficient confirmed information for a conditional date calculation.")
    for item in timeline.limitations:
        st.text("• " + item)


def render_draft(draft):
    if draft is None:
        band("No approved dispute draft is available.", "gray")
        return
    band("Draft ready for your review. Nothing has been submitted.", "green")
    with st.container(border=True):
        st.caption("SUBJECT")
        st.text(draft.subject)
        st.divider()
        st.text(draft.body)
    st.markdown("**Before sending**")
    for item in draft.required_information:
        st.text("• " + item)
    st.download_button("Download dispute draft", f"Subject: {draft.subject}\n\n{draft.body}",
                       file_name="bankassist_dispute_draft.txt", mime="text/plain", type="primary")


def render_trace(state):
    st.markdown("**Actual graph events**")
    if state.trace:
        st.dataframe([step.model_dump(mode="json") for step in state.trace], hide_index=True, width="stretch")
    calls = []
    for m in state.messages:
        if isinstance(m, AIMessage):
            for call in m.tool_calls:
                calls.append({"event": "Requested", "name": call["name"], "call_id": call["id"]})
        elif isinstance(m, ToolMessage):
            calls.append({"event": "Executed", "name": m.name, "call_id": m.tool_call_id})
    if calls:
        st.markdown("**Actual tool calls**")
        st.dataframe(calls, hide_index=True, width="stretch")
    st.caption("Structured-output schema calls are distinct from locally executed banking tools.")
    if st.session_state.bankassist_demo:
        if st.checkbox("Inspect full demonstration messages and shared state", key=f"diagnostics_{state.case_id}"):
            for n, message in enumerate(state.messages, 1):
                st.markdown(f"**Message {n}: {type(message).__name__}**")
                st.json(message_to_record(message))
            st.markdown("**Shared Pydantic state**")
            st.json(state.model_dump(mode="json"))
    else:
        st.caption("Full message inspection is restricted to demonstration mode.")


def render_basic_assistance(state):
    if (not state.privacy_checked or state.triage is None
            or state.triage.intent in {"unknown", "out_of_domain"}):
        st.caption("No approved recommendations are available.")
        return
    band("General practical assistance — not reviewed regulatory findings.", "gray")
    st.markdown("- Contact your institution through official support channels.\n"
                "- Explain the issue and ask what next steps are available.\n"
                "- Keep relevant statements, receipts and communication records privately.\n"
                "- Provide sensitive identification only through official secure channels.")


def render_general_report(report):

    """Display reviewed non-regulatory assistance."""

    mode_label = readable(report.assistance_mode)

    band(mode_label, "indigo")

    answer = report.general_assistance

    if (
        report.status == "completed"
        and report.review is not None
        and report.review.decision == "approve"
        and answer is not None
    ):

        band(
            "Automated review approved this banking answer. "
            "It is not independently verified regulatory advice.",
            "green",
        )

        with st.container(border=True):

            st.subheader("Your banking answer")

            st.text(answer.answer)

        if answer.recommended_actions:

            st.subheader("Recommended next steps")

            for number, action in enumerate(
                answer.recommended_actions, 1
            ):

                with st.container(border=True):

                    st.text(f"{number}. {action}")

    elif report.status == "referred":

        band(
            "This request could not be handled "
            "within the supported banking assistance scope.",
            "gray",
        )

        st.text(report.summary)

    else:

        band(
            "The banking answer did not complete review. "
            "No unapproved answer is displayed.",
            "amber",
        )

        st.text(report.summary)

    if report.missing_facts:

        with st.expander("Additional information"):

            for item in report.missing_facts:

                st.text("• " + item)

    with st.expander("Context and limitations"):

        st.caption("Assistance mode: " + mode_label)

        if report.context.country_code:

            st.caption(
                "Country code: "
                + report.context.country_code
            )

        if report.confirmed_facts:

            st.dataframe(
                [
                    fact.model_dump(mode="json")
                    for fact in report.confirmed_facts
                ],
                hide_index=True,
                width="stretch",
            )

        for item in report.limitations:

            st.text("• " + item)

    st.caption(report.disclaimer)

    st.download_button(
        "Download banking report (JSON)",
        report.model_dump_json(indent=2),
        file_name=f"bankassist_{report.case_id}.json",
        mime="application/json",
    )

    st.caption(
        "Reports are not saved automatically. "
        "Keep downloaded reports private."
    )

def render_chat_answer(state):

    report = state.final_report

    if report is not None and report.status == "referred":

        with st.chat_message("assistant", avatar="🏦"):

            st.markdown("**BankAssist**")

            st.write(
                "I specialize in banking assistance. "
                "I cannot help with this particular request, "
                "but you can continue asking banking questions."
            )

        return

    if report is not None and report.status == "incomplete":

        with st.chat_message("assistant", avatar="🏦"):

            st.markdown("**BankAssist**")

            st.write(
                "I could not complete this answer. "
                "You can rephrase your question or "
                "continue your banking conversation."
            )

        return


    if (
        report is None
        or report.status != "completed"
        or report.review is None
        or report.review.decision != "approve"
    ):
        return

    with st.chat_message("assistant", avatar="🏦"):

        st.markdown("**BankAssist**")

        st.text(report.summary)

        if report.general_assistance is not None:

            actions = (
                report.general_assistance.recommended_actions
            )

            if actions:

                st.markdown("**Recommended next steps**")

                for number, action in enumerate(actions, 1):
                    st.text(f"{number}. {action}")

        else:

            if report.claims:

                st.markdown("**Evidence-based findings**")

                for claim in report.claims:

                    st.text("• " + claim.text)

                    st.caption(
                        "Evidence: "
                        + ", ".join(claim.evidence_ids)
                    )

            if report.recommended_actions:

                st.markdown("**Recommended next steps**")

                for action in report.recommended_actions:
                    st.text("• " + action.text)

        if report.assistance_mode in {"general", "practical"}:

            st.caption(
                "Source: AI-generated banking knowledge. "
                "No regulatory evidence used."
            )

        else:

            st.caption(
                f"Source: AI analysis supported by "
                f"{len(report.evidence)} official CFPB passages."
            )

        st.caption(
            f"BANKING77 classification examples: "
            f"{len(state.intent_examples)} · "
            "Automated review approved"
        )

        if state.conversation_history:

            st.caption(
                f"Previous conversation turns supplied: "
                f"{len(state.conversation_history)}"
            )

        st.caption(
            "Automated review does not guarantee factual "
            "or legal correctness."
        )


def render_conversation_history():

    previous_cases = st.session_state.get(
        "bankassist_previous_cases",
        [],
    )

    graph = st.session_state.bankassist_graph

    for entry in previous_cases:

        previous = get_case_state(
            graph,
            entry["config"],
        )

        if not previous.privacy_checked:
            continue

        with st.chat_message("user"):

            st.text(previous.safe_description or "")

        for clarification in previous.clarification_history:

            with st.chat_message("assistant", avatar="🏦"):

                for question in clarification.questions:
                    st.text(question)

            with st.chat_message("user"):

                st.text(clarification.answer)

        render_chat_answer(previous)



def render_answer_sources(state):
    """Explain the actual information behind an approved answer."""

    report = state.final_report

    if (
        report is None
        or report.status != "completed"
        or report.review is None
        or report.review.decision != "approve"
    ):
        return

    st.divider()
    st.subheader("Where does this answer come from?")

    with st.container(border=True):

        if report.assistance_mode in {"general", "practical"}:

            band(
                "AI-generated banking knowledge",
                "indigo",
            )

            st.write(
                "This answer was generated by the language model "
                "using its general banking knowledge. "
                "No verified regulatory evidence investigation "
                "was used for this answer."
            )

        else:

            band(
                "AI analysis supported by official references",
                "green",
            )

            st.write(
                "The Investigator generated conditional guidance "
                "using retrieved official US banking references."
            )

            st.metric(
                "Official passages in this report",
                len(report.evidence),
            )

            sources = {}

            for item in report.evidence:
                sources[item.url] = item.title

            st.markdown("**Original official sources**")

            for url, title in sources.items():

                st.markdown(
                    f"- [{title}]({url})"
                )

            st.caption(
                "Open the Evidence tab to inspect the original "
                "retrieved passages. Evidence retrieval does not "
                "establish legal applicability or factual correctness."
            )

        st.divider()

        st.markdown("**BANKING77 classification support**")

        if state.intent_examples:

            st.write(
                f"The latest classification retrieved "
                f"{len(state.intent_examples)} authentic "
                "banking training examples."
            )

            st.caption(
                "These examples help identify the type of question. "
                "They are not evidence about your transaction "
                "and do not verify the banking answer."
            )

        else:

            st.caption(
                "No retrieved classification examples "
                "are recorded for this result."
            )

        st.divider()

        st.markdown("**Conversation context**")

        if state.conversation_history:

            st.write(
                f"This request included context from "
                f"{len(state.conversation_history)} "
                "previous approved conversation turns."
            )

            st.caption(
                "Previous AI responses are background information, "
                "not independently verified facts."
            )

        else:

            st.caption(
                "This answer did not use previous completed "
                "conversation turns."
            )

        st.divider()

        st.markdown("**Automated answer review**")

        st.write(
            "The Reviewer Agent approved the final response."
        )

        st.caption(
            "Automated review is not independent "
            "professional verification."
        )

    with st.expander("Inspect retrieved BANKING77 examples"):

        if state.intent_examples:

            st.dataframe(
                [
                    {
                        "Original training example": item.text,
                        "Intent": item.category,
                        "Cosine distance": item.distance,
                    }
                    for item in state.intent_examples
                ],
                hide_index=True,
                width="stretch",
            )

            st.caption(
                "Smaller distance indicates greater semantic "
                "similarity, not a confidence probability."
            )

        else:

            st.caption("No examples available.")

    st.caption(
        "CFPB complaint statistics are available separately "
        "in Complaint Analytics. They are not used as evidence "
        "for this banking answer."
    )



def render_report(state):
    report = state.final_report
    if report is None:
        st.warning("No final report is available.")
        return

    # Do not display investigation tabs for unfinished cases.
    if report.status != "completed":

        if report.status == "referred":

            band(
                "This request is outside the supported "
                "assistance scope.",
                "gray",
            )

        else:

            band(
                "We could not complete your banking request.",
                "amber",
            )

        if state.triage is None:

            st.write(
                "BankAssist could not finish understanding "
                "your question. Try asking one clear banking "
                "question or describing a specific problem."
            )

        else:

            st.write(
                "The assistance process ended before an "
                "approved answer could be prepared."
            )

        st.markdown("**What you can do next**")

        st.markdown(
            "- Start a new request using the button below.\n"
            "- Describe one banking question at a time.\n"
            "- If necessary, contact your financial institution "
            "through its official support channels."
        )

        st.button(
            "Start another request",
            type="primary",
            width="stretch",
            on_click=reset_workspace,
            key=f"retry_{report.case_id}",
        )

        with st.expander("Technical details and limitations"):

            if state.error_message:
                st.text(state.error_message)

            for item in report.limitations:
                st.text("• " + item)

        st.download_button(
            "Download case report (JSON)",
            report.model_dump_json(indent=2),
            file_name=f"bankassist_{report.case_id}.json",
            mime="application/json",
        )

        st.caption(report.disclaimer)

        return


    if report.assistance_mode in {
        "general",
        "practical",
    }:

        render_general_report(report)

        return
    if report.status == "completed":
        band("Automated review approved the investigation. This does not verify the transaction or establish legal rights.", "green")
    elif report.status == "referred":
        band("Detailed investigation is outside the supported scope. Contact the institution for further assistance.", "gray")
    else:
        band("The detailed investigation did not complete. No unapproved regulatory findings or drafts are displayed.", "amber")
        if state.error_message:
            st.text(state.error_message)
    st.text(report.summary)
    a, b, c = st.columns(3)
    a.metric("Retrieved passages in report", len(report.evidence))
    b.metric("Reviewed findings", len(report.claims))
    c.metric("Dispute draft", "Ready" if report.dispute_draft else "Unavailable")
    findings, evidence, timeline, draft, details = st.tabs(["Next steps", "Evidence", "Timeline", "Dispute draft", "Case details"])
    with findings:
        band("Recommended actions", "green" if report.status == "completed" else "gray")
        if report.recommended_actions:
            render_claims(report.recommended_actions)
        else:
            render_basic_assistance(state)
        st.markdown("**Evidence-based findings**")
        render_claims(report.claims)
        if report.missing_facts:
            with st.expander("Missing information"):
                for item in report.missing_facts:
                    st.text("• " + item)
        st.caption(report.disclaimer)
    with evidence:
        render_evidence(report.evidence)
    with timeline:
        render_timeline(report.timeline)
    with draft:
        render_draft(report.dispute_draft)
    with details:
        st.markdown("**Confirmed user-supplied facts**")
        if report.confirmed_facts:
            st.dataframe([f.model_dump(mode="json") for f in report.confirmed_facts], hide_index=True, width="stretch")
        st.markdown("**Limitations**")
        for item in report.limitations:
            st.text("• " + item)
        st.text(report.disclaimer)
        st.download_button("Download case report (JSON)", report.model_dump_json(indent=2),
                           file_name=f"bankassist_{report.case_id}.json", mime="application/json")
        st.caption("Reports are not saved automatically. Keep downloaded reports private.")

def restore_previous_case():

    previous_cases = st.session_state.get(
        "bankassist_previous_cases",
        [],
    )

    if not previous_cases:
        return

    entry = previous_cases.pop()

    st.session_state.bankassist_config = entry["config"]
    st.session_state.bankassist_demo = entry["demo"]

    st.session_state.bankassist_form_version += 1


def render_followup(state):

    report = state.final_report

    if state.status not in {
        "completed",
        "referred",
        "incomplete",
    }:
        return

    graph = st.session_state.bankassist_graph

    current_config = st.session_state.bankassist_config

    previous_cases = st.session_state.get(
        "bankassist_previous_cases", []
    )

    anchor = None
    anchor_config = None

    # Find the latest approved answer.
    # Rejected questions must not become trusted AI context.

    candidates = [current_config] + [
        entry["config"]
        for entry in reversed(previous_cases)
    ]

    for candidate_config in candidates:

        candidate = get_case_state(
            graph,
            candidate_config,
        )

        report = candidate.final_report

        if (
            candidate.status == "completed"
            and candidate.privacy_checked
            and candidate.provider == state.provider
            and report is not None
            and report.status == "completed"
            and report.review is not None
            and report.review.decision == "approve"
        ):

            anchor = candidate
            anchor_config = candidate_config
            break


    previous_cases = st.session_state.get(
        "bankassist_previous_cases",
        [],
    )

    if len(previous_cases) >= 5:

        st.info(
            "Conversation limit reached. Download your "
            "reports or start a separate conversation."
        )

        return

    prefix = (
        f"ba_follow_{st.session_state.bankassist_form_version}_"
        f"{state.case_id}"
    )

    # Consent is retained for this conversation and provider.
    consent = (
        st.session_state.get("bankassist_consent_provider")
        == state.provider
    )

    if not consent:

        consent = st.checkbox(
            "Allow non-sensitive questions and conversation "
            "context to be sent to "
            + PROVIDER_LABELS.get(state.provider, state.provider),
            key=prefix+"_consent",
        )

        if consent:

            st.session_state.bankassist_consent_provider = (
                state.provider
            )

    if st.session_state.get(
        "bankassist_fictional_conversation",
        st.session_state.bankassist_demo,
    ):

        st.caption(
            "You are continuing a fictional demonstration. "
            "Use fictional information only."
        )

    context_values = {}
    confirmed = True

    with st.expander(
        "Optional — continue or update the same transaction",
        expanded=False,
    ):

        same_transaction = st.checkbox(
            "Reuse or update the previous transaction details",
            key=prefix+"_same_transaction",
            disabled=anchor is None,
        )

        if same_transaction:

            context_values = render_context_fields(
                anchor.context,
                prefix+"_context",
            )

            confirmed = st.checkbox(
                "I confirm these transaction details "
                "apply to my next question.",
                key=prefix+"_confirmed",
            )

        else:

            st.caption(
                "Related questions use conversation history "
                "without automatically inheriting transaction facts."
            )

    st.caption(
        "Automatic privacy screening enabled. "
        "Never enter sensitive account information."
    )

    # Must remain outside forms, tabs and other containers.
    # Streamlit pins this input to the bottom of the page.

    question = st.chat_input(
        "Ask another banking question...",
        max_chars=4000,
        key=prefix+"_chat",
        disabled=not (consent and confirmed),
    )

    if not question:
        return

    # Automatically validate every new message.
    screened = screen_text(question)

    if screened.blocked:

        st.toast(
            "Message blocked. Remove sensitive or unsafe "
            "information before trying again.",
            icon="⚠️",
        )

        return

    try:

        context = CaseContext.model_validate(
            context_values
        )

        graph = st.session_state.bankassist_graph

        previous_config = (
            st.session_state.bankassist_config
        )

        for action in get_urgent_actions(
            screened.safe_text,
            context,
        ):

            st.warning(action)

        with st.spinner(
            "BankAssist is preparing your answer..."
        ):

            if anchor_config is not None:

                config, _ = start_followup(
                    graph,
                    anchor_config,
                    question=screened.safe_text,
                    context=context,
                )

            else:

                case = CaseInput(
                    description=screened.safe_text,
                    context=context,
                )

                config, _ = start_case(
                    graph,
                    case,
                    provider=state.provider,
                )


        st.session_state.bankassist_previous_cases.append({
            "config": previous_config,
            "demo": st.session_state.bankassist_demo,
        })

        st.session_state.bankassist_config = config

        # Restrict full raw-message inspection to
        # the original controlled demonstration.
        st.session_state.bankassist_demo = False

        st.rerun()

    except (ValueError, TypeError):

        st.toast(
            "The follow-up or conversation context "
            "could not be validated.",
            icon="⚠️",
        )

    except Exception:

        st.toast(
            "The follow-up could not be completed. "
            "Your previous answer remains available.",
            icon="⚠️",
        )



def render_workspace():

    initialize_workspace()

    config = st.session_state.bankassist_config

    if config is None:

        render_new_case()

        return

    graph = st.session_state.bankassist_graph

    state = get_case_state(
        graph,
        config,
    )

    left, right = st.columns([4, 1])

    with left:

        pagehead(
            "Banking support",
            "Ask BankAssist",
            "Your banking conversation",
        )

        st.caption(
            f"AI provider: "
            f"{PROVIDER_LABELS.get(state.provider, state.provider)}"
            f" · {readable(state.status)}"
        )

    with right:

        st.button(
            "New conversation",
            width="stretch",
            on_click=reset_workspace,
            help="Clears the current conversation and its case context.",
        )

    if st.session_state.get(
        "bankassist_fictional_conversation",
        st.session_state.bankassist_demo,
    ):

        band(
            "Fictional demonstration — "
            "not a real customer record.",
            "indigo",
        )

    conversation, reports, diagnostics = st.tabs([
        "💬 Conversation",
        "📚 Reports & sources",
        "⚙ Developer diagnostics",
    ])

    with conversation:

        render_conversation_history()

        if state.privacy_checked and state.safe_description:

            with st.chat_message("user"):

                st.text(state.safe_description)

        for clarification in state.clarification_history:

            with st.chat_message("assistant", avatar="🏦"):

                for question in clarification.questions:
                    st.text(question)

            with st.chat_message("user"):

                st.text(clarification.answer)

        if state.urgent_actions:

            band("Immediate safety guidance", "red")

            for action in state.urgent_actions:
                st.text("• " + action)

        if get_pending_questions(graph, config):

            render_clarification(state)

        else:

            render_chat_answer(state)

    with reports:

        st.subheader("Current report and information sources")

        st.caption(
            f"Case: {state.case_id}"
        )

        if state.status == "completed":

            render_report(state)

            render_answer_sources(state)

        else:

            st.info(
                "A completed and approved report "
                "is not yet available."
            )

        previous_cases = st.session_state.get(
            "bankassist_previous_cases",
            [],
        )

        if previous_cases:

            st.divider()

            st.subheader("Previous conversation reports")

            for number, entry in enumerate(
                previous_cases, 1
            ):

                previous = get_case_state(
                    graph,
                    entry["config"],
                )

                report = previous.final_report

                if report is None:
                    continue

                with st.container(border=True):

                    st.caption(
                        f"Question {number} · "
                        f"{readable(report.assistance_mode)}"
                    )

                    st.text(
                        previous.safe_description or ""
                    )

                    st.download_button(
                        "Download previous report",
                        report.model_dump_json(indent=2),
                        file_name=f"bankassist_{report.case_id}.json",
                        mime="application/json",
                        key=f"previous_download_{report.case_id}",
                    )

        st.caption(
            "Reports are retained in this session only. "
            "Download anything you wish to keep."
        )

    with diagnostics:

        st.subheader("Multi-agent execution")

        if state.error_message:

            st.error("Workflow execution error")

            st.text(state.error_message)


        st.markdown(
            "**Triage Agent:** identifies the banking issue "
            "and selects the assistance mode."
        )

        st.markdown(
            "**Investigator Agent:** generates banking guidance "
            "or retrieves regulatory evidence."
        )

        st.markdown(
            "**Reviewer Agent:** checks the proposed answer."
        )

        st.markdown(
            "**Finalization:** publishes the approved report."
        )

        st.divider()

        render_trace(state)

        st.divider()

        st.subheader("Actual API usage")

        render_usage(state.usage)

    # IMPORTANT:
    # This must be outside all three tabs so that
    # st.chat_input stays pinned at the bottom.

    if state.status in {
        "completed",
        "referred",
        "incomplete",
    } and not get_pending_questions(graph, config):

        render_followup(state)

