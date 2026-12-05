"""Recording-focused live demonstrations using the existing BankAssist graph."""
import json
import streamlit as st
from langchain_core.messages import AIMessage, ToolMessage

from bankassist.config import DEFAULT_PROVIDER
from bankassist.graph import (
    build_graph, start_case, resume_case, get_case_state, get_pending_questions,
)
from bankassist.messages import message_to_record, print_messages
from bankassist.privacy import screen_text
from bankassist.schemas import CaseInput
from bankassist.usage import summarize_usage
from main import create_demo_case
from ui.workspace import (
    pagehead, PROVIDER_LABELS, render_chat_answer, render_evidence,
    render_timeline, render_draft,
)

SCENARIOS = {
    "regulatory": "Duplicate debit card payment · regulatory RAG",
    "general": "What is an IBAN? · general assistance",
    "clarify": "Missing regulatory details · clarification and resume",
    "refer": "What is AI? · domain referral",
    "privacy": "Fictional PIN · local privacy screening",
}


def scenario_case(name):
    if name == "regulatory":
        return create_demo_case()
    if name == "clarify":
        # Same fictional duplicate-payment scenario, with essential facts withheld.
        case = create_demo_case()
        return CaseInput(
            description=("Both charges for the same debit card purchase are posted. "
                         "I need a regulatory investigation and the applicable notice deadline "
                         "under US banking regulations. What details do you need?"),
            context=case.context.model_copy(update={
                "jurisdiction": "UNKNOWN", "account_purpose": "unknown",
            }),
        )
    return CaseInput(description={
        "general": "What is an IBAN?",
        "refer": "What is AI?",
        "privacy": "My PIN is 1234. Can you help me?",
    }[name])


def run_demo(name, case, provider):
    # Always screen before creating a checkpoint or contacting a model.
    screened = screen_text(case.description)
    st.session_state.pop("project_demo_graph", None)
    st.session_state.pop("project_demo_config", None)
    st.session_state.pop("project_demo_blocked", None)
    st.session_state.pop("project_demo_scenario_used", None)
    if screened.blocked:
        st.session_state.project_demo_blocked = True
        st.session_state.project_demo_scenario_used = name
        return
    if name == "privacy":
        st.error("The fictional PIN was not blocked by screening. No external call was made.")
        return
    try:
        with st.spinner("Executing the real LangGraph workflow…"):
            graph = build_graph()
            config, _ = start_case(graph, case, provider=provider)
            state = get_case_state(graph, config)
            print_messages(state.messages)
        st.session_state.project_demo_graph = graph
        st.session_state.project_demo_config = config
        st.session_state.project_demo_scenario_used = name
    except Exception as exc:
        st.error(f"Demonstration could not complete ({type(exc).__name__}). Check provider and local configuration.")


def show_clarification(graph, config, state):
    questions = get_pending_questions(graph, config)
    if not questions:
        return
    st.warning("Workflow paused: clarification required. The same checkpoint thread will resume after your response.")
    prefix = f"project_clarify_{state.case_id}_{state.clarification_count}"
    with st.form(prefix + "_form"):
        for question in questions:
            st.text(question)
        answer = st.text_area("Fictional clarification response", max_chars=4000,
                              key=prefix + "_answer")
        # Keep the controlled demo focused on the three regulatory prerequisites.
        fields = [
            ("jurisdiction", "Regulatory jurisdiction", ["UNKNOWN", "US", "OTHER"]),
            ("account_purpose", "Account use", ["unknown", "consumer", "business"]),
            ("payment_method", "Payment method", ["unknown", "debit_card", "credit_card", "atm", "direct_debit", "domestic_transfer", "international_transfer", "other"]),
        ]
        labels = {"UNKNOWN": "Not confirmed", "unknown": "Not confirmed", "US": "United States", "OTHER": "Outside the US", "consumer": "Personal / household", "business": "Business"}
        values = {}
        for column, (field, label, choices) in zip(st.columns(3), fields):
            current_value = getattr(state.context, field)
            values[field] = column.selectbox(label, choices,
                index=choices.index(current_value) if current_value in choices else 0,
                format_func=lambda v: labels.get(v, v.replace("_", " ").title()),
                key=prefix + "_" + field)
        st.caption("Confirm only facts supplied for the fictional case. Unspecified timing details remain unknown.")
        submitted = st.form_submit_button(
            "Resume same checkpoint", type="primary",
            disabled=not st.session_state.get(f"project_demo_consent_{state.provider}", False),
        )
    if not st.session_state.get(f"project_demo_consent_{state.provider}", False):
        st.caption("Select and consent to the original execution provider before resuming.")
    if submitted:
        try:
            current = state.context.model_dump(mode="json")
            changes = {k: v for k, v in values.items() if current[k] != v}
            with st.spinner("Resuming the existing checkpoint…"):
                resume_case(graph, config, answer=answer, context_updates=changes)
                print_messages(get_case_state(graph, config).messages)
            st.rerun()
        except (ValueError, TypeError):
            st.error("Provide a valid, non-sensitive clarification or update relevant facts.")
        except Exception as exc:
            st.error(f"Resume failed ({type(exc).__name__}). Inspect the current checkpoint before retrying.")


def show_workflow(state):
    st.subheader("Actual workflow and conditional decisions")
    if state.trace:
        st.dataframe([step.model_dump(mode="json") for step in state.trace],
                     hide_index=True, width="stretch")
    if state.triage:
        st.write(f"**Intent:** `{state.triage.intent}` · **Triage route:** `{state.triage.route}` · **Mode:** `{state.assistance_mode}`")
        st.caption(state.triage.reason)
    if state.review:
        st.write(f"**Reviewer:** `{state.review.decision}`")
        st.caption(state.review.reason)
    usage = summarize_usage(state.usage)

    tokens = usage["known_total_tokens"]
    latency = usage["api_latency_seconds"]

    a, b, c = st.columns(3)
    a.metric("API attempts", usage["attempts"])
    b.metric("Reported tokens", f"{tokens:,}" if tokens is not None else "N/A")
    c.metric("API latency", f"{latency:.2f} s" if latency is not None else "N/A")

    st.caption("Actual API latency excludes local processing. Provider-reported cost may be unavailable.")
    with st.expander("API usage records"):
        st.json(usage)
        st.dataframe([r.model_dump(mode="json") for r in state.usage], hide_index=True, width="stretch")


def show_tools(state):
    st.subheader("Actual tool calls and vector retrieval")
    requests = {}
    results = []
    for message in state.messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                requests[call["id"]] = call
        elif isinstance(message, ToolMessage):
            results.append(message)
    if not results:
        st.info("No local ToolMessage results were generated on this execution path.")
    for n, result in enumerate(results, 1):
        call = requests.get(result.tool_call_id)
        name = result.name or (call or {}).get("name", "Tool")
        with st.expander(f"{n}. {name} · actual request and result", expanded=n == 1):
            st.caption(f"Tool-call ID: {result.tool_call_id}")
            st.write("Matching AI request:", call is not None)
            if call is not None:
                st.json(call)
            st.json(message_to_record(result))
    st.caption("Structured-output schema requests are inspected separately in Messages & SOM; they are not local banking tools.")
    if state.intent_examples:
        st.markdown(f"**BANKING77 examples retrieved: {len(state.intent_examples)}**")
        st.dataframe([item.model_dump(mode="json") for item in state.intent_examples], hide_index=True, width="stretch")
    if state.evidence:
        st.markdown(f"**Official passages retrieved: {len(state.evidence)}**")
        st.caption("Authentic extracts are retrieval evidence, not independent legal verification.")
        render_evidence(state.evidence)
    if state.timeline is not None:
        with st.expander("Conditional timeline tool result"):
            render_timeline(state.timeline)


def show_messages(state):
    st.subheader("Actual LangChain messages and Pydantic outputs")
    records = [message_to_record(message) for message in state.messages]
    if records:
        st.dataframe([{"#": n, "Type": r["type"],
                       "Role": ("Tool request" if r.get("tool_calls") else
                                "Tool result" if r["type"] == "ToolMessage" else "Message")}
                      for n, r in enumerate(records, 1)], hide_index=True, width="stretch")
        index = st.selectbox("Inspect a message", range(len(records)),
                             format_func=lambda i: f"{i+1}. {records[i]['type']}",
                             key=f"demo_message_{state.case_id}")
        st.json(records[index])
    else:
        st.caption("No model messages recorded.")
    st.markdown("**Validated structured outputs**")
    for name, value in [("TriageResult", state.triage),
                        ("GeneralAssistanceResult", state.general_assistance),
                        ("InvestigationResult", state.investigation),
                        ("ReviewResult", state.review)]:
        if value is not None:
            with st.expander(name, expanded=name == "TriageResult"):
                st.json(value.model_dump(mode="json"))
    st.caption("DomainScopeResult is also requested as a structured schema; inspect its actual AIMessage above. The domain result is not a separate persisted BankingState field.")


def show_checkpoints(graph, config, state):
    st.subheader("Shared Pydantic state and MemorySaver")
    st.caption("Thread ID (unchanged during clarification and resume)")
    st.code(config["configurable"]["thread_id"], language="text")
    history = list(reversed(list(graph.get_state_history(config))))
    rows = []
    for snapshot in history:
        values = snapshot.values
        rows.append({
            "Step": (snapshot.metadata or {}).get("step"),
            "Status": values.get("status"),
            "Route": values.get("route"),
            "Next": ", ".join(snapshot.next),
            "Messages": len(values.get("messages") or []),
            "Evidence": len(values.get("evidence") or []),
            "Clarifications": values.get("clarification_count", 0),
        })
    st.dataframe(rows, hide_index=True, width="stretch")
    if history:
        index = st.selectbox("Inspect actual checkpoint fields", range(len(history)),
                             index=len(history)-1,
                             format_func=lambda i: f"Step {rows[i]['Step']} · {rows[i]['Status']}",
                             key=f"demo_checkpoint_{state.case_id}")
        values = history[index].values
        # The graph contains Pydantic objects and LangChain messages.
        # Inspect selected fields without inventing intermediate values.
        selected = {k: values.get(k) for k in ["case_id", "status", "route", "context", "confirmed_facts", "triage", "review", "clarification_count", "revision_count"] if k in values}
        st.json(json.loads(json.dumps(selected, default=lambda obj: obj.model_dump(mode="json") if hasattr(obj, "model_dump") else str(obj))))
    with st.expander("Inspect final shared state (messages shown separately)"):
        st.json(state.model_dump(mode="json", exclude={"messages"}))


def show_answer(state):
    if state.final_report is None:
        st.info("No final reviewed report yet. Inspect the trace or resume the pending clarification.")
        return
    render_chat_answer(state)
    report = state.final_report
    if report.status == "completed":
        if report.timeline is not None:
            with st.expander("Conditional timeline"):
                render_timeline(report.timeline)
        if report.dispute_draft is not None:
            with st.expander("Dispute draft — not submitted"):
                render_draft(report.dispute_draft)
        with st.expander("Limitations and report download"):
            for limitation in report.limitations:
                st.text("• " + limitation)
            st.caption(report.disclaimer)
            st.download_button("Download case report", report.model_dump_json(indent=2),
                               file_name=f"bankassist_{report.case_id}.json", mime="application/json")


def render_project_demo():
    pagehead("COE548 · Technical demonstration", "System Demo", "Choose a fictional scenario, execute the real system, then inspect the technical evidence.")
    name = st.selectbox("Test scenario", list(SCENARIOS), format_func=SCENARIOS.get, key="project_demo_selector")
    case = scenario_case(name)
    st.text(case.description)
    if name in {"regulatory", "clarify"}:
        c = case.context
        st.caption(f"Fictional context: jurisdiction={c.jurisdiction} · purpose={c.account_purpose} · {c.payment_method} · {c.transaction_status} · {c.amount} {c.currency}")
    providers = list(PROVIDER_LABELS)
    preferred = st.session_state.get("bankassist_preferred_provider", DEFAULT_PROVIDER)
    provider = st.selectbox("AI provider", providers, index=providers.index(preferred) if preferred in providers else 0,
                            format_func=PROVIDER_LABELS.get, key="project_demo_provider")
    consent = st.checkbox("I consent to sending only fictional, screened scenario information to this provider.", key=f"project_demo_consent_{provider}")
    if st.button("Run workflow", type="primary", width="stretch", disabled=not consent and name != "privacy", key="project_demo_run"):
        run_demo(name, case, provider)
    if st.session_state.get("project_demo_scenario_used") != name:
        st.caption("Run this selected scenario to inspect its own execution.")
        return
    if st.session_state.get("project_demo_blocked"):
        st.success("Local privacy screening blocked the fictional input.")
        st.write("No checkpoint created · No external API request · No retrieval")
        st.caption("The local screen rejected the input before invoking start_case. No model workflow was executed.")
        return
    config = st.session_state.get("project_demo_config")
    graph = st.session_state.get("project_demo_graph")
    if config is None or graph is None:
        return
    state = get_case_state(graph, config)
    st.divider()
    a, b, c = st.columns(3)
    a.metric("Status", state.status.replace("_", " ").title())
    b.metric("Intent examples", len(state.intent_examples))
    c.metric("Regulatory evidence", len(state.evidence))
    st.caption(f"Actual provider: {PROVIDER_LABELS.get(state.provider, state.provider)} · Case ID: {state.case_id}")
    if state.error_message:
        st.error(state.error_message)
    # One view at a time, rather than rendering several nested report tabs.
    section = st.radio("Inspect execution", ["Final answer", "Workflow", "Tools & RAG", "Messages & SOM", "State & checkpoints"],
                       horizontal=True, key=f"project_demo_view_{state.case_id}")
    if section == "Workflow":
        show_workflow(state)
    elif section == "Tools & RAG":
        show_tools(state)
    elif section == "Messages & SOM":
        show_messages(state)
    elif section == "State & checkpoints":
        show_checkpoints(graph, config, state)
    else:
        show_answer(state)
    show_clarification(graph, config, state)
