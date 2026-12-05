from types import SimpleNamespace

import pytest

import agents.triage as triage_agent

from bankassist.messages import PhaseResult

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
)

from bankassist.schemas import (
    CaseInput,
    CaseContext,
    TriageResult,
    ReviewResult,
    GeneralAssistanceResult,
)

from bankassist.state import (
    BankingState,
    ConversationTurn,
    new_case_state,
    get_thread_config,
)

from bankassist.graph import (
    finalize_node,
    start_followup,
)

from bankassist.messages import (
    safe_case_payload,
    validate_conversation_history,
    add_followup_instructions,
)


class ControlledGraph:
    """Offline graph substitute; no external API requests."""

    def __init__(self, previous):
        self.previous = previous
        self.invocations = 0

    def get_state(self, config):
        return SimpleNamespace(
            values=dict(self.previous)
        )

    def invoke(self, values, config):
        self.invocations += 1
        return values


@pytest.fixture
def previous_case():

    state = new_case_state(
        CaseInput(
            description="What is an IBAN?",
            context=CaseContext(
                country_code="LB",
                jurisdiction="OTHER",
            ),
        ),
        provider="gemini",
    )

    state.privacy_checked = True
    state.safe_description = "What is an IBAN?"
    state.assistance_mode = "general"
    state.route = "approve"

    state.triage = TriageResult(
        intent="unknown",
        alternative_intents=[],
        certainty="high",
        summary="General banking knowledge.",
        missing_facts=[],
        clarifying_questions=[],
        assistance_mode="general",
        route="assist",
        reason="General banking question.",
    )

    state.general_assistance = GeneralAssistanceResult(
        answer="An IBAN identifies a bank account.",
        recommended_actions=[
            "Check your bank's official application."
        ],
        missing_facts=[],
        limitations=[
            "General banking information only."
        ],
    )

    state.review = ReviewResult(
        decision="approve",
        reason="Controlled test approval.",
        issues=[],
        unsupported_claims=[],
        clarifying_questions=[],
    )

    return state.model_copy(
        update=finalize_node(state)
    )


def test_followup_creates_new_checkpoint(previous_case):

    graph = ControlledGraph(previous_case)

    config, result = start_followup(
        graph,
        get_thread_config(previous_case),
        "Where can I find mine?",
    )

    state = BankingState.model_validate(result)

    assert state.case_id != previous_case.case_id

    assert (
        config["configurable"]["thread_id"]
        == str(state.case_id)
    )

    assert len(state.conversation_history) == 1

    assert (
        state.conversation_history[0].question
        == "What is an IBAN?"
    )

    assert state.final_report is None

    assert previous_case.final_report.status == "completed"


def test_no_automatic_context_inheritance(previous_case):

    graph = ControlledGraph(previous_case)

    _, result = start_followup(
        graph,
        get_thread_config(previous_case),
        "Where can I find mine?",
    )

    state = BankingState.model_validate(result)

    assert state.context.country_code is None
    assert state.context.jurisdiction == "UNKNOWN"


def test_explicit_context_is_preserved(previous_case):

    graph = ControlledGraph(previous_case)

    _, result = start_followup(
        graph,
        get_thread_config(previous_case),
        "Can I use it for international payments?",
        context=previous_case.context,
    )

    state = BankingState.model_validate(result)

    assert state.context.country_code == "LB"
    assert state.context.jurisdiction == "OTHER"


def test_followup_payload_contains_previous_context(previous_case):

    graph = ControlledGraph(previous_case)

    _, result = start_followup(
        graph,
        get_thread_config(previous_case),
        "Where can I find mine?",
    )

    state = BankingState.model_validate(result)

    state.privacy_checked = True
    state.safe_description = "Where can I find mine?"

    payload = safe_case_payload(state)

    assert payload["description"] == "Where can I find mine?"

    assert (
        payload["previous_turns"][0]["answer_summary"]
        == "An IBAN identifies a bank account."
    )

    messages = add_followup_instructions(
        state,
        [
            SystemMessage(content="Banking assistance."),
            HumanMessage(content="Where can I find mine?"),
        ],
    )

    assert "CONVERSATION CONTEXT" in messages[0].content


def test_sensitive_followup_is_rejected(previous_case):

    graph = ControlledGraph(previous_case)

    with pytest.raises(ValueError):

        start_followup(
            graph,
            get_thread_config(previous_case),
            "My PIN is 1234",
        )

    assert graph.invocations == 0


def test_sensitive_history_is_rejected():

    history = [
        ConversationTurn(
            question="What is an IBAN?",
            answer_summary="My PIN is 1234",
        )
    ]

    with pytest.raises(ValueError):
        validate_conversation_history(history)


def test_history_limit():

    turn = ConversationTurn(
        question="What is an IBAN?",
        answer_summary="An IBAN identifies a bank account.",
    )

    with pytest.raises(ValueError):
        validate_conversation_history([turn] * 4)


def test_unapproved_previous_case_is_rejected(previous_case):

    previous_case.status = "incomplete"

    graph = ControlledGraph(previous_case)

    with pytest.raises(ValueError):

        start_followup(
            graph,
            get_thread_config(previous_case),
            "What should I do next?",
        )

    assert graph.invocations == 0



def test_unrelated_request_skips_retrieval(
    previous_case,
    monkeypatch,
):

    graph = ControlledGraph(previous_case)

    _, result = start_followup(
        graph,
        get_thread_config(previous_case),
        "What is AI?",
    )

    state = BankingState.model_validate(result)

    state.privacy_checked = True
    state.safe_description = "What is AI?"

    def controlled_scope(**kwargs):

        assert kwargs["schema"] is (
            triage_agent.DomainScopeResult
        )

        assert "What is an IBAN?" in (
            kwargs["messages"][1].content
        )

        return PhaseResult(
            value=triage_agent.DomainScopeResult(
                scope="out_of_domain"
            )
        )

    def unexpected_retrieval(**kwargs):

        pytest.fail(
            "Unrelated requests must not retrieve "
            "BANKING77 examples."
        )

    monkeypatch.setattr(
        triage_agent,
        "run_structured_phase",
        controlled_scope,
    )

    monkeypatch.setattr(
        triage_agent,
        "run_tool_phase",
        unexpected_retrieval,
    )

    update = triage_agent.triage_node(state)

    assert update["route"] == "refer"

    assert update["triage"].intent == "out_of_domain"

    assert update["intent_examples"] == []


def test_banking_request_reaches_retrieval(
    previous_case,
    monkeypatch,
):

    state = previous_case

    calls = []

    monkeypatch.setattr(
        triage_agent,
        "run_structured_phase",
        lambda **kwargs: PhaseResult(
            value=triage_agent.DomainScopeResult(
                scope="banking"
            )
        ),
    )

    def controlled_retrieval(**kwargs):

        calls.append("retrieval")

        return PhaseResult(
            error="Controlled retrieval stop."
        )

    monkeypatch.setattr(
        triage_agent,
        "run_tool_phase",
        controlled_retrieval,
    )

    update = triage_agent.triage_node(state)

    assert calls == ["retrieval"]

    assert update["error_message"] == (
        "Controlled retrieval stop."
    )


def test_scope_failure_stops_workflow(
    previous_case,
    monkeypatch,
):

    monkeypatch.setattr(
        triage_agent,
        "run_structured_phase",
        lambda **kwargs: PhaseResult(
            error="Controlled scope failure."
        ),
    )

    def unexpected_retrieval(**kwargs):

        pytest.fail(
            "Retrieval must not run after a "
            "failed domain scope check."
        )

    monkeypatch.setattr(
        triage_agent,
        "run_tool_phase",
        unexpected_retrieval,
    )

    update = triage_agent.triage_node(
        previous_case
    )

    assert update["status"] == "incomplete"

    assert update["route"] == "incomplete"

    assert update["error_message"] == (
        "Controlled scope failure."
    )
