"""Offline integration tests for BankAssist's actual LangGraph workflow."""

import pytest

import bankassist.graph as workflow

from bankassist.schemas import (
    CaseInput,
    CaseContext,
    TriageResult,
    InvestigationResult,
    ReviewResult,
    Claim,
)

from bankassist.state import trace_step

from agents.triage import enforce_triage_policy

from tools.regulation_search import (
    search_regulations,
    validate_evidence,
)

from tools.timeline import calculate_dispute_timeline
from tools.case_builder import prepare_dispute_case


# ==================================================
# Shared genuine evidence
# ==================================================

@pytest.fixture(scope="module")
def evidence():

    retrieved = search_regulations.invoke({
        "query": (
            "1005.11(a)(1)(ii) incorrect electronic "
            "fund transfer to or from the consumer's "
            "account error resolution"
        ),
        "family": "reg_e",
        "k": 5,
    })

    records = [
        validate_evidence(item)
        for item in retrieved["evidence"]
    ]

    ids = {item.id for item in records}

    assert "reg_e_1005_11:0005:de2a9e452771" in ids

    assert "reg_e_1005_11:0006:5ea695176de8" in ids

    return records


@pytest.fixture
def case_input():

    return CaseInput(
        description=(
            "I was charged twice for "
            "the same debit card payment."
        ),
        context=CaseContext(
            jurisdiction="US",
            account_purpose="consumer",
            payment_method="debit_card",
            transaction_status="posted",
        ),
    )


# ==================================================
# Controlled agent test doubles
# ==================================================

def controlled_triage(state):

    result = TriageResult(
        intent="transaction_charged_twice",
        alternative_intents=[],
        certainty="high",
        summary="Reported duplicate debit card payment.",
        missing_facts=[],
        clarifying_questions=[],
        route="investigate",
        reason="Controlled graph test classification.",
    )

    result = enforce_triage_policy(
        state,
        result,
    )

    return {
        "triage": result,
        "route": result.route,
        "status": (
            "awaiting_clarification"
            if result.route == "clarify"
            else "in_progress"
        ),
        "clarification_questions":
            result.clarifying_questions,
        "trace": trace_step(
            state,
            "triage",
            result.route,
        ),
    }


def controlled_investigation(state, evidence):

    result = InvestigationResult(
        summary=(
            "The user reports a possible "
            "duplicate debit card charge."
        ),
        claims=[
            Claim(
                text=(
                    "If the charge constitutes a covered "
                    "incorrect electronic fund transfer, "
                    "it may qualify as an error."
                ),
                evidence_ids=[
                    "reg_e_1005_11:0005:de2a9e452771"
                ],
                conditional=True,
            )
        ],
        recommended_actions=[
            Claim(
                text=(
                    "Request clarification from the "
                    "financial institution about "
                    "the reported transaction."
                ),
                evidence_ids=[
                    "reg_e_1005_11:0006:5ea695176de8"
                ],
                conditional=True,
            )
        ],
        missing_facts=[],
        limitations=[
            "The reported transaction is unverified."
        ],
        regulatory_families=["reg_e"],
        needs_clarification=False,
        clarifying_questions=[],
    )

    timeline = calculate_dispute_timeline(
        state.context,
        state.triage.intent,
        evidence,
    )

    return {
        "investigation": result,
        "evidence": evidence,
        "timeline": timeline,
        "review": None,
        "route": "review",
        "status": "in_progress",
        "trace": trace_step(
            state,
            "investigator",
            "review",
        ),
    }


def controlled_approval(state):

    review = ReviewResult(
        decision="approve",
        reason="Controlled graph test approval.",
        issues=[],
        unsupported_claims=[],
        clarifying_questions=[],
    )

    draft = prepare_dispute_case(
        state.context,
        state.triage.intent,
        review,
    )

    return {
        "review": review,
        "dispute_draft": draft,
        "route": "approve",
        "status": "in_progress",
        "trace": trace_step(
            state,
            "reviewer",
            "approve",
        ),
    }


@pytest.fixture
def offline_graph(monkeypatch, evidence):

    monkeypatch.setattr(
        workflow,
        "triage_node",
        controlled_triage,
    )

    monkeypatch.setattr(
        workflow,
        "investigator_node",
        lambda state: controlled_investigation(
            state,
            evidence,
        ),
    )

    monkeypatch.setattr(
        workflow,
        "reviewer_node",
        controlled_approval,
    )

    return workflow.build_graph()


# ==================================================
# TEST 1: Actual graph compilation
# ==================================================

def test_graph_compilation(offline_graph):

    nodes = set(
        offline_graph.get_graph().nodes
    )

    assert {
        "validate_case",
        "safety_precheck",
        "triage",
        "investigator",
        "reviewer",
        "clarification",
        "revision",
        "finalize",
    }.issubset(nodes)

    assert offline_graph.checkpointer is not None


# ==================================================
# TEST 2: Privacy before checkpointing
# ==================================================

def test_sensitive_input_rejected(offline_graph):

    with pytest.raises(ValueError):

        workflow.start_case(
            offline_graph,
            CaseInput(
                description=(
                    "Payment issue with "
                    "4111 1111 1111 1111"
                )
            ),
        )


# ==================================================
# TEST 3: Successful graph execution
# ==================================================

def test_completed_graph(
    offline_graph,
    case_input,
):

    config, result = workflow.start_case(
        offline_graph,
        case_input,
    )

    state = workflow.get_case_state(
        offline_graph,
        config,
    )

    assert state.status == "completed"
    assert state.final_report is not None

    assert state.final_report.status == "completed"

    assert state.review.decision == "approve"

    assert state.dispute_draft.submitted is False

    assert state.final_report.claims

    assert state.final_report.evidence

    assert state.usage == []

    assert offline_graph.get_state(
        config
    ).next == ()

    assert workflow.get_pending_questions(
        offline_graph,
        config,
    ) == []


# ==================================================
# TEST 4: Actual interrupt and resume
# ==================================================

def test_clarification_interrupt_resume(
    offline_graph,
):

    config, result = workflow.start_case(
        offline_graph,
        CaseInput(
            description="I was charged twice."
        ),
    )

    questions = workflow.get_pending_questions(
        offline_graph,
        config,
    )

    assert questions

    before = workflow.get_case_state(
        offline_graph,
        config,
    )

    assert before.status == "awaiting_clarification"

    assert "clarification" in (
        offline_graph.get_state(config).next
    )

    workflow.resume_case(
        offline_graph,
        config,
        answer=(
            "This concerns my personal US "
            "debit card account."
        ),
        context_updates={
            "jurisdiction": "US",
            "account_purpose": "consumer",
            "payment_method": "debit_card",
            "transaction_status": "posted",
        },
    )

    after = workflow.get_case_state(
        offline_graph,
        config,
    )

    assert after.case_id == before.case_id

    assert after.clarification_count == 1

    assert len(after.clarification_history) == 1

    assert after.status == "completed"

    assert after.context.jurisdiction == "US"

    assert any(
        fact.field_name == "jurisdiction"
        and fact.source == "confirmed_followup"
        for fact in after.confirmed_facts
    )


# ==================================================
# TEST 5: Bounded revision loop
# ==================================================

def test_revision_loop(
    monkeypatch,
    evidence,
    case_input,
):

    investigation_passes = []

    def investigator(state):

        investigation_passes.append(
            state.revision_count
        )

        if state.revision_count == 1:

            assert state.review is not None

            assert state.review.decision == "revise"

        return controlled_investigation(
            state,
            evidence,
        )

    def reviewer(state):

        if state.revision_count == 0:

            review = ReviewResult(
                decision="revise",
                reason="Controlled revision request.",
                issues=["Improve conditional wording."],
                unsupported_claims=[],
                clarifying_questions=[],
            )

            return {
                "review": review,
                "route": "revise",
                "status": "in_progress",
            }

        return controlled_approval(state)

    monkeypatch.setattr(
        workflow,
        "triage_node",
        controlled_triage,
    )

    monkeypatch.setattr(
        workflow,
        "investigator_node",
        investigator,
    )

    monkeypatch.setattr(
        workflow,
        "reviewer_node",
        reviewer,
    )

    graph = workflow.build_graph()

    config, result = workflow.start_case(
        graph,
        case_input,
    )

    state = workflow.get_case_state(
        graph,
        config,
    )

    assert investigation_passes == [0, 1]

    assert state.revision_count == 1

    assert state.status == "completed"

    assert state.review.decision == "approve"


# ==================================================
# TEST 6: Incomplete investigation withheld
# ==================================================

def test_unapproved_claims_withheld(
    monkeypatch,
    evidence,
    case_input,
):

    def failed_review(state):

        return {
            "route": "incomplete",
            "status": "incomplete",
            "error_message": (
                "Controlled review failure."
            ),
        }

    monkeypatch.setattr(
        workflow,
        "triage_node",
        controlled_triage,
    )

    monkeypatch.setattr(
        workflow,
        "investigator_node",
        lambda state: controlled_investigation(
            state,
            evidence,
        ),
    )

    monkeypatch.setattr(
        workflow,
        "reviewer_node",
        failed_review,
    )

    graph = workflow.build_graph()

    config, result = workflow.start_case(
        graph,
        case_input,
    )

    state = workflow.get_case_state(
        graph,
        config,
    )

    assert state.status == "incomplete"

    assert state.final_report.status == "incomplete"

    assert state.final_report.claims == []

    assert state.final_report.dispute_draft is None


# ==================================================
# TEST 7: Unsupported jurisdiction referral
# ==================================================

def test_outside_jurisdiction(
    offline_graph,
    case_input,
):

    context = case_input.context.model_copy(
        update={"jurisdiction": "OTHER"}
    )

    case = case_input.model_copy(
        update={"context": context}
    )

    config, result = workflow.start_case(
        offline_graph,
        case,
    )

    state = workflow.get_case_state(
        offline_graph,
        config,
    )

    assert state.status == "referred"

    assert state.final_report.status == "referred"

    assert state.final_report.claims == []

    assert state.dispute_draft is None
