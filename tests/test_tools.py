"""Automated tests for the four BankAssist banking tools."""

from datetime import date

import pytest

from pydantic import ValidationError

from bankassist.schemas import (
    CaseContext,
    Evidence,
    ReviewResult,
)

from tools.intent_search import (
    search_banking_intents,
    get_intent_categories,
    is_valid_intent,
    is_supported_intent,
)

from tools.regulation_search import (
    search_regulations,
    validate_evidence,
)

from tools.timeline import (
    calculate_dispute_timeline,
    make_timeline_tool,
    RULE_EVIDENCE_ID,
)

from tools.case_builder import (
    prepare_dispute_case,
    make_case_builder_tool,
)


# ==================================================
# Shared test fixtures
# ==================================================

@pytest.fixture(scope="module")
def regulatory_evidence():
    """Retrieve genuine regulatory evidence."""

    result = search_regulations.invoke({
        "query": (
            "1005.11(b)(1)(i) notice of error "
            "no later than 60 days after "
            "periodic statement sent"
        ),
        "family": "reg_e",
        "k": 5,
    })

    evidence = [
        Evidence.model_validate(item)
        for item in result["evidence"]
    ]

    assert any(
        item.id == RULE_EVIDENCE_ID
        for item in evidence
    )

    return evidence


@pytest.fixture
def consumer_context():
    """Controlled software test input."""

    return CaseContext(
        jurisdiction="US",
        account_purpose="consumer",
        payment_method="debit_card",
        transaction_status="posted",
        ordinary_statement_rule_confirmed=True,
        first_statement_sent_on=date(2025, 1, 1),
    )


@pytest.fixture
def approved_review():
    """Diagnostic approval, not a real LLM decision."""

    return ReviewResult(
        decision="approve",
        reason="Diagnostic test approval.",
        issues=[],
        unsupported_claims=[],
        clarifying_questions=[],
    )


# ==================================================
# TOOL 1: BANKING77 intent retrieval
# ==================================================

def test_intent_vocabulary():

    assert len(get_intent_categories()) == 77

    assert is_valid_intent("card_arrival")
    assert is_valid_intent("unknown")

    assert not is_valid_intent(
        "nonexistent_test_category"
    )

    assert is_supported_intent(
        "transaction_charged_twice"
    )

    assert not is_supported_intent(
        "card_arrival"
    )


def test_intent_tool_retrieval():

    result = search_banking_intents.invoke({
        "query": (
            "I was charged twice for "
            "the same card payment."
        ),
        "k": 3,
    })

    assert result["returned_count"] == 3
    assert result["dataset"] == "BANKING77"
    assert result["split"] == "train"

    assert "transaction_charged_twice" in (
        result["retrieved_categories"]
    )

    assert all(
        item["split"] == "train"
        for item in result["examples"]
    )


def test_intent_invalid_limit():

    with pytest.raises(ValidationError):

        search_banking_intents.invoke({
            "query": "Duplicate payment",
            "k": 0,
        })


def test_intent_sensitive_input():

    with pytest.raises(ValueError):

        search_banking_intents.invoke({
            "query": (
                "Payment issue with "
                "4111 1111 1111 1111"
            ),
            "k": 3,
        })


# ==================================================
# TOOL 2: Regulatory retrieval
# ==================================================

def test_regulation_family_filter():

    result = search_regulations.invoke({
        "query": "Credit card billing errors",
        "family": "reg_z",
        "k": 3,
    })

    assert result["returned_count"] == 3

    for item in result["evidence"]:

        evidence = validate_evidence(item)

        assert evidence.family == "reg_z"
        assert evidence.jurisdiction == "US"

        assert evidence.url.startswith(
            "https://www.consumerfinance.gov/"
        )


def test_regulation_tampered_evidence(
    regulatory_evidence,
):

    altered = regulatory_evidence[0].model_dump()

    altered["text"] += " Diagnostic alteration."

    with pytest.raises(
        ValueError,
        match="checksum mismatch",
    ):

        validate_evidence(altered)


# ==================================================
# TOOL 3: Conditional timeline
# ==================================================

def test_timeline_missing_context():

    result = calculate_dispute_timeline(
        CaseContext(),
        "transaction_charged_twice",
        [],
    )

    assert result.status == "indeterminate"
    assert result.conditional_deadline is None


def test_timeline_credit_card_excluded(
    consumer_context,
    regulatory_evidence,
):

    context = consumer_context.model_copy(
        update={
            "payment_method": "credit_card",
        }
    )

    result = calculate_dispute_timeline(
        context,
        "transaction_charged_twice",
        regulatory_evidence,
    )

    assert result.status == "indeterminate"
    assert result.conditional_deadline is None


@pytest.mark.parametrize(
    "notice_date,expected_comparison",
    [
        (
            date(2025, 3, 1),
            "within_conditional_period",
        ),
        (
            date(2025, 3, 2),
            "within_conditional_period",
        ),
        (
            date(2025, 3, 3),
            "after_conditional_period",
        ),
    ],
)
def test_timeline_boundaries(
    consumer_context,
    regulatory_evidence,
    notice_date,
    expected_comparison,
):

    context = consumer_context.model_copy(
        update={
            "notice_received_on": notice_date,
        }
    )

    result = calculate_dispute_timeline(
        context,
        "transaction_charged_twice",
        regulatory_evidence,
    )

    assert result.status == "conditional"

    assert result.conditional_deadline == date(
        2025, 3, 2
    )

    assert result.comparison == expected_comparison

    assert RULE_EVIDENCE_ID in result.evidence_ids


def test_timeline_missing_evidence(
    consumer_context,
):

    result = calculate_dispute_timeline(
        consumer_context,
        "transaction_charged_twice",
        [],
    )

    assert result.status == "indeterminate"
    assert result.conditional_deadline is None


def test_bound_timeline_tool(
    consumer_context,
    regulatory_evidence,
):

    tool = make_timeline_tool(
        consumer_context,
        "transaction_charged_twice",
        regulatory_evidence,
    )

    assert tool.name == (
        "calculate_dispute_timeline"
    )

    result = tool.invoke({
        "rule": "ordinary_statement_notice",
    })

    assert result["status"] == "conditional"

    assert result["conditional_deadline"] == (
        "2025-03-02"
    )

    assert result["comparison"] == "not_assessed"


# ==================================================
# TOOL 4: Reviewed dispute preparation
# ==================================================

def test_approved_dispute_draft(
    approved_review,
):

    context = CaseContext(
        jurisdiction="US",
        account_purpose="consumer",
        payment_method="debit_card",
        transaction_status="posted",
        amount="25.50",
        currency="USD",
    )

    draft = prepare_dispute_case(
        context,
        "transaction_charged_twice",
        approved_review,
    )

    assert draft.submitted is False
    assert "25.50 USD" in draft.body
    assert "duplicate" in draft.body.lower()


def test_unapproved_dispute_rejected():

    review = ReviewResult(
        decision="revise",
        reason="Diagnostic review.",
        issues=["Missing facts"],
        unsupported_claims=[],
        clarifying_questions=[],
    )

    with pytest.raises(
        ValueError,
        match="requires reviewer approval",
    ):

        prepare_dispute_case(
            CaseContext(),
            "transaction_charged_twice",
            review,
        )


def test_dispute_missing_facts(
    approved_review,
):

    context = CaseContext(
        jurisdiction="US",
        account_purpose="consumer",
    )

    draft = prepare_dispute_case(
        context,
        "failed_transfer",
        approved_review,
    )

    assert "Reported amount:" not in draft.body
    assert "Transaction date:" not in draft.body

    assert draft.required_information
    assert draft.submitted is False


def test_bound_dispute_tool(
    approved_review,
):

    context = CaseContext(
        jurisdiction="US",
        account_purpose="consumer",
    )

    tool = make_case_builder_tool(
        context,
        "transaction_charged_twice",
        approved_review,
    )

    assert tool.name == "prepare_dispute_case"

    result = tool.invoke({
        "action": "prepare_draft",
    })

    assert result["submitted"] is False
    assert result["body"]
    assert result["subject"]
