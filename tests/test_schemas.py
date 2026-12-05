"""Unit tests for BankAssist Pydantic data contracts."""

from datetime import date
from decimal import Decimal
from uuid import uuid4

import pytest

from pydantic import ValidationError

from bankassist.config import (
    MAX_DESCRIPTION_LENGTH,
    MAX_CLARIFICATIONS,
)

from bankassist.schemas import (
    CaseInput,
    CaseContext,
    TriageResult,
    Claim,
    InvestigationResult,
    TimelineResult,
    ReviewResult,
    DisputeDraft,
    UsageRecord,
    CaseReport,
)


# ==================================================
# Test 1: Default case input
# ==================================================

def test_default_case_input():

    case = CaseInput(
        description="Duplicate card payment"
    )

    assert case.context.jurisdiction == "UNKNOWN"
    assert case.context.payment_method == "unknown"
    assert case.context.authorized is None
    assert case.context.amount is None
    assert case.context.transaction_on is None


# ==================================================
# Test 2: Empty description
# ==================================================

def test_empty_description():

    with pytest.raises(ValidationError):

        CaseInput(description="   ")


# ==================================================
# Test 3: Description length limit
# ==================================================

def test_description_length():

    with pytest.raises(ValidationError):

        CaseInput(
            description="a" * (
                MAX_DESCRIPTION_LENGTH + 1
            )
        )


# ==================================================
# Test 4: Reject unexpected input fields
# ==================================================

def test_unexpected_field():

    with pytest.raises(ValidationError):

        CaseInput(
            description="Duplicate payment",
            unexpected_field="invalid",
        )


# ==================================================
# Test 5: Valid banking context
# ==================================================

def test_valid_context():

    context = CaseContext(
        jurisdiction="US",
        account_purpose="consumer",
        payment_method="debit_card",
        transaction_status="posted",
        amount=Decimal("25.50"),
        currency="USD",
    )

    assert context.amount == Decimal("25.50")
    assert context.currency == "USD"
    assert context.authorized is None


# ==================================================
# Test 6: Reject negative amounts
# ==================================================

def test_negative_amount():

    with pytest.raises(ValidationError):

        CaseContext(
            amount=Decimal("-25.00"),
            currency="USD",
        )


# ==================================================
# Test 7: Currency without amount
# ==================================================

def test_currency_without_amount():

    with pytest.raises(ValidationError):

        CaseContext(currency="USD")


# ==================================================
# Test 8: Invalid jurisdiction
# ==================================================

def test_invalid_jurisdiction():

    with pytest.raises(ValidationError):

        CaseContext(jurisdiction="INVALID")


# ==================================================
# Test 9: Triage clarification requirement
# ==================================================

def test_triage_missing_question():

    with pytest.raises(ValidationError):

        TriageResult(
            intent="unknown",
            alternative_intents=[],
            certainty="low",
            summary="Insufficient information.",
            missing_facts=["payment_method"],
            clarifying_questions=[],
            route="clarify",
            reason="Payment method is unknown.",
        )


# ==================================================
# Test 10: Clarification limit
# ==================================================

def test_clarification_limit():

    with pytest.raises(ValidationError):

        TriageResult(
            intent="unknown",
            alternative_intents=[],
            certainty="low",
            summary="Insufficient information.",
            missing_facts=[],
            clarifying_questions=[
                f"Question {i}"
                for i in range(
                    MAX_CLARIFICATIONS + 1
                )
            ],
            route="clarify",
            reason="Additional information required.",
        )


# ==================================================
# Test 11: Investigator clarification requirement
# ==================================================

def test_investigator_missing_question():

    with pytest.raises(ValidationError):

        InvestigationResult(
            summary="Insufficient information.",
            claims=[],
            recommended_actions=[],
            missing_facts=["payment_method"],
            limitations=[],
            regulatory_families=[],
            needs_clarification=True,
            clarifying_questions=[],
        )


# ==================================================
# Test 12: Valid indeterminate timeline
# ==================================================

def test_indeterminate_timeline():

    timeline = TimelineResult(
        status="indeterminate",
        explanation="Required facts are missing.",
    )

    assert timeline.conditional_deadline is None
    assert timeline.comparison == "not_assessed"


# ==================================================
# Test 13: Reject an unsupported calculated deadline
# ==================================================

def test_indeterminate_with_deadline():

    with pytest.raises(ValidationError):

        TimelineResult(
            status="indeterminate",
            conditional_deadline=date(2026, 12, 31),
            explanation="Required facts are missing.",
        )


# ==================================================
# Test 14: Conditional timeline requires evidence
# ==================================================

def test_conditional_timeline_without_evidence():

    with pytest.raises(ValidationError):

        TimelineResult(
            status="conditional",
            rule_reference="Diagnostic reference",
            trigger_date=date(2026, 1, 1),
            conditional_deadline=date(2026, 3, 2),
            evidence_ids=[],
            explanation="Schema validation test.",
        )


# ==================================================
# Test 15: Reviewer cannot approve unsupported claims
# ==================================================

def test_invalid_review_approval():

    with pytest.raises(ValidationError):

        ReviewResult(
            decision="approve",
            reason="Diagnostic review",
            issues=[],
            unsupported_claims=[
                "Unsupported diagnostic claim"
            ],
            clarifying_questions=[],
        )


# ==================================================
# Test 16: Draft cannot claim submission
# ==================================================

def test_draft_submission_forbidden():

    with pytest.raises(ValidationError):

        DisputeDraft(
            subject="Diagnostic draft",
            body="Schema validation test.",
            submitted=True,
        )


# ==================================================
# Test 17: Completed case requires approval
# ==================================================

def test_completed_case_without_review():

    with pytest.raises(ValidationError):

        CaseReport(
            case_id=uuid4(),
            provider="groq",
            status="completed",
            summary="Diagnostic case.",
            context=CaseContext(),
        )


# ==================================================
# Test 18: Reject unavailable evidence references
# ==================================================

def test_unknown_evidence_reference():

    with pytest.raises(ValidationError):

        CaseReport(
            case_id=uuid4(),
            provider="groq",
            status="incomplete",
            summary="Diagnostic case.",
            context=CaseContext(),
            claims=[
                Claim(
                    text="Diagnostic claim.",
                    evidence_ids=[
                        "nonexistent_test_id"
                    ],
                    conditional=True,
                )
            ],
            evidence=[],
        )


# ==================================================
# Test 19: Missing usage must not become zero
# ==================================================

def test_unknown_token_usage():

    record = UsageRecord(
        provider="groq",
        requested_model="openai/gpt-oss-20b",
        agent="diagnostic",
        operation="test",
        attempt=1,
        status="error",
        latency_seconds=0.1,
        error_type="DiagnosticError",
    )

    assert record.input_tokens is None
    assert record.output_tokens is None
    assert record.total_tokens is None
    assert record.reported_cost is None


# ==================================================
# Test 20: JSON serialization and reconstruction
# ==================================================

def test_case_serialization():

    original = CaseInput(
        description="Duplicate card payment",
        context=CaseContext(
            jurisdiction="US",
            amount=Decimal("25.50"),
            currency="USD",
            transaction_on=date(2026, 12, 1),
        ),
    )

    serialized = original.model_dump_json()

    restored = CaseInput.model_validate_json(
        serialized
    )

    assert restored == original
    assert restored.context.amount == Decimal("25.50")
    assert restored.context.transaction_on == date(
        2026, 12, 1
    )
