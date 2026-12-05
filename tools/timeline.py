"""Deterministic conditional Regulation E timeline tool."""

from datetime import date, timedelta
from typing import Literal

from langchain_core.tools import tool

from bankassist.schemas import (
    CaseContext,
    Evidence,
    TimelineResult,
)

from tools.regulation_search import validate_evidence


# ==================================================
# Reviewed rule and source passage
# ==================================================

RULE_REFERENCE = "12 CFR 1005.11(b)(1)(i)"

RULE_DAYS = 60

RULE_EVIDENCE_ID = (
    "reg_e_1005_11:0010:fd1abe3d0ce3"
)

RULE_SOURCE_URL = (
    "https://www.consumerfinance.gov/"
    "rules-policy/regulations/1005/11/"
)

RULE_TEXT = (
    "(i) Is received by the institution no later "
    "than 60 days after the institution sends "
    "the periodic statement or provides the "
    "passbook documentation, required by "
    "§ 1005.9, on which the alleged error "
    "is first reflected;"
)


# ==================================================
# Narrow supported scope
# ==================================================

SUPPORTED_TIMELINE_METHODS = {
    "card_payment_not_recognised": {
        "debit_card",
    },
    "transaction_charged_twice": {
        "debit_card",
    },
    "cash_withdrawal_not_recognised": {
        "atm",
    },
    "direct_debit_payment_not_recognised": {
        "direct_debit",
    },
}


COMMON_LIMITATIONS = (
    "This calculation concerns only the ordinary "
    "notice timing provision of Regulation E.",

    "It does not determine whether the institution "
    "must reimburse the consumer.",

    "Unauthorized-transfer liability under "
    "12 CFR 1005.6 is a separate issue.",

    "Special circumstances and other notice "
    "requirements may affect the result.",

    "Contact the financial institution promptly "
    "rather than waiting for the calculated date.",
)


# ==================================================
# Indeterminate result
# ==================================================

def indeterminate(
    explanation: str,
) -> TimelineResult:
    """Return a safe result when calculation is unsupported."""

    return TimelineResult(
        status="indeterminate",
        explanation=explanation,
        limitations=list(
            COMMON_LIMITATIONS
        ),
    )


# ==================================================
# Verify the reviewed rule passage
# ==================================================

def find_rule_evidence(
    evidence_records: list[Evidence],
) -> Evidence | None:
    """Find and verify the specific reviewed rule extract."""

    for item in evidence_records:

        if item.id != RULE_EVIDENCE_ID:
            continue

        verified = validate_evidence(
            item.model_dump(mode="json")
        )

        if verified.source_id != "reg_e_1005_11":
            continue

        if verified.url != RULE_SOURCE_URL:
            continue

        if verified.family != "reg_e":
            continue

        if verified.kind != "regulation_with_commentary":
            continue

        normalized_text = " ".join(
            verified.text.split()
        )

        if RULE_TEXT not in normalized_text:
            continue

        return verified

    return None


# ==================================================
# Actual deterministic date calculation
# ==================================================

def calculate_dispute_timeline(
    context: CaseContext,
    intent: str,
    evidence: list[Evidence],
) -> TimelineResult:
    """Calculate a conditional ordinary notice period."""

    # US consumer banking cases only.

    if context.jurisdiction != "US":

        return indeterminate(
            "US jurisdiction has not been confirmed."
        )

    if context.account_purpose != "consumer":

        return indeterminate(
            "A consumer-purpose account is required."
        )

    # Restrict calculation to supported case types.

    allowed_methods = (
        SUPPORTED_TIMELINE_METHODS.get(intent)
    )

    if allowed_methods is None:

        return indeterminate(
            "This banking issue is outside the "
            "supported timeline calculation scope."
        )

    if context.payment_method not in allowed_methods:

        return indeterminate(
            "The payment method is unknown or "
            "outside the supported Regulation E scope."
        )

    if context.transaction_status != "posted":

        return indeterminate(
            "The transaction must be confirmed as posted."
        )

    if (
        intent != "transaction_charged_twice"
        and context.authorized is not False
    ):

        return indeterminate(
            "The alleged unauthorized transaction "
            "has not been confirmed by the user."
        )

    # Avoid conflating loss/theft liability rules
    # with ordinary error-notice timing.

    if (
        context.card_lost_or_stolen is True
        or context.card_still_in_possession is False
    ):

        return indeterminate(
            "Reported card loss or theft requires "
            "separate regulatory analysis."
        )

    if context.ordinary_statement_rule_confirmed is not True:

        return indeterminate(
            "The ordinary periodic statement scenario "
            "has not been confirmed."
        )

    # Require the actual first statement date.

    trigger = context.first_statement_sent_on

    if trigger is None:

        return indeterminate(
            "The date when the first periodic statement "
            "reflecting the alleged error was sent "
            "is required."
        )

    today = date.today()

    if trigger > today:

        return indeterminate(
            "The statement date cannot be in the future."
        )

    if (
        context.transaction_on is not None
        and context.transaction_on > trigger
    ):

        return indeterminate(
            "The statement date precedes the supplied "
            "transaction date. Confirm the dates."
        )

    notice = context.notice_received_on

    if notice is not None:

        if notice > today:

            return indeterminate(
                "The notice receipt date cannot "
                "be in the future."
            )

        if context.bank_contacted is False:

            return indeterminate(
                "The supplied notice receipt date "
                "conflicts with the bank-contact status."
            )

        if (
            context.transaction_on is not None
            and notice < context.transaction_on
        ):

            return indeterminate(
                "The notice receipt date precedes "
                "the alleged transaction."
            )

    # Require actual source-linked evidence.

    try:

        rule_evidence = find_rule_evidence(
            evidence
        )

    except (ValueError, TypeError):

        return indeterminate(
            "The supplied regulatory evidence "
            "failed integrity verification."
        )

    if rule_evidence is None:

        return indeterminate(
            "The required reviewed regulatory passage "
            "was not retrieved."
        )

    # Deterministic calendar arithmetic.

    try:

        deadline = trigger + timedelta(
            days=RULE_DAYS
        )

    except OverflowError:

        return indeterminate(
            "The supplied date cannot be processed."
        )

    comparison = "not_assessed"

    limitations = list(
        COMMON_LIMITATIONS
    )

    if notice is not None:

        if notice < trigger:

            limitations.append(
                "Notice predates the statement. "
                "The timing comparison has not "
                "been assessed."
            )

        elif notice <= deadline:

            comparison = (
                "within_conditional_period"
            )

        else:

            comparison = (
                "after_conditional_period"
            )

    else:

        limitations.append(
            "No actual notice receipt date was supplied."
        )

    explanation = (
        f"Assuming the ordinary notice timing rule "
        f"in {RULE_REFERENCE} applies, adding "
        f"{RULE_DAYS} calendar days to the supplied "
        f"first statement date of {trigger.isoformat()} "
        f"gives {deadline.isoformat()}. "
        f"This is a conditional timing calculation, "
        f"not a determination of legal rights, "
        f"liability or entitlement to reimbursement."
    )

    return TimelineResult(
        status="conditional",
        rule_reference=RULE_REFERENCE,
        trigger_date=trigger,
        conditional_deadline=deadline,
        notice_received_on=notice,
        comparison=comparison,
        evidence_ids=[
            rule_evidence.id
        ],
        explanation=explanation,
        limitations=limitations,
    )


# ==================================================
# Create a context-bound LangChain tool
# ==================================================

def make_timeline_tool(
    context: CaseContext,
    intent: str,
    evidence: list[Evidence],
):
    """Bind the tool to confirmed case facts and evidence."""

    fixed_context = context.model_copy(
        deep=True
    )

    fixed_evidence = [
        item.model_copy(deep=True)
        for item in evidence
    ]

    @tool("calculate_dispute_timeline")
    def bound_timeline(
        rule: Literal["ordinary_statement_notice"],
    ) -> dict:
        """Calculate the conditional ordinary Regulation E notice period.

        Uses application-supplied case facts and retrieved
        regulatory evidence. Does not accept invented dates,
        liability estimates or unsupported legal rules.

        Returns an indeterminate result when the required
        facts or regulatory evidence are unavailable.
        """

        result = calculate_dispute_timeline(
            context=fixed_context,
            intent=intent,
            evidence=fixed_evidence,
        )

        return result.model_dump(
            mode="json"
        )

    return bound_timeline
