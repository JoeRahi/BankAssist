"""Deterministic preparation of reviewed banking dispute drafts."""

from typing import Literal

from langchain_core.tools import tool

from bankassist.schemas import (
    CaseContext,
    ReviewResult,
    DisputeDraft,
)

from tools.intent_search import is_supported_intent


# ==================================================
# Supported dispute descriptions
# ==================================================

ISSUE_DESCRIPTIONS = {

    "card_payment_not_recognised":
        "a card payment that I may not recognize",

    "cash_withdrawal_not_recognised":
        "a cash withdrawal that I may not recognize",

    "compromised_card":
        "a possible compromise of my card information",

    "lost_or_stolen_card":
        "a potentially lost or stolen card",

    "direct_debit_payment_not_recognised":
        "a direct debit payment that I may not recognize",

    "failed_transfer":
        "a transfer that may not have completed successfully",

    "transaction_charged_twice":
        "a possible duplicate transaction charge",

    "transfer_not_received_by_recipient":
        "a transfer that may not have reached the recipient",
}


PAYMENT_METHOD_NAMES = {
    "debit_card": "Debit card",
    "credit_card": "Credit card",
    "atm": "ATM transaction",
    "direct_debit": "Direct debit",
    "domestic_transfer": "Domestic transfer",
    "international_transfer": "International transfer",
    "other": "Other payment method",
}


# ==================================================
# Review and scope validation
# ==================================================

def validate_draft_eligibility(
    context: CaseContext,
    intent: str,
    review: ReviewResult,
):
    """Reject drafts outside the approved application scope."""

    review = ReviewResult.model_validate(
        review.model_dump()
    )

    if review.decision != "approve":

        raise ValueError(
            "Dispute preparation requires reviewer approval."
        )

    if review.issues or review.unsupported_claims:

        raise ValueError(
            "Unresolved review issues prevent draft creation."
        )

    if context.jurisdiction != "US":

        raise ValueError(
            "US jurisdiction must be confirmed."
        )

    if context.account_purpose != "consumer":

        raise ValueError(
            "A consumer-purpose account is required."
        )

    if not is_supported_intent(intent):

        raise ValueError(
            "This intent is outside the supported "
            "dispute preparation scope."
        )

    if intent not in ISSUE_DESCRIPTIONS:

        raise ValueError(
            "No approved dispute template is available."
        )


# ==================================================
# Format user-supplied transaction information
# ==================================================

def format_case_details(
    context: CaseContext,
) -> list[str]:
    """Include only available user-supplied case facts."""

    details = []

    if context.payment_method in PAYMENT_METHOD_NAMES:

        details.append(
            "Payment method: "
            + PAYMENT_METHOD_NAMES[
                context.payment_method
            ]
        )

    if context.transaction_status not in {
        "unknown",
        "not_applicable",
    }:

        details.append(
            "Reported transaction status: "
            + context.transaction_status.capitalize()
        )

    if context.amount is not None:

        if context.currency is not None:

            details.append(
                f"Reported amount: "
                f"{context.amount:f} "
                f"{context.currency}"
            )

        else:

            details.append(
                f"Reported amount: "
                f"{context.amount:f} "
                "(currency not yet specified)"
            )

    date_fields = {

        "transaction_on":
            "Transaction date",

        "discovered_on":
            "Date the issue was discovered",

        "first_statement_sent_on":
            "Date the relevant statement was sent",

        "notice_received_on":
            "Reported date the institution received notice",

        "transfer_expected_on":
            "Expected transfer receipt date",

        "transfer_received_on":
            "Reported transfer receipt date",
    }

    for field_name, label in date_fields.items():

        value = getattr(
            context,
            field_name,
        )

        if value is not None:

            details.append(
                f"{label}: {value.isoformat()}"
            )

    if context.authorized is False:

        details.append(
            "I report that I did not authorize "
            "the transaction in question."
        )

    elif context.authorized is True:

        details.append(
            "I report that the transaction "
            "was authorized."
        )

    if context.card_lost_or_stolen is True:

        details.append(
            "I report that my card was lost or stolen."
        )

    if context.bank_contacted is True:

        details.append(
            "I have previously contacted "
            "the financial institution about this matter."
        )

    return details


# ==================================================
# Identify information the user may need to add
# ==================================================

def get_required_information(
    context: CaseContext,
    intent: str,
) -> list[str]:
    """List missing details without requesting secrets."""

    missing = []

    if context.payment_method == "unknown":

        missing.append(
            "Confirm the payment method."
        )

    if context.transaction_on is None:

        missing.append(
            "Add the relevant transaction date, "
            "if applicable and available."
        )

    if context.amount is None:

        missing.append(
            "Add the disputed amount, if applicable."
        )

    if context.currency is None:

        missing.append(
            "Confirm the transaction currency, "
            "if applicable."
        )

    if context.transaction_status == "unknown":

        missing.append(
            "Confirm whether the transaction "
            "is pending, posted, failed or declined."
        )

    if intent in {
        "failed_transfer",
        "transfer_not_received_by_recipient",
    }:

        missing.append(
            "Provide relevant transfer confirmation "
            "through the institution's secure channel."
        )

    missing.append(
        "Verify all details before sending this draft."
    )

    missing.append(
        "Provide any necessary account identification "
        "only through the institution's official "
        "secure communication channel."
    )

    return missing


# ==================================================
# Intent-specific requests
# ==================================================

def get_requested_resolution(
    intent: str,
) -> str:
    """Return a neutral request for investigation."""

    if intent == "transaction_charged_twice":

        return (
            "Please check whether a duplicate charge "
            "occurred and explain any appropriate "
            "correction or next steps."
        )

    if intent in {
        "compromised_card",
        "lost_or_stolen_card",
    }:

        return (
            "Please advise me on securing the affected "
            "card or account, reviewing recent activity "
            "and arranging replacement if appropriate."
        )

    if intent in {
        "failed_transfer",
        "transfer_not_received_by_recipient",
    }:

        return (
            "Please investigate the transfer status, "
            "explain what occurred and advise me on "
            "the available resolution options."
        )

    return (
        "Please investigate the reported activity, "
        "explain the available dispute procedure "
        "and advise me on the appropriate next steps."
    )


# ==================================================
# Actual deterministic draft generation
# ==================================================

def prepare_dispute_case(
    context: CaseContext,
    intent: str,
    review: ReviewResult,
) -> DisputeDraft:
    """Generate a neutral draft after reviewer approval."""

    validate_draft_eligibility(
        context=context,
        intent=intent,
        review=review,
    )

    issue = ISSUE_DESCRIPTIONS[intent]

    details = format_case_details(
        context
    )

    resolution = get_requested_resolution(
        intent
    )

    paragraphs = [

        "Dear Customer Support / Dispute Resolution Team,",

        (
            "I am writing to request assistance "
            f"regarding {issue}."
        ),
    ]

    if details:

        paragraphs.append(
            "The information currently available is:\n"
            + "\n".join(
                f"- {detail}"
                for detail in details
            )
        )

    paragraphs.extend([

        resolution,

        (
            "Please acknowledge receipt of this request "
            "and let me know whether any additional "
            "information or documentation is required."
        ),

        (
            "I would appreciate an explanation of "
            "the investigation outcome and any "
            "appropriate resolution."
        ),

        "Thank you for your assistance.",

        "Kind regards,\n[Your name]",
    ])

    body = "\n\n".join(
        paragraphs
    )

    return DisputeDraft(
        subject=(
            "Request for investigation of banking issue"
        ),
        body=body,
        required_information=get_required_information(
            context,
            intent,
        ),
        evidence_ids=[],
        submitted=False,
    )


# ==================================================
# Context-bound LangChain tool
# ==================================================

def make_case_builder_tool(
    context: CaseContext,
    intent: str,
    review: ReviewResult,
):
    """Bind draft preparation to reviewed case information."""

    fixed_context = context.model_copy(
        deep=True
    )

    fixed_review = review.model_copy(
        deep=True
    )

    validate_draft_eligibility(
        context=fixed_context,
        intent=intent,
        review=fixed_review,
    )

    @tool("prepare_dispute_case")
    def bound_case_builder(
        action: Literal["prepare_draft"],
    ) -> dict:
        """Prepare a neutral banking dispute draft.

        Uses confirmed application-supplied case context
        and a completed reviewer approval.

        Does not accept invented transaction information,
        submit disputes, access bank accounts or guarantee
        reimbursement.

        The user must review the generated draft before
        submitting it independently.
        """

        draft = prepare_dispute_case(
            context=fixed_context,
            intent=intent,
            review=fixed_review,
        )

        return draft.model_dump(
            mode="json"
        )

    return bound_case_builder
