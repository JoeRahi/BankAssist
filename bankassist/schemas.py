"""Pydantic data contracts for the BankAssist application."""

from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from bankassist.config import (
    MAX_DESCRIPTION_LENGTH,
    MAX_CLARIFICATIONS,
)


# ==================================================
# Shared types
# ==================================================

Provider = Literal[
    "groq",
    "gemini",
    "openrouter",
]

Jurisdiction = Literal[
    "US",
    "OTHER",
    "UNKNOWN",
]

AssistanceMode = Literal[
    "general",
    "practical",
    "regulatory",
]

AccountPurpose = Literal[
    "consumer",
    "business",
    "unknown",
]

PaymentMethod = Literal[
    "debit_card",
    "credit_card",
    "atm",
    "direct_debit",
    "domestic_transfer",
    "international_transfer",
    "other",
    "unknown",
]

TransactionStatus = Literal[
    "pending",
    "posted",
    "failed",
    "declined",
    "unknown",
    "not_applicable",
]

RegulatoryFamily = Literal[
    "reg_e",
    "reg_z",
    "remittance",
    "general",
]

FactSource = Literal[
    "user_form",
    "user_message",
    "confirmed_followup",
]


# ==================================================
# Shared schema configuration
# ==================================================

class BankAssistSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


# ==================================================
# 1. Banking case context
# ==================================================

class CaseContext(BankAssistSchema):
    """Non-sensitive facts supplied by the user."""

    country_code: str | None = Field(
        default=None,
        pattern=r"^[A-Z]{2}$",
    )

    jurisdiction: Jurisdiction = "UNKNOWN"

    account_purpose: AccountPurpose = "unknown"

    payment_method: PaymentMethod = "unknown"

    transaction_status: TransactionStatus = "unknown"

    authorized: bool | None = None

    amount: Decimal | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )

    currency: str | None = Field(
        default=None,
        pattern=r"^[A-Z]{3}$",
    )

    transaction_on: date | None = None

    discovered_on: date | None = None

    first_statement_sent_on: date | None = None

    ordinary_statement_rule_confirmed: bool | None = None

    notice_received_on: date | None = None

    bank_contacted: bool | None = None

    card_lost_or_stolen: bool | None = None

    card_still_in_possession: bool | None = None

    transfer_received: bool | None = None

    transfer_expected_on: date | None = None

    transfer_received_on: date | None = None

    @model_validator(mode="after")
    def validate_currency_amount(self):

        if self.currency is not None and self.amount is None:
            raise ValueError(
                "A currency requires a transaction amount."
            )

        return self


# ==================================================
# 2. User case input
# ==================================================

class CaseInput(BankAssistSchema):
    """Initial input for a new banking assistance case."""

    description: str = Field(
        min_length=1,
        max_length=MAX_DESCRIPTION_LENGTH,
    )

    context: CaseContext = Field(
        default_factory=CaseContext
    )


# ==================================================
# 3. Confirmed fact provenance
# ==================================================

class FactRecord(BankAssistSchema):
    """Record where a banking fact originated."""

    field_name: str

    value: str

    source: FactSource


# ==================================================
# 4. Retrieved BANKING77 example
# ==================================================

class IntentExample(BankAssistSchema):
    """An authentic BANKING77 training example."""

    id: str

    text: str

    category: str

    dataset: Literal["BANKING77"]

    split: Literal["train"]

    row_number: int = Field(ge=1)

    source_url: str

    distance: float


# ==================================================
# 5. Triage agent structured output
# ==================================================

class TriageResult(BankAssistSchema):
    """Classification and routing decision."""

    intent: str = Field(
        description=(
            "An authentic BANKING77 category, "
            "unknown, or out_of_domain."
        )
    )

    alternative_intents: list[str] = Field(
        description="Other plausible BANKING77 categories."
    )

    certainty: Literal[
        "high",
        "medium",
        "low",
    ] = Field(
        description=(
            "Qualitative assessment of classification "
            "certainty, not a calibrated probability."
        )
    )

    summary: str = Field(
        description="Short neutral summary of the case."
    )

    missing_facts: list[str]

    clarifying_questions: list[str]

    assistance_mode: AssistanceMode = "regulatory"

    route: Literal[
        "assist",
        "investigate",
        "clarify",
        "refer",
    ]

    reason: str

    @model_validator(mode="after")
    def validate_route(self):

        if (
            self.route == "assist"
            and self.assistance_mode == "regulatory"
        ):
            raise ValueError(
                "General assistance requires "
                "general or practical mode."
            )

        if (
            self.route == "investigate"
            and self.assistance_mode != "regulatory"
        ):
            raise ValueError(
                "Investigation requires regulatory mode."
            )

        if self.route == "clarify":

            if not self.clarifying_questions:
                raise ValueError(
                    "Clarification requires a question."
                )

        if len(self.clarifying_questions) > MAX_CLARIFICATIONS:
            raise ValueError(
                "Too many clarification questions."
            )

        return self


# ==================================================
# 6. Retrieved regulatory evidence
# ==================================================

class Evidence(BankAssistSchema):
    """A source-linked passage retrieved from ChromaDB."""

    id: str

    source_id: str

    title: str

    section: str

    text: str

    url: str

    family: RegulatoryFamily

    kind: Literal[
        "regulation_with_commentary",
        "interpretation",
        "guidance",
    ]

    publisher: str

    jurisdiction: Literal["US"]

    source_sha256: str

    text_sha256: str

    token_count: int = Field(
        ge=1,
        le=254,
    )

    distance: float

    review_status: Literal[
        "pending_content_review",
        "content_reviewed",
    ] = "pending_content_review"


# ==================================================
# 7. Evidence-linked claim
# ==================================================

class Claim(BankAssistSchema):
    """An assessment or action linked to retrieved evidence."""

    text: str

    evidence_ids: list[str] = Field(
        description=(
            "Exact identifiers of retrieved passages "
            "supporting this claim."
        )
    )

    conditional: bool = Field(
        description=(
            "Whether the claim depends on facts or "
            "conditions that may require confirmation."
        )
    )


# ==================================================
# 8. Investigator agent structured output
# ==================================================

class InvestigationResult(BankAssistSchema):
    """Evidence-based banking investigation."""

    summary: str

    claims: list[Claim]

    recommended_actions: list[Claim]

    missing_facts: list[str]

    limitations: list[str]

    regulatory_families: list[RegulatoryFamily]

    needs_clarification: bool

    clarifying_questions: list[str]

    @model_validator(mode="after")
    def validate_clarification(self):

        if (
            self.needs_clarification
            and not self.clarifying_questions
        ):
            raise ValueError(
                "Missing clarification questions."
            )

        if len(self.clarifying_questions) > MAX_CLARIFICATIONS:
            raise ValueError(
                "Too many clarification questions."
            )

        return self

# ==================================================
# General banking assistance structured output
# ==================================================

class GeneralAssistanceResult(BankAssistSchema):
    """Non-regulatory banking guidance."""

    answer: str = Field(
        min_length=1,
        description=(
            "A clear and useful answer to the "
            "customer's banking question."
        ),
    )

    recommended_actions: list[str] = Field(
        description=(
            "Practical and safe next steps, "
            "when applicable."
        ),
    )

    missing_facts: list[str] = Field(
        description=(
            "Information that could improve "
            "the guidance."
        ),
    )

    limitations: list[str] = Field(
        description=(
            "Relevant uncertainties, bank-specific "
            "dependencies and coverage limitations."
        ),
    )

# ==================================================
# 9. Deterministic timeline result
# ==================================================

class TimelineResult(BankAssistSchema):
    """Result generated by the local timeline tool."""

    status: Literal[
        "conditional",
        "indeterminate",
    ]

    rule_reference: str | None = None

    trigger_date: date | None = None

    conditional_deadline: date | None = None

    notice_received_on: date | None = None

    comparison: Literal[
        "within_conditional_period",
        "after_conditional_period",
        "not_assessed",
    ] = "not_assessed"

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    explanation: str

    limitations: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_timeline(self):

        if self.status == "conditional":

            if self.trigger_date is None:
                raise ValueError(
                    "Conditional timeline requires a trigger date."
                )

            if self.conditional_deadline is None:
                raise ValueError(
                    "Conditional timeline requires a deadline."
                )

            if not self.rule_reference:
                raise ValueError(
                    "Conditional timeline requires a rule reference."
                )

            if not self.evidence_ids:
                raise ValueError(
                    "Conditional timeline requires evidence."
                )

            if self.conditional_deadline < self.trigger_date:
                raise ValueError(
                    "Deadline cannot precede the trigger date."
                )

        elif self.conditional_deadline is not None:

            raise ValueError(
                "An indeterminate timeline cannot "
                "contain a calculated deadline."
            )

        if (
            self.comparison != "not_assessed"
            and (
                self.status != "conditional"
                or self.notice_received_on is None
            )
        ):
            raise ValueError(
                "A comparison requires a conditional "
                "timeline and a notice receipt date."
            )

        return self


# ==================================================
# 10. Reviewer agent structured output
# ==================================================

class ReviewResult(BankAssistSchema):
    """Review decision for an investigated case."""

    decision: Literal[
        "approve",
        "revise",
        "clarify",
        "refer",
    ]

    reason: str

    issues: list[str]

    unsupported_claims: list[str]

    clarifying_questions: list[str]

    @model_validator(mode="after")
    def validate_decision(self):

        if self.decision == "approve":

            if self.unsupported_claims:
                raise ValueError(
                    "Cannot approve unsupported claims."
                )

            if self.issues:
                raise ValueError(
                    "Cannot approve unresolved review issues."
                )

        if (
            self.decision == "clarify"
            and not self.clarifying_questions
        ):
            raise ValueError(
                "Clarification requires a question."
            )

        if len(self.clarifying_questions) > MAX_CLARIFICATIONS:
            raise ValueError(
                "Too many clarification questions."
            )

        return self


# ==================================================
# 11. Bank dispute draft
# ==================================================

class DisputeDraft(BankAssistSchema):
    """A draft for the user to review and submit independently."""

    subject: str

    body: str

    required_information: list[str] = Field(
        default_factory=list
    )

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    submitted: Literal[False] = False


# ==================================================
# 12. API usage record
# ==================================================

class UsageRecord(BankAssistSchema):
    """Record actual API attempts and reported usage."""

    provider: Provider

    requested_model: str

    reported_model: str | None = None

    agent: str

    operation: str

    attempt: int = Field(ge=1)

    status: Literal[
        "success",
        "error",
        "rate_limited",
    ]

    input_tokens: int | None = Field(
        default=None,
        ge=0,
    )

    output_tokens: int | None = Field(
        default=None,
        ge=0,
    )

    total_tokens: int | None = Field(
        default=None,
        ge=0,
    )

    reported_cost: Decimal | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )

    latency_seconds: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    error_type: str | None = None

    timestamp_utc: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )


# ==================================================
# 13. Final case report
# ==================================================

class CaseReport(BankAssistSchema):
    """Final user-facing result of a BankAssist case."""

    case_id: UUID

    provider: Provider

    status: Literal[
        "completed",
        "referred",
        "incomplete",
    ]

    assistance_mode: AssistanceMode = "regulatory"

    general_assistance: GeneralAssistanceResult | None = None

    intent: str = "unknown"

    summary: str

    context: CaseContext

    confirmed_facts: list[FactRecord] = Field(
        default_factory=list
    )

    urgent_actions: list[str] = Field(
        default_factory=list
    )

    claims: list[Claim] = Field(
        default_factory=list
    )

    recommended_actions: list[Claim] = Field(
        default_factory=list
    )

    evidence: list[Evidence] = Field(
        default_factory=list
    )

    timeline: TimelineResult | None = None

    review: ReviewResult | None = None

    dispute_draft: DisputeDraft | None = None

    missing_facts: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )

    usage: list[UsageRecord] = Field(
        default_factory=list
    )

    disclaimer: str = (
        "BankAssist provides general informational "
        "assistance, not legal or financial advice. "
        "It cannot verify transactions, determine fraud, "
        "guarantee reimbursement, or submit disputes."
    )

    @model_validator(mode="after")
    def validate_report(self):

        approved = (
            self.review is not None
            and self.review.decision == "approve"
        )

        if self.status == "completed" and not approved:
            raise ValueError(
                "Completed cases require reviewer approval."
            )

        if self.dispute_draft is not None:

            if self.status != "completed" or not approved:
                raise ValueError(
                    "Dispute drafts require a completed "
                    "and approved case."
                )

        if self.assistance_mode == "regulatory":

            if self.general_assistance is not None:
                raise ValueError(
                    "Regulatory reports cannot contain "
                    "general assistance output."
                )

        else:

            if (
                self.claims
                or self.recommended_actions
                or self.evidence
                or self.timeline is not None
                or self.dispute_draft is not None
            ):
                raise ValueError(
                    "General assistance cannot contain "
                    "regulatory investigation outputs."
                )

            if (
                self.status == "completed"
                and self.general_assistance is None
            ):
                raise ValueError(
                    "Completed general assistance "
                    "requires an answer."
                )

            if (
                self.status != "completed"
                and self.general_assistance is not None
            ):
                raise ValueError(
                    "Unapproved general assistance "
                    "cannot be published."
                )


        available_ids = {
            item.id for item in self.evidence
        }

        for claim in self.claims + self.recommended_actions:

            if not set(claim.evidence_ids).issubset(
                available_ids
            ):
                raise ValueError(
                    "Claim references unavailable evidence."
                )

        if self.timeline is not None:

            if not set(
                self.timeline.evidence_ids
            ).issubset(available_ids):
                raise ValueError(
                    "Timeline references unavailable evidence."
                )

        if self.dispute_draft is not None:

            if not set(
                self.dispute_draft.evidence_ids
            ).issubset(available_ids):
                raise ValueError(
                    "Draft references unavailable evidence."
                )

        return self
