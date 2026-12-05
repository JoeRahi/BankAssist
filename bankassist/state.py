"""Shared Pydantic state for the BankAssist LangGraph workflow."""

from datetime import datetime, timezone
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from bankassist.config import (
    DEFAULT_PROVIDER,
    MAX_CLARIFICATIONS,
    MAX_REVISIONS,
)

from bankassist.schemas import (
    Provider,
    AssistanceMode,
    CaseInput,
    CaseContext,
    FactRecord,
    IntentExample,
    TriageResult,
    Evidence,
    InvestigationResult,
    GeneralAssistanceResult,
    TimelineResult,
    ReviewResult,
    DisputeDraft,
    UsageRecord,
    CaseReport,
)


# ==================================================
# Workflow status and routing types
# ==================================================

CaseStatus = Literal[
    "new",
    "in_progress",
    "awaiting_clarification",
    "completed",
    "referred",
    "incomplete",
]

WorkflowRoute = Literal[
    "triage",
    "assist",
    "investigate",
    "clarify",
    "review",
    "revise",
    "approve",
    "refer",
    "incomplete",
    "finalize",
]


# ==================================================
# Clarification history
# ==================================================

class ClarificationRecord(BaseModel):
    """A sanitized user clarification."""

    model_config = ConfigDict(
        extra="forbid"
    )

    questions: list[str]

    answer: str

    timestamp_utc: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )


# ==================================================
# Actual workflow execution trace
# ==================================================

MAX_HISTORY_TURNS = 3


class ConversationTurn(BaseModel):
    """Context from a previous approved banking response."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=4000,
    )

    answer_summary: str = Field(
        min_length=1,
        max_length=4000,
    )

    reviewed_points: list[str] = Field(
        default_factory=list,
        max_length=8,
    )

    clarifications: list[ClarificationRecord] = Field(
        default_factory=list,
        max_length=MAX_CLARIFICATIONS,
    )


class NodeTrace(BaseModel):
    """Record an actual graph node execution."""

    model_config = ConfigDict(
        extra="forbid"
    )

    node: str

    decision: str

    timestamp_utc: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )


# ==================================================
# Shared LangGraph state
# ==================================================

class BankingState(BaseModel):
    """State shared by all BankAssist workflow nodes."""

    model_config = ConfigDict(
        extra="forbid"
    )

    # ------------------------------------------------
    # Case identity and configuration
    # ------------------------------------------------

    case_id: UUID = Field(
        default_factory=uuid4
    )

    provider: Provider = DEFAULT_PROVIDER

    status: CaseStatus = "new"

    route: WorkflowRoute | None = None

    # ------------------------------------------------
    # Original user input and confirmed context
    # ------------------------------------------------

    case_input: CaseInput

    context: CaseContext

    conversation_history: list[ConversationTurn] = Field(
        default_factory=list,
        max_length=MAX_HISTORY_TURNS,
    )

    confirmed_facts: list[FactRecord] = Field(
        default_factory=list
    )


    # ------------------------------------------------
    # Privacy and safety
    # ------------------------------------------------

    privacy_checked: bool = False

    safe_description: str | None = None

    privacy_warnings: list[str] = Field(
        default_factory=list
    )

    urgent_actions: list[str] = Field(
        default_factory=list
    )

    # ------------------------------------------------
    # LangChain message history
    # ------------------------------------------------

    messages: Annotated[
        list[AnyMessage],
        add_messages,
    ] = Field(
        default_factory=list
    )

    # ------------------------------------------------
    # Agent 1: Triage
    # ------------------------------------------------

    intent_examples: list[IntentExample] = Field(
        default_factory=list
    )

    triage: TriageResult | None = None
    assistance_mode: AssistanceMode | None = None

    # ------------------------------------------------
    # Human clarification
    # ------------------------------------------------

    clarification_questions: list[str] = Field(
        default_factory=list
    )

    clarification_history: list[
        ClarificationRecord
    ] = Field(
        default_factory=list
    )

    clarification_count: int = Field(
        default=0,
        ge=0,
        le=MAX_CLARIFICATIONS,
    )

    # ------------------------------------------------
    # Agent 2: Investigator
    # ------------------------------------------------

    evidence: list[Evidence] = Field(
        default_factory=list
    )

    investigation: InvestigationResult | None = None

    general_assistance: GeneralAssistanceResult | None = None

    timeline: TimelineResult | None = None

    # ------------------------------------------------
    # Agent 3: Reviewer
    # ------------------------------------------------

    review: ReviewResult | None = None

    revision_count: int = Field(
        default=0,
        ge=0,
        le=MAX_REVISIONS,
    )

    dispute_draft: DisputeDraft | None = None

    # ------------------------------------------------
    # API usage and execution trace
    # ------------------------------------------------

    usage: list[UsageRecord] = Field(
        default_factory=list
    )

    trace: list[NodeTrace] = Field(
        default_factory=list
    )

    # ------------------------------------------------
    # Errors and final result
    # ------------------------------------------------

    error_message: str | None = None

    final_report: CaseReport | None = None


# ==================================================
# Create a new isolated banking case
# ==================================================

def new_case_state(
    case_input: CaseInput,
    provider: Provider = DEFAULT_PROVIDER,
) -> BankingState:
    """Create an independent initial state."""

    return BankingState(
        case_id=uuid4(),
        provider=provider,
        case_input=case_input.model_copy(
            deep=True
        ),
        context=case_input.context.model_copy(
            deep=True
        ),
        status="new",
    )


# ==================================================
# LangGraph checkpoint configuration
# ==================================================

def get_thread_config(
    state: BankingState,
) -> dict:
    """Use a unique checkpoint thread for each case."""

    return {
        "configurable": {
            "thread_id": str(state.case_id)
        }
    }


# ==================================================
# Clarification and revision guards
# ==================================================

def can_clarify(
    state: BankingState,
) -> bool:
    """Check whether further clarification is allowed."""

    return (
        state.clarification_count
        < MAX_CLARIFICATIONS
    )


def can_revise(
    state: BankingState,
) -> bool:
    """Check whether another revision is allowed."""

    return (
        state.revision_count
        < MAX_REVISIONS
    )


# ==================================================
# Append an actual workflow trace entry
# ==================================================

def trace_step(
    state: BankingState,
    node: str,
    decision: str,
) -> list[NodeTrace]:
    """Return updated trace without mutating the state."""

    entry = NodeTrace(
        node=node,
        decision=decision,
    )

    return [
        *state.trace,
        entry,
    ]


# ==================================================
# Append actual API usage records
# ==================================================

def append_usage(
    state: BankingState,
    records: list[UsageRecord],
) -> list[UsageRecord]:
    """Return updated usage history."""

    return [
        *state.usage,
        *records,
    ]


# ==================================================
# Reset investigation after clarification or revision
# ==================================================

def clear_investigation() -> dict:
    """Remove stale findings before clarification or revision."""

    return {
        "evidence": [],
        "investigation": None,
        "general_assistance": None,
        "timeline": None,
        "review": None,
        "dispute_draft": None,
        "final_report": None,
    }
