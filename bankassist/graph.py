"""BankAssist multi-agent LangGraph orchestration."""

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from langgraph.checkpoint.memory import MemorySaver

from langgraph.types import (
    interrupt,
    Command,
)

from bankassist.config import (
    DEFAULT_PROVIDER,
    MAX_CLARIFICATIONS,
    MAX_REVISIONS,
)

from bankassist.schemas import (
    CaseInput,
    CaseContext,
    CaseReport,
    FactRecord,
)

from bankassist.state import (
    BankingState,
    ClarificationRecord,
    ConversationTurn,
    MAX_HISTORY_TURNS,
    new_case_state,
    get_thread_config,
    can_clarify,
    can_revise,
    clear_investigation,
    trace_step,
)

from bankassist.privacy import (
    screen_text,
    get_urgent_actions,
)

from bankassist.messages import (
    to_json,
    validate_conversation_history,
)

from agents.triage import triage_node
from agents.investigator import investigator_node
from agents.reviewer import reviewer_node


DISCLAIMER = (
    "BankAssist provides international general banking "
    "information and specialized US consumer banking "
    "regulatory assistance within its supported scope. "
    "It does not provide professional legal or financial "
    "advice, verify transactions, determine liability, "
    "guarantee reimbursement or submit disputes. "
    "General assistance is not independently verified "
    "regulatory guidance. Contact your financial "
    "institution through its official secure channels "
    "when appropriate."
)

# ==================================================
# Confirmed facts and provenance
# ==================================================

def collect_confirmed_facts(
    context: CaseContext,
    source="user_form",
    existing=None,
    changed_fields=None,
) -> list[FactRecord]:
    """Record explicit user-supplied facts, not LLM guesses."""

    facts = {
        item.field_name: item
        for item in (existing or [])
    }

    values = context.model_dump(mode="json")

    for field_name, value in values.items():

        if (
            changed_fields is not None
            and field_name not in changed_fields
        ):

            continue

        if (
            value is None
            or value in ("unknown", "UNKNOWN")
        ):

            facts.pop(field_name, None)
            continue

        facts[field_name] = FactRecord(
            field_name=field_name,
            value=str(value),
            source=source,
        )

    return list(facts.values())


# ==================================================
# Common incomplete-case update
# ==================================================

def incomplete_update(
    state: BankingState,
    node: str,
    reason: str,
) -> dict:

    return {
        "route": "incomplete",
        "status": "incomplete",
        "error_message": reason,
        "clarification_questions": [],
        "dispute_draft": None,
        "final_report": None,
        "trace": trace_step(
            state,
            node,
            "incomplete",
        ),
    }


# ==================================================
# Node 1: Validate the initial case
# ==================================================

def validate_case_node(
    state: BankingState,
) -> dict:

    try:

        case = CaseInput.model_validate(
            state.case_input.model_dump()
        )

        context = CaseContext.model_validate(
            case.context.model_dump()
        )

    except (ValueError, TypeError):

        return incomplete_update(
            state,
            "validate_case",
            "Invalid initial case information.",
        )

    return {
        "context": context,
        "confirmed_facts": collect_confirmed_facts(
            context,
            source="user_form",
        ),
        "status": "in_progress",
        "route": "triage",
        "error_message": None,
        "trace": trace_step(
            state,
            "validate_case",
            "validated",
        ),
    }


# ==================================================
# Node 2: Privacy and urgent safety checks
# ==================================================

def safety_precheck_node(
    state: BankingState,
) -> dict:

    screened = screen_text(
        state.case_input.description
    )

    if screened.blocked:

        return {
            **incomplete_update(
                state,
                "safety_precheck",
                "The case failed privacy screening.",
            ),
            "privacy_checked": False,
            "safe_description": None,
            "privacy_warnings": screened.warnings,
        }

    urgent_actions = get_urgent_actions(
        screened.safe_text,
        state.context,
    )

    return {
        "privacy_checked": True,
        "safe_description": screened.safe_text,
        "privacy_warnings": screened.warnings,
        "urgent_actions": urgent_actions,
        "route": "triage",
        "trace": trace_step(
            state,
            "safety_precheck",
            "screened",
        ),
    }


# ==================================================
# Validate explicit clarification updates
# ==================================================

def validate_clarification(
    state: BankingState,
    answer: str,
    context_updates: dict | None = None,
):
    """Validate follow-up text and explicit form updates."""

    if not isinstance(answer, str):

        raise ValueError(
            "Clarification must be text."
        )

    updates = (
        {}
        if context_updates is None
        else context_updates
    )

    if not isinstance(updates, dict):

        raise ValueError(
            "Context updates must be a dictionary."
        )

    allowed_fields = set(
        CaseContext.model_fields
    )

    if not set(updates).issubset(
        allowed_fields
    ):

        raise ValueError(
            "Unsupported clarification field."
        )

    if not answer.strip():

        if not updates:

            raise ValueError(
                "Provide a clarification response."
            )

        answer = (
            "User explicitly updated the case context."
        )

    screened = screen_text(answer)

    if screened.blocked:

        raise ValueError(
            "Clarification failed privacy screening."
        )

    context = CaseContext.model_validate({
        **state.context.model_dump(),
        **updates,
    })

    return screened.safe_text, context


# ==================================================
# Node: Human-in-the-loop clarification
# ==================================================

def clarification_node(
    state: BankingState,
) -> dict:

    if not can_clarify(state):

        return incomplete_update(
            state,
            "clarification",
            "The clarification limit has been reached.",
        )

    questions = state.clarification_questions

    if not questions:

        return incomplete_update(
            state,
            "clarification",
            "No valid clarification questions exist.",
        )

    # LangGraph pauses here and checkpoints the case.
    # Command(resume=...) supplies the response later.

    response = interrupt({
        "type": "clarification",
        "case_id": str(state.case_id),
        "questions": questions,
        "round": state.clarification_count + 1,
        "maximum_rounds": MAX_CLARIFICATIONS,
        "context": state.context.model_dump(
            mode="json"
        ),
    })

    try:

        if not isinstance(response, dict):

            raise ValueError(
                "Invalid clarification response."
            )

        updates = response.get(
            "context_updates",
            {},
        )

        answer, context = validate_clarification(
            state,
            response.get("answer", ""),
            updates,
        )

    except (ValueError, TypeError):

        return incomplete_update(
            state,
            "clarification",
            "Invalid or unsafe clarification response.",
        )

    history = [
        *state.clarification_history,
        ClarificationRecord(
            questions=questions,
            answer=answer,
        ),
    ]

    confirmed_facts = collect_confirmed_facts(
        context,
        source="confirmed_followup",
        existing=state.confirmed_facts,
        changed_fields=set(updates),
    )

    urgent_actions = list(dict.fromkeys([
        *state.urgent_actions,
        *get_urgent_actions(
            answer,
            context,
        ),
    ]))

    return {
        **clear_investigation(),
        "context": context,
        "confirmed_facts": confirmed_facts,
        "clarification_history": history,
        "clarification_count":
            state.clarification_count + 1,
        "clarification_questions": [],
        "urgent_actions": urgent_actions,
        "intent_examples": [],
        "triage": None,
        "assistance_mode": None,
        "status": "in_progress",
        "route": "triage",
        "error_message": None,
        "trace": trace_step(
            state,
            "clarification",
            "resumed",
        ),
    }


# ==================================================
# Node: Bounded investigation revision
# ==================================================

def revision_node(
    state: BankingState,
) -> dict:
    """Revise general assistance or regulatory findings."""

    if not can_revise(state):

        return incomplete_update(
            state,
            "revision",
            "The assistance revision limit "
            "has been reached.",
        )

    if (
        state.review is None
        or state.review.decision != "revise"
    ):

        return incomplete_update(
            state,
            "revision",
            "No valid reviewer feedback exists.",
        )

    if state.triage is None:

        return incomplete_update(
            state,
            "revision",
            "No valid triage decision exists.",
        )

    # Select the original assistance route.

    if (
        state.triage.route == "assist"
        and state.assistance_mode in {
            "general",
            "practical",
        }
        and state.assistance_mode
        == state.triage.assistance_mode
    ):

        next_route = "assist"

    elif (
        state.triage.route == "investigate"
        and state.triage.assistance_mode == "regulatory"
        and state.assistance_mode in {
            None,
            "regulatory",
        }
    ):

        next_route = "investigate"

    else:

        return incomplete_update(
            state,
            "revision",
            "Invalid assistance mode for revision.",
        )

    # Remove outdated answers while preserving
    # reviewer feedback for the Investigator.

    return {
        **clear_investigation(),
        "review": state.review,
        "revision_count": state.revision_count + 1,
        "clarification_questions": [],
        "status": "in_progress",
        "route": next_route,
        "error_message": None,
        "trace": trace_step(
            state,
            "revision",
            (
                "assist_again"
                if next_route == "assist"
                else "investigate_again"
            ),
        ),
    }




# ==================================================
# Node: Final report construction
# ==================================================

def finalize_node(
    state: BankingState,
) -> dict:
    """Publish only approved banking assistance."""

    triage = state.triage

    intent = (
        triage.intent
        if triage is not None
        else "unknown"
    )

    assistance_mode = (
        state.assistance_mode
        or (
            triage.assistance_mode
            if triage is not None
            else "regulatory"
        )
    )

    # ---------------------------------------------
    # 1. Common approval requirements
    # ---------------------------------------------

    reviewer_approved = (
        state.privacy_checked
        and state.route == "approve"
        and triage is not None
        and intent != "out_of_domain"
        and state.review is not None
        and state.review.decision == "approve"
        and not state.review.issues
        and not state.review.unsupported_claims
    )

    # ---------------------------------------------
    # 2. General assistance approval requirements
    # ---------------------------------------------

    approved_general = (
        reviewer_approved
        and assistance_mode in {
            "general",
            "practical",
        }
        and state.assistance_mode == assistance_mode
        and triage.route == "assist"
        and triage.assistance_mode == assistance_mode
        and state.general_assistance is not None
        and state.investigation is None
        and not state.evidence
        and state.timeline is None
        and state.dispute_draft is None
    )

    # ---------------------------------------------
    # 3. Regulatory approval requirements
    # ---------------------------------------------

    approved_regulatory = (
        reviewer_approved
        and assistance_mode == "regulatory"
        and triage.route == "investigate"
        and triage.assistance_mode == "regulatory"
        and state.context.jurisdiction == "US"
        and state.context.account_purpose == "consumer"
        and state.investigation is not None
        and not state.investigation.needs_clarification
        and state.general_assistance is None
        and state.timeline is not None
        and state.dispute_draft is not None
        and bool(state.evidence)
    )

    # ---------------------------------------------
    # 4. Initialize safe report fields
    # ---------------------------------------------

    limitations = [
        (
            "Automated LLM review does not guarantee "
            "factual or legal correctness."
        ),
    ]

    missing_facts = []

    general_answer = None

    claims = []
    actions = []
    evidence = []

    timeline = None
    review = None
    draft = None

    if triage is not None:

        missing_facts.extend(
            triage.missing_facts
        )

    # ---------------------------------------------
    # 5. Publish approved general assistance
    # ---------------------------------------------

    if approved_general:

        status = "completed"

        general_answer = state.general_assistance

        summary = general_answer.answer

        review = state.review

        missing_facts.extend(
            general_answer.missing_facts
        )

        limitations.extend(
            general_answer.limitations
        )

        limitations.append(
            "General banking assistance is not "
            "supported by a verified regulatory "
            "evidence investigation."
        )

    # ---------------------------------------------
    # 6. Publish approved regulatory investigation
    # ---------------------------------------------

    elif approved_regulatory:

        status = "completed"

        summary = state.investigation.summary

        claims = state.investigation.claims

        actions = (
            state.investigation.recommended_actions
        )

        evidence = state.evidence

        timeline = state.timeline

        review = state.review

        draft = state.dispute_draft

        missing_facts.extend(
            state.investigation.missing_facts
        )

        limitations.extend(
            state.investigation.limitations
        )

        limitations.append(
            "Regulatory extracts may be incomplete "
            "and must be checked against their "
            "original official sources."
        )

    # ---------------------------------------------
    # 7. Withhold unapproved AI-generated content
    # ---------------------------------------------

    else:

        status = (
            "referred"
            if state.route == "refer"
            else "incomplete"
        )

        if status == "referred":

            summary = (
                "The request could not be handled "
                "within the supported banking "
                "assistance scope."
            )

        else:

            summary = (
                "A fully reviewed banking answer "
                "could not be completed."
            )

        if state.error_message:

            limitations.append(
                state.error_message
            )

        if state.review is not None:

            limitations.append(
                "The response did not satisfy all "
                "final approval requirements."
            )

        if intent != "out_of_domain":

            limitations.append(
                "Contact the financial institution "
                "through its official channels "
                "for further assistance."
            )

    # ---------------------------------------------
    # 8. Construct the validated final report
    # ---------------------------------------------

    report = CaseReport(
        case_id=state.case_id,
        provider=state.provider,
        status=status,
        assistance_mode=assistance_mode,
        general_assistance=general_answer,
        intent=intent,
        summary=summary,
        context=state.context,
        confirmed_facts=state.confirmed_facts,
        urgent_actions=state.urgent_actions,
        claims=claims,
        recommended_actions=actions,
        evidence=evidence,
        timeline=timeline,
        review=review,
        dispute_draft=draft,
        missing_facts=list(dict.fromkeys(
            missing_facts
        )),
        limitations=list(dict.fromkeys(
            limitations
        )),
        usage=state.usage,
        disclaimer=DISCLAIMER,
    )

    # ---------------------------------------------
    # 9. Return the final state
    # ---------------------------------------------

    return {
        "final_report": report,
        "assistance_mode": assistance_mode,
        "general_assistance": general_answer,
        "dispute_draft": draft,
        "status": status,
        "route": "finalize",
        "clarification_questions": [],
        "trace": trace_step(
            state,
            "finalize",
            status,
        ),
    }




# ==================================================
# Conditional routing functions
# ==================================================

def route_validation(
    state: BankingState,
) -> str:

    if state.route == "incomplete":

        return "finalize"

    return "safety_precheck"


def route_safety(
    state: BankingState,
) -> str:

    if (
        state.privacy_checked
        and state.route == "triage"
    ):

        return "triage"

    return "finalize"


def route_triage(
    state: BankingState,
) -> str:

    if state.route in {
        "assist",
        "investigate",
    }:

        return "investigator"

    if state.route == "clarify":

        return "clarification"

    return "finalize"


def route_investigation(
    state: BankingState,
) -> str:

    if state.route == "review":

        return "reviewer"

    if state.route == "clarify":

        return "clarification"

    return "finalize"


def route_review(
    state: BankingState,
) -> str:

    if state.route == "revise":

        return "revision"

    if state.route == "clarify":

        return "clarification"

    return "finalize"


def route_clarification(
    state: BankingState,
) -> str:

    if state.route == "triage":

        return "triage"

    return "finalize"


def route_revision(
    state: BankingState,
) -> str:

    if state.route in {
        "assist",
        "investigate",
    }:

        return "investigator"

    return "finalize"


# ==================================================
# Construct and compile the LangGraph workflow
# ==================================================

def build_graph(
    checkpointer=None,
):
    """Compile a stateful multi-agent graph."""

    builder = StateGraph(BankingState)

    # Register all actual graph nodes.

    builder.add_node(
        "validate_case",
        validate_case_node,
    )

    builder.add_node(
        "safety_precheck",
        safety_precheck_node,
    )

    builder.add_node(
        "triage",
        triage_node,
    )

    builder.add_node(
        "investigator",
        investigator_node,
    )

    builder.add_node(
        "reviewer",
        reviewer_node,
    )

    builder.add_node(
        "clarification",
        clarification_node,
    )

    builder.add_node(
        "revision",
        revision_node,
    )

    builder.add_node(
        "finalize",
        finalize_node,
    )

    # Entry point.

    builder.add_edge(
        START,
        "validate_case",
    )

    # Actual conditional graph edges.

    builder.add_conditional_edges(
        "validate_case",
        route_validation,
        {
            "safety_precheck": "safety_precheck",
            "finalize": "finalize",
        },
    )

    builder.add_conditional_edges(
        "safety_precheck",
        route_safety,
        {
            "triage": "triage",
            "finalize": "finalize",
        },
    )

    builder.add_conditional_edges(
        "triage",
        route_triage,
        {
            "investigator": "investigator",
            "clarification": "clarification",
            "finalize": "finalize",
        },
    )

    builder.add_conditional_edges(
        "investigator",
        route_investigation,
        {
            "reviewer": "reviewer",
            "clarification": "clarification",
            "finalize": "finalize",
        },
    )

    builder.add_conditional_edges(
        "reviewer",
        route_review,
        {
            "revision": "revision",
            "clarification": "clarification",
            "finalize": "finalize",
        },
    )

    builder.add_conditional_edges(
        "clarification",
        route_clarification,
        {
            "triage": "triage",
            "finalize": "finalize",
        },
    )

    builder.add_conditional_edges(
        "revision",
        route_revision,
        {
            "investigator": "investigator",
            "finalize": "finalize",
        },
    )

    builder.add_edge(
        "finalize",
        END,
    )

    if checkpointer is None:

        checkpointer = MemorySaver()

    return builder.compile(
        checkpointer=checkpointer
    )


# ==================================================
# Public application entry point
# ==================================================

def start_case(
    graph,
    case_input: CaseInput,
    provider=DEFAULT_PROVIDER,
    *,
    conversation_history: list[ConversationTurn] | None = None,
):
    """Screen input before it enters the checkpoint."""

    case_input = CaseInput.model_validate(
        case_input.model_dump()
    )

    screened = screen_text(
        case_input.description
    )

    if screened.blocked:

        raise ValueError(
            "Remove sensitive or unsafe information "
            "before starting the case."
        )

    safe_input = CaseInput(
        description=screened.safe_text,
        context=case_input.context,
    )

    state = new_case_state(
        safe_input,
        provider=provider,
    )

    state.conversation_history = validate_conversation_history(
        conversation_history
        if conversation_history is not None
        else []
    )

    config = get_thread_config(state)

    config["recursion_limit"] = 40

    result = graph.invoke(
        dict(state),
        config=config,
    )

    return config, result

def start_followup(
    graph,
    previous_config: dict,
    question: str,
    context: CaseContext | None = None,
):
    """
    Continue a conversation using a new independently
    reviewed case and a fresh checkpoint thread.
    """

    previous = get_case_state(
        graph,
        previous_config,
    )

    report = previous.final_report

    if (
        previous.status != "completed"
        or not previous.privacy_checked
        or not previous.safe_description
        or report is None
        or report.status != "completed"
        or report.case_id != previous.case_id
        or report.review is None
        or report.review.decision != "approve"
    ):

        raise ValueError(
            "Follow-ups require a completed approved response."
        )

    # Only retain approved answer content.
    points = []

    if report.general_assistance is not None:

        points.extend(
            report.general_assistance.recommended_actions
        )

    else:

        points.extend(
            claim.text for claim in report.claims
        )

        points.extend(
            action.text
            for action in report.recommended_actions
        )

    turn = ConversationTurn(
        question=previous.safe_description,
        answer_summary=report.summary,
        reviewed_points=points[:8],
        clarifications=[
            record.model_copy(deep=True)
            for record in previous.clarification_history
        ],
    )

    history = [
        *previous.conversation_history,
        turn,
    ][-MAX_HISTORY_TURNS:]

    # Never automatically inherit transaction facts.
    # The application must explicitly supply confirmed context.
    current_context = (
        context.model_copy(deep=True)
        if context is not None
        else CaseContext()
    )

    case = CaseInput(
        description=question,
        context=current_context,
    )

    return start_case(
        graph,
        case,
        provider=previous.provider,
        conversation_history=history,
    )


# ==================================================
# Public clarification resume function
# ==================================================

def resume_case(
    graph,
    config: dict,
    answer: str,
    context_updates: dict | None = None,
):
    """Resume an existing interrupted case."""

    snapshot = graph.get_state(
        config
    )

    if "clarification" not in snapshot.next:

        raise ValueError(
            "The case is not awaiting clarification."
        )

    state = BankingState.model_validate(
        snapshot.values
    )

    updates = (
        {}
        if context_updates is None
        else context_updates
    )

    # Validate before placing the response
    # in the LangGraph checkpoint.

    safe_answer, validated_context = (
        validate_clarification(
            state,
            answer,
            updates,
        )
    )

    values = validated_context.model_dump(
        mode="json"
    )

    safe_updates = {
        name: values[name]
        for name in updates
    }

    return graph.invoke(
        Command(
            resume={
                "answer": safe_answer,
                "context_updates": safe_updates,
            }
        ),
        config=config,
    )


# ==================================================
# Application state inspection
# ==================================================

def get_case_state(
    graph,
    config: dict,
) -> BankingState:
    """Read the latest checkpointed case state."""

    snapshot = graph.get_state(
        config
    )

    return BankingState.model_validate(
        snapshot.values
    )


def get_pending_questions(
    graph,
    config: dict,
) -> list[str]:
    """Return questions only for an interrupted case."""

    snapshot = graph.get_state(
        config
    )

    if "clarification" not in snapshot.next:

        return []

    state = BankingState.model_validate(
        snapshot.values
    )

    return state.clarification_questions
