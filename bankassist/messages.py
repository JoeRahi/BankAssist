"""Shared message handling and controlled agent execution."""

import json

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    BaseMessage,
)

from bankassist.config import MAX_TOOL_ROUNDS

from bankassist.state import (
    BankingState,
    ConversationTurn,
    MAX_HISTORY_TURNS,
)

from bankassist.schemas import UsageRecord

from bankassist.privacy import require_safe_text

from bankassist.model import (
    get_tool_model,
    get_structured_model,
)

from bankassist.usage import invoke_with_usage


# ==================================================
# Shared execution result
# ==================================================

@dataclass
class PhaseResult:
    """Actual results produced by one agent phase."""

    value: Any = None

    messages: list[BaseMessage] = field(
        default_factory=list
    )

    tool_results: list[dict] = field(
        default_factory=list
    )

    usage: list[UsageRecord] = field(
        default_factory=list
    )

    error: str | None = None

    @property
    def success(self) -> bool:

        return self.error is None


# ==================================================
# Privacy-checked case information
# ==================================================

def validate_conversation_history(history):
    """Revalidate all retained context before it reaches an LLM."""

    if (
        not isinstance(history, list)
        or len(history) > MAX_HISTORY_TURNS
    ):
        raise ValueError("Invalid conversation history.")

    checked = []

    for item in history:

        turn = ConversationTurn.model_validate(
            item.model_dump()
            if isinstance(item, ConversationTurn)
            else item
        )

        data = turn.model_dump()

        data["question"] = require_safe_text(
            turn.question
        )

        data["answer_summary"] = require_safe_text(
            turn.answer_summary
        )

        data["reviewed_points"] = [
            require_safe_text(point)
            for point in turn.reviewed_points
        ]

        for record in data["clarifications"]:

            record["questions"] = [
                require_safe_text(question)
                for question in record["questions"]
            ]

            record["answer"] = require_safe_text(
                record["answer"]
            )

        checked.append(
            ConversationTurn.model_validate(data)
        )

    return checked



def safe_case_payload(
    state: BankingState,
) -> dict:
    """Select only approved case information for prompts."""

    if not state.privacy_checked:

        raise ValueError(
            "Case privacy screening is required."
        )

    if not state.safe_description:

        raise ValueError(
            "No screened description is available."
        )

    description = require_safe_text(
        state.safe_description
    )

    clarifications = []

    for record in state.clarification_history:

        clarifications.append({
            "questions": [
                require_safe_text(question)
                for question in record.questions
            ],
            "answer": require_safe_text(
                record.answer
            ),
        })

    payload = {
        "description": description,
        "context": state.context.model_dump(
            mode="json"
        ),
        "clarifications": clarifications,
    }

    if state.conversation_history:

        history = validate_conversation_history(
            state.conversation_history
        )

        payload["previous_turns"] = [
            turn.model_dump(mode="json")
            for turn in history
        ]

    return payload



# ==================================================
# JSON serialization
# ==================================================


FOLLOWUP_INSTRUCTIONS = """
CONVERSATION CONTEXT:

- The current case description is the newest user request.
- Previous turns provide background for understanding
  references and related questions.
- Answer the newest request, not an earlier question.
- Previous answers are AI-generated content, not confirmed
  transaction facts or independently verified evidence.
- Only the current structured context establishes confirmed
  transaction details.
- Do not transfer facts from an earlier transaction to a
  different transaction.
- If the user introduces a different transaction, ask for
  clarification when needed rather than assuming details.
- Prior regulatory conclusions are not a substitute for
  retrieving and validating evidence for the current request.
- Continue applying all banking scope, privacy, safety
  and regulatory eligibility requirements.
""".strip()


def add_followup_instructions(state, messages):

    if not state.conversation_history:
        return list(messages)

    if (
        not messages
        or not isinstance(messages[0], SystemMessage)
        or not isinstance(messages[0].content, str)
    ):
        raise ValueError("Invalid follow-up prompt.")

    system_message = SystemMessage(
        content=(
            messages[0].content
            + "\n\n"
            + FOLLOWUP_INSTRUCTIONS
        )
    )

    return [
        system_message,
        *messages[1:],
    ]



def to_json(value) -> str:
    """Serialize structured data for an agent prompt."""

    if isinstance(value, BaseModel):

        value = value.model_dump(
            mode="json"
        )

    return json.dumps(
        value,
        ensure_ascii=False,
        default=str,
    )


# ==================================================
# Actual message inspection
# ==================================================

def message_to_record(
    message: BaseMessage,
) -> dict:
    """Expose actual message information for debugging."""

    record = {
        "type": type(message).__name__,
        "id": message.id,
        "content": message.content,
    }

    if isinstance(message, AIMessage):

        record["tool_calls"] = (
            message.tool_calls
        )

        record["invalid_tool_calls"] = (
            message.invalid_tool_calls
        )

        record["usage"] = (
            message.usage_metadata
        )

        record["reported_model"] = (
            message.response_metadata.get(
                "model_name"
            )
        )

    elif isinstance(message, ToolMessage):

        record["tool_name"] = message.name

        record["tool_call_id"] = (
            message.tool_call_id
        )

    return record


def print_messages(
    messages: list[BaseMessage],
):
    """Print actual messages in a readable format."""

    for message in messages:

        print(
            json.dumps(
                message_to_record(message),
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        )


# ==================================================
# Controlled tool-calling phase
# ==================================================

def run_tool_phase(
    state: BankingState,
    messages: list[BaseMessage],
    tools: list,
    agent: str,
    tool_limits: dict[str, int] | None = None,
    stop_after_tools: bool = False,
) -> PhaseResult:
    """Execute only authorized tools requested by an LLM."""

    try:

        messages = add_followup_instructions(
            state,
            messages,
        )

    except ValueError:

        return PhaseResult(
            error="Unable to prepare follow-up context."
        )

    try:

        messages = add_followup_instructions(
            state,
            messages,
        )

    except ValueError:

        return PhaseResult(
            error="Unable to prepare follow-up context."
        )

    try:

        messages = add_followup_instructions(
            state,
            messages,
        )

    except ValueError:

        return PhaseResult(
            error="Unable to prepare follow-up context."
        )

    try:

        messages = add_followup_instructions(
            state,
            messages,
        )

    except ValueError:

        return PhaseResult(
            error="Unable to prepare follow-up context."
        )

    try:

        messages = add_followup_instructions(
            state,
            messages,
        )

    except ValueError:

        return PhaseResult(
            error="Unable to prepare follow-up context."
        )

    try:

        messages = add_followup_instructions(
            state,
            messages,
        )

    except ValueError:

        return PhaseResult(
            error="Unable to prepare follow-up context."
        )

    try:

        messages = add_followup_instructions(
            state,
            messages,
        )

    except ValueError:

        return PhaseResult(
            error="Unable to prepare follow-up context."
        )

    result = PhaseResult(
        messages=list(messages)
    )

    try:

        safe_case_payload(state)

    except ValueError:

        result.error = (
            "Case failed privacy validation."
        )

        return result

    if not tools:

        result.error = (
            "No tools were supplied."
        )

        return result

    registry = {
        item.name: item
        for item in tools
    }

    if len(registry) != len(tools):

        result.error = (
            "Duplicate tool names are not allowed."
        )

        return result

    limits = {
        name: 1
        for name in registry
    }

    if tool_limits is not None:

        for name, limit in tool_limits.items():

            if (
                name not in registry
                or type(limit) is not int
                or limit < 1
            ):

                result.error = (
                    "Invalid tool limit configuration."
                )

                return result

            limits[name] = limit

    counts = Counter()

    seen_call_ids = set()

    conversation = list(messages)

    try:

        model = get_tool_model(
            tools=tools,
            provider=state.provider,
        )

    except Exception:

        result.error = (
            "Unable to initialize tool-enabled model."
        )

        return result

    tool_schema = [
        {
            "name": item.name,
            "description": item.description,
            "arguments": item.args,
        }
        for item in tools
    ]

    # MAX_TOOL_ROUNDS limits execution batches.
    # One extra request may complete the conversation.

    for round_index in range(
        MAX_TOOL_ROUNDS + 1
    ):

        invocation = invoke_with_usage(
            model,
            conversation,
            case_id=state.case_id,
            provider=state.provider,
            agent=agent,
            operation="tool_calling",
            request_schema=tool_schema,
        )

        result.usage.extend(
            invocation.records
        )

        if not invocation.success:

            result.error = invocation.error

            return result

        response = invocation.value

        if not isinstance(response, AIMessage):

            result.error = (
                "Expected an AIMessage response."
            )

            return result

        result.messages.append(response)

        if response.invalid_tool_calls:

            result.error = (
                "The model returned invalid tool calls."
            )

            return result

        calls = response.tool_calls

        # No further tools requested.

        if not calls:

            if not result.tool_results:

                result.error = (
                    "The agent did not request "
                    "a required tool."
                )

            else:

                result.value = response.content

            return result

        if round_index >= MAX_TOOL_ROUNDS:

            result.error = (
                "Maximum tool execution rounds reached."
            )

            return result

        # Validate the complete batch before execution.

        batch_counts = Counter()

        batch_ids = set()

        for call in calls:

            name = call.get("name")

            call_id = call.get("id")

            arguments = call.get("args")

            if name not in registry:

                result.error = (
                    "Unauthorized tool requested."
                )

                return result

            if (
                not call_id
                or call_id in seen_call_ids
                or call_id in batch_ids
                or not isinstance(arguments, dict)
            ):

                result.error = (
                    "Invalid or duplicate tool call."
                )

                return result

            batch_ids.add(call_id)

            batch_counts[name] += 1

            if (
                counts[name] + batch_counts[name]
                > limits[name]
            ):

                result.error = (
                    f"Tool limit reached: {name}"
                )

                return result

        conversation.append(response)

        # Execute only the approved tool calls.

        for call in calls:

            name = call["name"]

            arguments = call["args"]

            call_id = call["id"]

            counts[name] += 1

            seen_call_ids.add(call_id)

            try:

                output = registry[name].invoke(
                    arguments
                )

                serialized = to_json(output)

                normalized_output = json.loads(
                    serialized
                )

            except Exception:

                error_message = ToolMessage(
                    content="Tool execution failed.",
                    name=name,
                    tool_call_id=call_id,
                )

                result.messages.append(
                    error_message
                )

                result.error = (
                    f"Tool execution failed: {name}"
                )

                return result

            # Preserve the genuine execution result.

            tool_message = ToolMessage(
                content=serialized,
                name=name,
                tool_call_id=call_id,
            )

            result.messages.append(
                tool_message
            )

            result.tool_results.append({
                "name": name,
                "call_id": call_id,
                "arguments": arguments,
                "result": normalized_output,
            })

            conversation.append(
                tool_message
            )

        # Gemini's installed adapter cannot replay
        # the required thought signatures.
        #
        # Preserve actual messages in the trace,
        # then let the agent make a fresh request
        # using the genuine tool results.

        if state.provider == "gemini" or stop_after_tools:

            result.value = result.tool_results

            return result

    result.error = (
        "Tool execution phase did not complete."
    )

    return result


# ==================================================
# Structured-output phase
# ==================================================

def run_structured_phase(
    state: BankingState,
    messages: list[BaseMessage],
    schema: type[BaseModel],
    agent: str,
) -> PhaseResult:
    """Return validated Pydantic output and actual messages."""

    try:

        messages = add_followup_instructions(
            state,
            messages,
        )

    except ValueError:

        return PhaseResult(
            error="Unable to prepare follow-up context."
        )

    result = PhaseResult(
        messages=list(messages)
    )

    try:

        safe_case_payload(state)

        model = get_structured_model(
            schema=schema,
            provider=state.provider,
        )

    except Exception:

        result.error = (
            "Unable to initialize structured-output phase."
        )

        return result

    conversation = list(messages)

    # One schema correction is permitted.

    for correction in range(2):

        invocation = invoke_with_usage(
            model,
            conversation,
            case_id=state.case_id,
            provider=state.provider,
            agent=agent,
            operation="structured_output",
            request_schema=schema.model_json_schema(),
        )

        result.usage.extend(
            invocation.records
        )

        if not invocation.success:

            result.error = invocation.error

            return result

        response = invocation.value

        if not isinstance(response, dict):

            result.error = (
                "Invalid structured response format."
            )

            return result

        raw = response.get("raw")

        parsed = response.get("parsed")

        parsing_error = response.get(
            "parsing_error"
        )

        if isinstance(raw, AIMessage):

            result.messages.append(raw)

        if (
            isinstance(raw, AIMessage)
            and parsing_error is None
            and isinstance(parsed, schema)
        ):

            result.value = parsed

            return result

        if correction == 0:

            correction_message = HumanMessage(
                content=(
                    "The previous response failed schema "
                    "validation. Produce a corrected "
                    "response matching every required "
                    "field and validation constraint. "
                    "Do not invent missing facts."
                )
            )

            result.messages.append(
                correction_message
            )

            # Start from the original prompt.
            # Do not replay invalid function-call history.

            conversation = [
                *messages,
                correction_message,
            ]

    result.error = (
        "Structured output failed validation "
        "after one correction."
    )

    return result
