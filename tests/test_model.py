"""Live LLM provider integration tests for BankAssist."""

import os
import json

import pytest

from pydantic import BaseModel, Field

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
)

from langchain_core.tools import tool

from bankassist.model import (
    get_model,
    get_tool_model,
    get_structured_model,
)


PROVIDERS = [
    "groq",
    "gemini",
    "openrouter",
]


# Live API tests must be explicitly enabled.
pytestmark = pytest.mark.skipif(
    os.getenv("BANKASSIST_LIVE_TESTS") != "1",
    reason="Live API tests are disabled by default.",
)


# ==================================================
# Temporary diagnostic tool
# ==================================================

@tool
def add_numbers(a: int, b: int) -> int:
    """Add two integers and return their sum."""

    return a + b


# ==================================================
# Pydantic structured output schema
# ==================================================

class DiagnosticResult(BaseModel):
    """Structured response for a provider diagnostic."""

    status: str = Field(
        description="The diagnostic status."
    )

    result: int = Field(
        description="The calculated integer result."
    )

    explanation: str = Field(
        description="A short explanation of the result."
    )


# ==================================================
# Message inspection
# ==================================================

def print_message(message):

    print("\nMessage type:", type(message).__name__)
    print("Content:", message.content)

    if isinstance(message, AIMessage):

        print(
            "Tool calls:",
            json.dumps(
                message.tool_calls,
                indent=2,
                default=str,
            ),
        )

        print(
            "Token usage:",
            message.usage_metadata,
        )

        print(
            "Reported model:",
            message.response_metadata.get(
                "model_name"
            ),
        )

    elif isinstance(message, ToolMessage):

        print("Tool name:", message.name)
        print("Tool call ID:", message.tool_call_id)


# ==================================================
# Test actual tool calling
# ==================================================

@pytest.mark.parametrize("provider", PROVIDERS)
def test_tool_calling(provider):

    print("\n" + "=" * 60)
    print("TOOL CALLING:", provider.upper())
    print("=" * 60)

    model = get_tool_model(
        tools=[add_numbers],
        provider=provider,
    )

    messages = [
        SystemMessage(
            content=(
                "You are a diagnostic assistant. "
                "Use the provided tool when requested. "
                "After receiving the tool result, "
                "reply with the resulting integer only."
            )
        ),
        HumanMessage(
            content=(
                "Use the add_numbers tool to add "
                "17 and 25. You must call the tool."
            )
        ),
    ]

    for message in messages:
        print_message(message)

    # First actual API request.
    response = model.invoke(messages)

    assert isinstance(response, AIMessage)

    print_message(response)

    assert len(response.tool_calls) == 1, (
        "Expected one actual tool call."
    )

    call = response.tool_calls[0]

    assert call["name"] == "add_numbers"
    assert call["args"] == {"a": 17, "b": 25}
    assert call["id"]

    # Execute the actual requested Python function.
    result = add_numbers.invoke(call["args"])

    assert result == 42

    tool_message = ToolMessage(
        content=str(result),
        name=call["name"],
        tool_call_id=call["id"],
    )

    assert tool_message.tool_call_id == call["id"]

    print_message(tool_message)

    messages.append(response)
    messages.append(tool_message)

    # Second actual API request.
    # The tool result is returned to the LLM.
    final_response = model.invoke(messages)

    assert isinstance(final_response, AIMessage)

    print_message(final_response)

    assert not final_response.tool_calls

    assert str(
        final_response.content
    ).strip() == "42"

    print(
        f"\n[PASS] {provider}: "
        "Complete tool-calling cycle"
    )


# ==================================================
# Test Pydantic Structured Output Mode
# ==================================================

@pytest.mark.parametrize("provider", PROVIDERS)
def test_structured_output(provider):

    print("\n" + "=" * 60)
    print("STRUCTURED OUTPUT:", provider.upper())
    print("=" * 60)

    model = get_structured_model(
        schema=DiagnosticResult,
        provider=provider,
    )

    messages = [
        SystemMessage(
            content=(
                "Return a structured diagnostic "
                "response matching the supplied schema."
            )
        ),
        HumanMessage(
            content=(
                "Calculate 17 plus 25. "
                "Set status to OK, result to 42, "
                "and provide a short explanation."
            )
        ),
    ]

    # Actual API request with Pydantic schema.
    response = model.invoke(messages)

    assert isinstance(response, dict)

    raw = response["raw"]
    parsed = response["parsed"]
    parsing_error = response["parsing_error"]

    assert isinstance(raw, AIMessage)

    print_message(raw)

    print(
        "\nParsing error:",
        parsing_error,
    )

    assert parsing_error is None
    assert isinstance(parsed, DiagnosticResult)

    assert parsed.status == "OK"
    assert parsed.result == 42
    assert parsed.explanation.strip()

    print("\nValidated Pydantic response:")

    print(
        parsed.model_dump_json(
            indent=2
        )
    )

    print(
        f"\n[PASS] {provider}: "
        "Pydantic structured output"
    )


def test_gemini_staged_tool_execution():

    model = get_tool_model(
        tools=[add_numbers],
        provider="gemini",
    )

    response = model.invoke([
        HumanMessage(
            content=(
                "Use the add_numbers tool "
                "to add 17 and 25."
            )
        )
    ])

    print_message(response)

    assert len(response.tool_calls) == 1

    call = response.tool_calls[0]

    assert call["name"] == "add_numbers"
    assert call["args"] == {"a": 17, "b": 25}

    result = add_numbers.invoke(call["args"])

    assert result == 42

    tool_message = ToolMessage(
        content=str(result),
        name=call["name"],
        tool_call_id=call["id"],
    )

    print_message(tool_message)

    # Start a fresh structured-output request.
    # Do not replay the unsupported tool history.

    structured = get_structured_model(
        DiagnosticResult,
        provider="gemini",
    )

    response = structured.invoke([
        SystemMessage(
            content=(
                "Summarize the executed diagnostic "
                "tool result using the supplied schema."
            )
        ),
        HumanMessage(
            content=json.dumps({
                "tool": call["name"],
                "arguments": call["args"],
                "actual_result": result,
                "expected_status": "OK",
            })
        ),
    ])

    print_message(response["raw"])

    assert response["parsing_error"] is None

    parsed = response["parsed"]

    assert isinstance(parsed, DiagnosticResult)
    assert parsed.status == "OK"
    assert parsed.result == result
    assert parsed.explanation.strip()

    print(parsed.model_dump_json(indent=2))

    print(
        "[PASS] Gemini staged tool execution "
        "and structured output"
    )