"""BankAssist command-line application."""

import argparse
import json

from datetime import date
from pathlib import Path

from langchain_core.messages import (
    AIMessage,
    ToolMessage,
)

from bankassist.config import (
    APP_NAME,
    APP_VERSION,
    AVAILABLE_PROVIDERS,
    DEFAULT_PROVIDER,
    RESULTS_DIR,
)

from bankassist.schemas import (
    CaseInput,
    CaseContext,
)

from bankassist.graph import (
    build_graph,
    start_case,
    resume_case,
    get_case_state,
    get_pending_questions,
)

from bankassist.privacy import (
    PRIVACY_NOTICE,
    screen_text,
    get_urgent_actions,
)

from bankassist.messages import print_messages

from bankassist.usage import summarize_usage


# ==================================================
# Command-line arguments
# ==================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "BankAssist: multi-agent international banking "
            "assistance and specialized US regulatory investigations."
        )
    )

    parser.add_argument(
        "--provider",
        choices=AVAILABLE_PROVIDERS,
        default=DEFAULT_PROVIDER,
        help="Select the LLM provider.",
    )

    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a controlled demonstration case.",
    )

    parser.add_argument(
        "--trace",
        action="store_true",
        help="Display graph execution and tool calls.",
    )

    parser.add_argument(
        "--messages",
        action="store_true",
        help=(
            "Display full diagnostic message history. "
            "Use only with non-sensitive test cases."
        ),
    )

    parser.add_argument(
        "--save-demo",
        action="store_true",
        help="Save the demonstration report as JSON.",
    )

    args = parser.parse_args()

    if args.save_demo and not args.demo:

        parser.error(
            "--save-demo requires --demo."
        )

    return args


# ==================================================
# Application heading
# ==================================================

def print_header(provider):

    print("\n" + "=" * 65)

    print(f"{APP_NAME} v{APP_VERSION}")

    print(
        "Multi-Agent Consumer Banking Assistance"
    )

    print("=" * 65)

    print(f"Selected provider: {provider}")

    print(
        "Scope: International general and practical banking assistance"
    )

    print(
        "Regulatory coverage: Supported US consumer banking cases"
    )

    print(
        "Mode: Educational assistance"
    )

    print("\nPRIVACY NOTICE")

    print(PRIVACY_NOTICE)

    print(
        "\nCase information is sent to the selected "
        "external LLM provider."
    )

    print(
        "Only use non-sensitive information."
    )


# ==================================================
# Controlled demonstration case
# ==================================================

def create_demo_case() -> CaseInput:
    """Functional demonstration, not a real customer record."""

    return CaseInput(
        description=(
            "I was charged twice for the same "
            "debit card purchase. Both charges "
            "are posted. Please help me request "
            "an investigation."
        ),
        context=CaseContext(
            jurisdiction="US",
            account_purpose="consumer",
            payment_method="debit_card",
            transaction_status="posted",
            amount="25.50",
            currency="USD",
            transaction_on=date(2025, 1, 1),
            card_lost_or_stolen=False,
            card_still_in_possession=True,
        ),
    )


# ==================================================
# Interactive field selection
# ==================================================

def choose_value(
    label,
    choices,
    default,
):

    print(f"\n{label}")

    for number, value in enumerate(
        choices,
        start=1,
    ):

        print(f"  {number}. {value}")

    while True:

        answer = input(
            f"Selection [default: {default}]: "
        ).strip()

        if not answer:

            return default

        if answer in choices:

            return answer

        if answer.isdigit():

            index = int(answer) - 1

            if 0 <= index < len(choices):

                return choices[index]

        print("Invalid selection.")


# ==================================================
# Interactive banking case
# ==================================================

def create_interactive_case() -> CaseInput:

    while True:

        description = input(
            "\nAsk a banking question or describe a problem:\n> "
        ).strip()

        screened = screen_text(
            description
        )

        if screened.blocked:

            print(
                "Please remove sensitive or unsafe "
                "information and try again."
            )

            continue

        break


    print(
        "\nGeneral banking questions do not require "
        "transaction or account information."
    )

    add_context = input(
        "Would you like to provide additional banking "
        "details? [y/N]: "
    ).strip().lower()

    if add_context not in {"y", "yes"}:

        return CaseInput(
            description=screened.safe_text,
            context=CaseContext(),
        )


    jurisdiction = choose_value(
        "Jurisdiction",
        ["US", "OTHER", "UNKNOWN"],
        "UNKNOWN",
    )

    account_purpose = choose_value(
        "Account purpose",
        [
            "consumer",
            "business",
            "unknown",
        ],
        "unknown",
    )

    payment_method = choose_value(
        "Payment method",
        [
            "debit_card",
            "credit_card",
            "atm",
            "direct_debit",
            "domestic_transfer",
            "international_transfer",
            "other",
            "unknown",
        ],
        "unknown",
    )

    transaction_status = choose_value(
        "Transaction status",
        [
            "pending",
            "posted",
            "failed",
            "declined",
            "not_applicable",
            "unknown",
        ],
        "unknown",
    )

    context = CaseContext(
        jurisdiction=jurisdiction,
        account_purpose=account_purpose,
        payment_method=payment_method,
        transaction_status=transaction_status,
    )

    print(
        "\nOptional additional context may be "
        "provided as a JSON object."
    )

    print(
        'Example: {"country_code":"LB",'
        '"amount":"25.50","currency":"USD"}'
    )

    print(
        "Press Enter to skip optional fields."
    )

    while True:

        raw = input(
            "Additional context: "
        ).strip()

        if not raw:

            break

        try:

            updates = json.loads(raw)

            if not isinstance(updates, dict):

                raise ValueError(
                    "Expected a JSON object."
                )

            context = CaseContext.model_validate({
                **context.model_dump(),
                **updates,
            })

            break

        except (ValueError, TypeError):

            print(
                "Invalid context. Check field names "
                "and values, then try again."
            )

    return CaseInput(
        description=screened.safe_text,
        context=context,
    )


# ==================================================
# Immediate safety guidance
# ==================================================

def print_urgent_actions(case):

    actions = get_urgent_actions(
        case.description,
        case.context,
    )

    if actions:

        print("\nIMMEDIATE SAFETY GUIDANCE")

        for action in actions:

            print(f"- {action}")


# ==================================================
# Explicit human-in-the-loop clarification
# ==================================================

def handle_clarifications(
    graph,
    config,
):

    while True:

        questions = get_pending_questions(
            graph,
            config,
        )

        if not questions:

            break

        state = get_case_state(
            graph,
            config,
        )

        print("\n" + "=" * 65)

        print(
            "ADDITIONAL INFORMATION REQUIRED"
        )

        print(
            f"Clarification round: "
            f"{state.clarification_count + 1}"
        )

        for number, question in enumerate(
            questions,
            start=1,
        ):

            print(f"{number}. {question}")

        print(
            "\nDo not provide sensitive identifiers."
        )

        print(
            "Type /quit to stop the case."
        )

        answer = input(
            "\nYour response:\n> "
        ).strip()

        if answer.lower() == "/quit":

            return False

        print(
            "\nTo confirm structured facts, "
            "provide explicit JSON context updates."
        )

        print(
            'Example: {"jurisdiction":"US",'
            '"account_purpose":"consumer"}'
        )

        print(
            "Press Enter if no structured "
            "fields need updating."
        )

        raw_updates = input(
            "Context updates: "
        ).strip()

        try:

            updates = (
                json.loads(raw_updates)
                if raw_updates
                else {}
            )

            if not isinstance(updates, dict):

                raise ValueError(
                    "Expected a JSON object."
                )

            resume_case(
                graph,
                config,
                answer=answer,
                context_updates=updates,
            )

        except (ValueError, TypeError):

            print(
                "The clarification or context updates "
                "were invalid or unsafe. Try again."
            )

    return True


# ==================================================
# Graph trace and actual tool execution
# ==================================================

def display_trace(state):

    print("\nGRAPH EXECUTION TRACE")

    for step in state.trace:

        print(
            f"{step.node:20} "
            f"-> {step.decision}"
        )

    print("\nACTUAL MODEL TOOL CALLS")

    for message in state.messages:

        if isinstance(message, AIMessage):

            for call in message.tool_calls:

                print(
                    f"Requested: {call['name']}"
                )

                print(
                    f"Call ID: {call['id']}"
                )

        elif isinstance(message, ToolMessage):

            print(
                f"Executed: {message.name}"
            )

            print(
                f"Matching ID: "
                f"{message.tool_call_id}"
            )


# ==================================================
# Human-readable case report
# ==================================================

def display_report(report):

    print("\n" + "=" * 65)

    print("BANKASSIST CASE REPORT")

    print("=" * 65)

    print(f"Case ID: {report.case_id}")
    print(f"Provider: {report.provider}")
    print(f"Status: {report.status}")
    print(f"Intent: {report.intent}")

    mode_labels = {
        "general": "General banking assistance",
        "practical": "Practical banking assistance",
        "regulatory": "Regulatory investigation",
    }

    print(
        "Assistance mode: "
        + mode_labels.get(
            report.assistance_mode,
            report.assistance_mode,
        )
    )


    print("\nSUMMARY")

    print(report.summary)

    if report.urgent_actions:

        print("\nURGENT ACTIONS")

        for action in report.urgent_actions:

            print(f"- {action}")


    if (
        report.assistance_mode in {"general", "practical"}
        and report.status == "completed"
        and report.review is not None
        and report.review.decision == "approve"
        and report.general_assistance is not None
    ):

        print(
            "\nAutomated review approved this answer. "
            "It is not independently verified regulatory advice."
        )

        assistance = report.general_assistance

        if assistance.recommended_actions:

            print("\nRECOMMENDED NEXT STEPS")

            for number, action in enumerate(
                assistance.recommended_actions,
                start=1,
            ):

                print(f"{number}. {action}")

    elif report.status != "completed":

        print(
            "\nNo completed, approved banking answer "
            "is available."
        )


    if report.claims:

        print("\nEVIDENCE-BASED FINDINGS")

        for number, claim in enumerate(
            report.claims,
            start=1,
        ):

            print(f"\n{number}. {claim.text}")

            print(
                "Evidence: "
                + ", ".join(
                    claim.evidence_ids
                )
            )

    if report.recommended_actions:

        print("\nRECOMMENDED NEXT STEPS")

        for number, action in enumerate(
            report.recommended_actions,
            start=1,
        ):

            print(f"\n{number}. {action.text}")

            print(
                "Evidence: "
                + ", ".join(
                    action.evidence_ids
                )
            )

    if report.timeline:

        print("\nCONDITIONAL TIMELINE")

        print(
            f"Status: {report.timeline.status}"
        )

        print(
            report.timeline.explanation
        )

        if report.timeline.conditional_deadline:

            print(
                "Conditional date: "
                + report.timeline
                .conditional_deadline.isoformat()
            )

        for limitation in (
            report.timeline.limitations
        ):

            print(f"- {limitation}")

    if report.missing_facts:

        print("\nMISSING INFORMATION")

        for fact in report.missing_facts:

            print(f"- {fact}")

    if report.evidence:

        print("\nOFFICIAL EVIDENCE SOURCES")

        for item in report.evidence:

            print(f"\nID: {item.id}")

            print(f"Title: {item.title}")

            print(f"Section: {item.section}")

            print(f"Source: {item.url}")

            print(
                f"Review status: "
                f"{item.review_status}"
            )

    if report.dispute_draft:

        draft = report.dispute_draft

        print("\nDISPUTE DRAFT — NOT SUBMITTED")

        print(f"\nSubject: {draft.subject}\n")

        print(draft.body)

        print("\nBefore sending:")

        for item in draft.required_information:

            print(f"- {item}")

    print("\nLIMITATIONS")

    for item in report.limitations:

        print(f"- {item}")

    print("\nDISCLAIMER")

    print(report.disclaimer)

    print("\nACTUAL API USAGE")

    print(
        json.dumps(
            summarize_usage(report.usage),
            indent=2,
            default=str,
        )
    )


# ==================================================
# Save demonstration report
# ==================================================

def save_demo_report(report):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = RESULTS_DIR / (
        f"live_graph_{report.provider}_"
        f"{report.case_id}.json"
    )

    destination.write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )

    print(
        f"\nDemonstration report saved: "
        f"{destination}"
    )


# ==================================================
# Application entry point
# ==================================================

def main():

    args = parse_arguments()

    print_header(
        args.provider
    )

    if args.demo:

        print(
            "\nRunning a controlled "
            "demonstration case."
        )

        case = create_demo_case()

    else:

        case = create_interactive_case()

    print_urgent_actions(case)

    consent = input(
        "\nContinue using the selected external "
        "LLM provider? [y/N]: "
    ).strip().lower()

    if consent not in {"y", "yes"}:

        print("Case not started.")

        return 0

    graph = build_graph()

    config, result = start_case(
        graph,
        case,
        provider=args.provider,
    )

    completed_interaction = (
        handle_clarifications(
            graph,
            config,
        )
    )

    state = get_case_state(
        graph,
        config,
    )

    if args.trace:

        display_trace(state)

    if args.messages:

        print("\nFULL DIAGNOSTIC MESSAGE HISTORY")

        print_messages(
            state.messages
        )

    if not completed_interaction:

        print(
            "\nCase stopped during clarification."
        )

        return 2

    if state.final_report is None:

        print(
            "\nNo final report was produced."
        )

        return 2

    display_report(
        state.final_report
    )

    if args.save_demo:

        save_demo_report(
            state.final_report
        )

    return (
        2
        if state.status == "incomplete"
        else 0
    )


if __name__ == "__main__":

    try:

        raise SystemExit(main())

    except (KeyboardInterrupt, EOFError):

        print("\nApplication stopped.")

        raise SystemExit(130)

    except (ValueError, TypeError):

        print(
            "\nThe application could not process "
            "the supplied case information."
        )

        raise SystemExit(2)
