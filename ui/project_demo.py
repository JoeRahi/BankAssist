"""BankAssist university project demonstration."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from bankassist.graph import (
    build_graph,
    start_case,
    get_case_state,
)

from bankassist.messages import (
    message_to_record,
    print_messages,
)

from bankassist.usage import summarize_usage

from main import create_demo_case

from ui.workspace import (
    pagehead,
    render_report,
    render_answer_sources,
    render_trace,
    render_usage,
)


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "evaluation"


# ==================================================
# Actual quantitative evaluation
# ==================================================

def render_evaluation():

    st.subheader("BANKING77 intent evaluation")

    metrics_path = (
        RESULTS_DIR / "intent_metrics.json"
    )

    if not metrics_path.exists():

        st.info(
            "Run evaluation/evaluate_intents.py "
            "to generate the benchmark results."
        )

        return

    try:

        data = json.loads(
            metrics_path.read_text(
                encoding="utf-8"
            )
        )

        dataset = data["dataset"]
        metrics = data["metrics"]

        best = max(
            metrics.values(),
            key=lambda item: item["accuracy"],
        )

        a, b, c, d = st.columns(4)

        a.metric(
            "Test questions",
            f"{dataset['evaluated_test_rows']:,}",
        )

        b.metric(
            "Intent categories",
            dataset["number_of_categories"],
        )

        c.metric(
            "Best accuracy",
            f"{best['accuracy']:.2%}",
        )

        d.metric(
            "Retrieval hit@5",
            f"{data['retrieval_hit_at_5']:.2%}",
        )

        st.caption(
            f"Training records: "
            f"{dataset['train_rows']:,} · "
            f"Excluded overlapping test records: "
            f"{dataset['excluded_train_test_overlap']}"
        )

        names = {
            "tfidf_top1": "TF-IDF",
            "semantic_top1": "Semantic Top 1",
            "semantic_knn5": "Semantic 5-NN",
        }

        rows = []

        for key, values in metrics.items():

            rows.append({
                "Method": names.get(key, key),
                "Accuracy": values["accuracy"] * 100,
                "Precision": values["macro_precision"] * 100,
                "Recall": values["macro_recall"] * 100,
                "F1": values["macro_f1"] * 100,
            })

        frame = pd.DataFrame(rows)

        st.subheader("Classification performance")

        st.bar_chart(
            frame.set_index("Method")[
                ["Accuracy", "F1"]
            ],
        )

        st.dataframe(
            frame.round(2),
            hide_index=True,
            width="stretch",
        )

        st.caption(
            "All performance values in the table "
            "are percentages."
        )

        st.subheader("Computational performance")

        a, b, c = st.columns(3)

        a.metric(
            "Benchmark runtime",
            f"{data['total_runtime_seconds']:.2f} s",
        )

        b.metric(
            "Embedding dimensions",
            data["embedding_dimension"],
        )

        c.metric(
            "External LLM calls",
            data["external_llm_api_requests"],
        )

        st.info(
            "These results measure offline intent "
            "classification and semantic retrieval, "
            "not end-to-end LLM accuracy."
        )

        with st.expander(
            "Dataset integrity and methodology"
        ):

            st.json(dataset)

            st.write(
                "Embedding model: "
                + data["embedding_model"]
            )

            for limitation in data["limitations"]:

                st.text("• " + limitation)

        st.download_button(
            "Download benchmark metrics",
            metrics_path.read_bytes(),
            file_name="intent_metrics.json",
            mime="application/json",
        )

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ):

        st.error(
            "The saved evaluation results "
            "could not be loaded."
        )


# ==================================================
# Live technical demonstration
# ==================================================

def render_live_demo():

    case = create_demo_case()

    st.subheader("Duplicate debit card payment")

    st.caption(
        "Fictional demonstration — "
        "not a real customer record."
    )

    st.write(case.description)

    a, b, c = st.columns(3)

    a.metric("Jurisdiction", "United States")

    b.metric(
        "Amount",
        f"{case.context.amount} "
        f"{case.context.currency}",
    )

    c.metric("Account use", "Personal")

    st.caption(
        "Provider: Google Gemini. Running the "
        "demonstration sends fictional case information "
        "to the configured external AI provider."
    )

    if st.button(
        "Run demonstration",
        type="primary",
        width="stretch",
        key="project_demo_run",
    ):

        # Independent graph: does not replace
        # the ordinary banking conversation.

        st.session_state.pop(
            "project_demo_config", None
        )

        st.session_state.pop(
            "project_demo_graph", None
        )

        try:

            with st.spinner(
                "Executing the multi-agent workflow..."
            ):

                graph = build_graph()

                config, _ = start_case(
                    graph,
                    case,
                    provider="gemini",
                )

                state = get_case_state(
                    graph,
                    config,
                )

                # Print real LangChain messages
                # to the terminal for inspection.

                print_messages(state.messages)

            st.session_state.project_demo_graph = graph

            st.session_state.project_demo_config = config

        except Exception:

            st.error(
                "Demonstration failed. Check the "
                "provider and local configuration."
            )

            return

    config = st.session_state.get(
        "project_demo_config"
    )

    if config is None:
        return

    graph = st.session_state.project_demo_graph

    state = get_case_state(
        graph,
        config,
    )

    report = state.final_report

    usage = summarize_usage(state.usage)

    st.divider()

    st.subheader("Actual execution results")

    a, b, c, d = st.columns(4)

    a.metric("Status", state.status.capitalize())

    b.metric(
        "Evidence passages",
        len(report.evidence) if report else 0,
    )

    c.metric(
        "API attempts",
        usage["attempts"],
    )

    d.metric(
        "Reported tokens",
        f"{usage['known_total_tokens']:,}",
    )

    st.caption(
        f"Case ID: {state.case_id} · "
        f"API latency: "
        f"{usage['api_latency_seconds']:.2f} s"
    )

    if state.error_message:

        st.error(state.error_message)

    result_tab, execution_tab, messages_tab, state_tab = (
        st.tabs([
            "Banking report",
            "Execution & tools",
            "Messages & SOM",
            "State & checkpoints",
        ])
    )

    # ----------------------------------------------
    # Approved report and actual sources
    # ----------------------------------------------

    with result_tab:

        render_report(state)

        render_answer_sources(state)

    # ----------------------------------------------
    # Graph trace and actual tool calls
    # ----------------------------------------------

    with execution_tab:

        st.subheader("LangGraph execution")

        render_trace(state)

        st.divider()

        st.subheader("Actual API usage")

        render_usage(state.usage)

    # ----------------------------------------------
    # Actual LangChain message inspection
    # ----------------------------------------------

    with messages_tab:

        st.subheader("Message types")

        records = [
            message_to_record(message)
            for message in state.messages
        ]

        if records:

            counts = pd.Series([
                record["type"]
                for record in records
            ]).value_counts()

            st.dataframe(
                counts.rename("Count")
                .rename_axis("Message type")
                .reset_index(),
                hide_index=True,
                width="stretch",
            )

        for number, record in enumerate(
            records, 1
        ):

            with st.expander(
                f"{number}. {record['type']}"
            ):

                st.json(record)

        st.divider()

        st.subheader(
            "Structured Pydantic outputs"
        )

        for title, value in [
            ("TriageResult", state.triage),
            ("InvestigationResult", state.investigation),
            ("ReviewResult", state.review),
        ]:

            if value is not None:

                with st.expander(title):

                    st.json(
                        value.model_dump(
                            mode="json"
                        )
                    )

    # ----------------------------------------------
    # Real checkpoint history
    # ----------------------------------------------

    with state_tab:

        st.subheader("MemorySaver checkpoints")

        st.code(
            config["configurable"]["thread_id"],
            language="text",
        )

        checkpoints = []

        for snapshot in graph.get_state_history(
            config
        ):

            values = snapshot.values

            checkpoints.append({
                "Step": (
                    snapshot.metadata or {}
                ).get("step"),
                "Status": values.get("status"),
                "Route": values.get("route"),
                "Next nodes": ", ".join(
                    snapshot.next
                ),
                "Messages": len(
                    values.get("messages") or []
                ),
                "Evidence": len(
                    values.get("evidence") or []
                ),
            })

        if checkpoints:

            st.dataframe(
                pd.DataFrame(
                    list(reversed(checkpoints))
                ),
                hide_index=True,
                width="stretch",
            )

        st.caption(
            "These are actual saved checkpoints, "
            "showing partial state changes during execution."
        )

        with st.expander(
            "Inspect final shared BankingState"
        ):

            st.json(
                state.model_dump(mode="json")
            )


# ==================================================
# Main demonstration page
# ==================================================

def render_project_demo():

    pagehead(
        "COE548 Final Project",
        "Project demonstration",
        "Multi-agent execution and measured performance.",
    )

    live, evaluation = st.tabs([
        "Live demonstration",
        "Evaluation results",
    ])

    with live:

        render_live_demo()

    with evaluation:

        render_evaluation()
