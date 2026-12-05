"""Local semantic search and authentic knowledge-base exploration."""
import pandas as pd
import streamlit as st

from bankassist.config import (
    TRAIN_FILE, TEST_FILE, SOURCES_FILE, INTENT_COLLECTION,
    REGULATION_COLLECTION, EMBEDDING_MODEL, SUPPORTED_INTENTS,
)
from bankassist.retrieval import get_collection, validate_index
from bankassist.privacy import screen_text
from tools.intent_search import get_intent_categories, search_banking_intents
from tools.regulation_search import search_regulations, validate_evidence
from ui.workspace import pagehead, band, render_evidence


@st.cache_data(show_spinner=False)
def read_csv(path, modified_ns):
    return pd.read_csv(path)


def load_table(path):
    return read_csv(str(path), path.stat().st_mtime_ns)


def render_intent_search():
    band("Semantic search over the official BANKING77 training split. No test records are indexed.", "gray")
    with st.form("knowledge_intents"):
        query = st.text_input("Banking question", "I was charged twice for the same purchase.", max_chars=4000)
        k = st.slider("Number of matches", 1, 10, 5)
        submitted = st.form_submit_button("Search training examples", type="primary")
    if submitted:
        screened = screen_text(query)
        st.session_state.pop("knowledge_intent_results", None)
        if screened.blocked:
            st.warning("Enter a non-sensitive banking question.")
        else:
            try:
                with st.spinner("Searching local vectors..."):
                    st.session_state.knowledge_intent_results = search_banking_intents.invoke({"query": screened.safe_text, "k": k})
            except Exception:
                st.error("Intent search failed. Check the local embedding model and index.")
    result = st.session_state.get("knowledge_intent_results")
    if result:
        rows = [{"Training example": e["text"], "Intent": e["category"],
                 "Cosine distance": e["distance"], "Training row": e["row_number"],
                 "Investigation supported": e["category"] in SUPPORTED_INTENTS}
                for e in result["examples"]]
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(
    "Training examples are authentic dataset records, "
    "not facts about your personal transaction. "
    "Smaller cosine distance indicates a closer semantic match. "
    "It is not an AI confidence percentage."
)
        st.link_button("Official BANKING77 dataset", "https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data")
    with st.expander("Browse the 77 categories"):
        labels = get_intent_categories()
        st.dataframe([{"Intent": label, "Detailed investigation": label in SUPPORTED_INTENTS} for label in labels], hide_index=True, width="stretch")


def render_regulatory_search():
    band("Search official CFPB extracts locally. Regulatory applicability and source headings require independent verification.", "indigo")
    with st.form("knowledge_regulations"):
        query = st.text_input("Regulatory question", "Incorrect electronic fund transfer error resolution", max_chars=4000)
        family = st.selectbox("Source family", [None, "reg_e", "reg_z", "remittance", "general"],
                              format_func=lambda x: {None: "All families", "reg_e": "Regulation E", "reg_z": "Regulation Z", "remittance": "Remittance transfers", "general": "General guidance"}[x])
        k = st.slider("Number of passages", 1, 8, 5)
        submitted = st.form_submit_button("Search regulatory passages", type="primary")
    if submitted:
        screened = screen_text(query)
        st.session_state.pop("knowledge_reg_results", None)
        if screened.blocked:
            st.warning("Enter a non-sensitive regulatory question.")
        else:
            try:
                with st.spinner("Retrieving and verifying local passages..."):
                    result = search_regulations.invoke({"query": screened.safe_text, "family": family, "k": k})
                    st.session_state.knowledge_reg_results = [validate_evidence(e).model_dump(mode="json") for e in result["evidence"]]
            except Exception:
                st.error("Regulatory search failed. Check the local index and source inventory.")
    if "knowledge_reg_results" in st.session_state:
        evidence = [validate_evidence(e) for e in st.session_state.knowledge_reg_results]
        if evidence:
            render_evidence(evidence)
        else:
            st.info("No passages were returned.")
    with st.expander("Official source inventory"):
        st.dataframe(load_table(SOURCES_FILE), hide_index=True, width="stretch")


def render_knowledge():

    pagehead(
        "Explore our sources",
        "Banking Library",
        "Understand the real information behind BankAssist.",
    )

    st.markdown(
        """
        <div class="bank-overview">
            <strong>What is the Banking Library?</strong>
            <p>
                Explore the datasets and official references
                used by BankAssist. This page searches existing
                information instead of generating a personalized
                banking answer.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "Searches run locally without sending a request "
        "to an external LLM provider."
    )

    try:

        validate_index()

        train = get_collection(INTENT_COLLECTION).count()
        regs = get_collection(REGULATION_COLLECTION).count()
        test = len(load_table(TEST_FILE))

        a, b, c = st.columns(3)

        with a, st.container(border=True):

            st.metric("Banking question examples", f"{train:,}")

            st.caption(
                "Training examples used to identify "
                "banking questions and transaction problems."
            )

        with b, st.container(border=True):

            st.metric("Official reference passages", f"{regs:,}")

            st.caption(
                "Extracts from official US consumer "
                "banking regulatory and guidance sources."
            )

        with c, st.container(border=True):

            st.metric("Original evaluation examples", f"{test:,}")

            st.caption(
                "Original BANKING77 test records. "
                "These are not included in the search index."
            )

    except Exception:

        st.error(
            "The local knowledge base is unavailable. "
            "Complete the data preparation and index build "
            "steps before searching."
        )

        return

    with st.expander("How does BankAssist use this information?"):

        st.markdown(
            "**BANKING77 — understanding your request**"
        )

        st.write(
            "The Triage Agent retrieves examples of similar "
            "banking questions to help classify the user's issue."
        )

        st.markdown(
            "**CFPB references — investigating supported disputes**"
        )

        st.write(
            "The Investigator Agent retrieves relevant official "
            "US regulatory passages when a case qualifies "
            "for regulatory investigation."
        )

        st.markdown("**Semantic search**")

        st.write(
            "Text is represented as numerical embeddings "
            "and searched using a local vector database. "
            "Similar meanings can be retrieved even when "
            "the exact words are different."
        )

        st.caption(f"Embedding model: {EMBEDDING_MODEL}")

        st.caption(
            "Vector database: ChromaDB. "
            "Similarity does not establish factual correctness "
            "or regulatory applicability."
        )

    intents, regulations, inventory = st.tabs([
        "Search banking examples",
        "Search official US references",
        "Dataset information",
    ])

    with intents:

        st.subheader("Find similar banking questions")

        st.write(
            "Enter a banking question to see authentic "
            "training examples with related meanings."
        )

        render_intent_search()

    with regulations:

        st.subheader("Explore official regulatory references")

        st.write(
            "Search passages from the Consumer Financial "
            "Protection Bureau (CFPB). These sources concern "
            "US consumer banking, not worldwide regulations."
        )

        render_regulatory_search()

    with inventory:

        st.subheader("BANKING77 dataset")

        st.write(
            "A public research dataset containing banking "
            "customer-service questions and intent labels."
        )

        for label, path in [
            ("Training", TRAIN_FILE),
            ("Test", TEST_FILE),
        ]:

            frame = load_table(path)

            st.write(f"{label}: {len(frame):,} rows")

            with st.expander(f"Preview {label.lower()} data"):

                st.dataframe(
                    frame.head(25),
                    width="stretch",
                    hide_index=True,
                )

        st.caption(
            "The original test split contains some overlap "
            "with training. Evaluation must exclude that "
            "overlap to reduce data leakage."
        )

        st.link_button(
            "Read the BANKING77 research paper",
            "https://arxiv.org/abs/2003.04807",
        )

        st.divider()

        st.subheader("Official regulatory sources")

        st.dataframe(
            load_table(SOURCES_FILE),
            hide_index=True,
            width="stretch",
        )

        st.link_button(
            "Explore official CFPB regulations",
            "https://www.consumerfinance.gov/rules-policy/regulations/",
        )

    st.caption(
        "For a personalized answer, use Ask BankAssist "
        "from the navigation menu."
    )
