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
        st.caption("Smaller cosine distance means closer embedding similarity, not a probability or verified classification.")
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
    pagehead("Knowledge center", "Banking knowledge", "Explore authentic datasets and official regulatory evidence.")
    st.caption("Local embeddings and ChromaDB · No external LLM requests")
    try:
        validate_index()
        train = get_collection(INTENT_COLLECTION).count()
        regs = get_collection(REGULATION_COLLECTION).count()
        test = len(load_table(TEST_FILE))
        for col, label, value in zip(st.columns(3), ["Indexed training examples", "Indexed regulatory passages", "Original test examples"], [train, regs, test]):
            col.metric(label, f"{value:,}")
        st.caption(f"Embedding model: {EMBEDDING_MODEL}. Test examples are reserved for evaluation, not retrieval.")
    except Exception:
        st.error("Knowledge base is unavailable or failed index validation. Run the data preparation and index build steps before searching.")
        return
    intents, regulations, inventory = st.tabs(["Banking intent search", "Regulatory search", "Data inventory"])
    with intents:
        render_intent_search()
    with regulations:
        render_regulatory_search()
    with inventory:
        st.subheader("Original BANKING77 splits")
        for label, path in [("Training", TRAIN_FILE), ("Test", TEST_FILE)]:
            frame = load_table(path)
            st.write(f"{label}: {len(frame):,} rows")
            with st.expander(f"Preview {label.lower()} data"):
                st.dataframe(frame.head(25), width="stretch", hide_index=True)
        st.caption("Original test counts include records overlapping training; evaluation must exclude leakage. Preview rows are not scored here.")
        st.link_button("BANKING77 paper", "https://arxiv.org/abs/2003.04807")
        st.link_button("CFPB regulations", "https://www.consumerfinance.gov/rules-policy/regulations/")
