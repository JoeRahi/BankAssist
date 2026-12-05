"""BankAssist portal entry point. Run with python -m streamlit run app.py."""
import streamlit as st

from ui.project_demo import render_project_demo
from bankassist.config import APP_VERSION, DEFAULT_PROVIDER
from ui.home import render_home
from ui.knowledge import render_knowledge
from ui.analytics import render_analytics
from ui.settings import render_settings
from ui.workspace import initialize_workspace, reset_workspace, render_workspace, PROVIDER_LABELS


st.set_page_config(page_title="BankAssist | Banking Support", page_icon="🏦",
                   layout="wide", initial_sidebar_state="expanded")

# One stylesheet, replacing all previous CSS overrides.
st.markdown("""
<style>
:root { --navy:#102842; --teal:#087F75; --ink:#172B45; --muted:#52647A;
        --line:#DCE4EE; --indigo:#5145A6; --amber:#9A5808; --green:#19724C; }
.block-container { max-width:1440px; padding:3.8rem 2rem 1.6rem; }
[data-testid="stHeader"] { background:rgba(246,248,251,.96); }
[data-testid="stSidebar"] { background:#102842; border-right:1px solid #203B55; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap:.85rem; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#DCE7F2 !important; }
[data-testid="stSidebar"] button { border-radius:9px; }
[data-testid="stSidebar"] button[kind="primary"] { background:#087F75; color:white; }
[data-testid="stSidebar"] hr { border-color:#3A5068; margin:.55rem 0; }
.bank-brand { color:white; font-size:1.55rem; font-weight:750; letter-spacing:-.04em; }
.bank-brand small { display:block; color:#AFC2D7; font-size:.78rem; font-weight:400; letter-spacing:0; margin-top:4px; }
.bank-pagehead { margin:0 0 .35rem; }
.bank-kicker { font-size:.72rem; letter-spacing:.13em; font-weight:750; color:#087F75; text-transform:uppercase; }
.bank-pagehead h1 { font-size:clamp(1.65rem,2.3vw,2.05rem); line-height:1.22; margin:.3rem 0 .2rem; padding:0; color:#102842; }
.bank-pagehead p { margin:0; color:#52647A; font-size:.95rem; line-height:1.4; }
.bank-overview { background:#EAF1F9; border:1px solid #D9E4F1; border-radius:12px; padding:16px 19px; }
.bank-overview strong { color:#163A63; }
.bank-overview p { color:#445970; margin:.25rem 0 0; font-size:.9rem; }
.bank-service { display:flex; align-items:center; gap:12px; min-height:64px; }
.bank-service-icon { display:grid; place-items:center; width:42px; height:42px; border-radius:11px; flex:none; font-size:1.25rem; font-weight:750; }
.bank-service strong { font-size:1rem; color:#172B45; display:block; line-height:1.25; }
.bank-service small { font-size:.82rem; color:#52647A; display:block; line-height:1.35; margin-top:5px; }
.bank-panelhead { display:flex; align-items:center; gap:10px; margin:0 0 6px; }
.bank-panelhead span { width:32px; height:32px; border-radius:8px; display:grid; place-items:center; font-size:.85rem; font-weight:750; flex:none; }
.bank-panelhead strong { font-size:1.05rem; color:#172B45; }
.bank-panelhead small { display:block; color:#52647A; font-size:.8rem; line-height:1.3; margin-top:2px; }
.bank-status { display:inline-block; border-radius:6px; font-size:.8rem; font-weight:700; padding:5px 10px; }
.bank-band { border-left:4px solid var(--teal); background:#E9F5F2; border-radius:6px; padding:11px 14px; color:#184C46; font-size:.9rem; line-height:1.45; }
.bank-band.indigo { border-color:#5145A6; background:#F0EEFB; color:#43388B; }
.bank-band.amber { border-color:#B66C11; background:#FFF4DE; color:#754208; }
.bank-band.green { border-color:#19724C; background:#E8F5ED; color:#195C3F; }
.bank-band.gray { border-color:#64748B; background:#EDF1F6; color:#44546A; }
.bank-band.red { border-color:#C64545; background:#FCECEC; color:#922E2E; }
.bank-stage { display:flex; gap:6px; margin:2px 0; flex-wrap:wrap; }
.bank-stage span { flex:1; min-width:90px; font-size:.78rem; border-bottom:3px solid #DCE4EE; color:#52647A; padding:5px 3px 7px; }
.bank-stage span.done { border-color:#087F75; color:#087F75; font-weight:700; }
.bank-stage span.attention { border-color:#B66C11; color:#89500B; font-weight:700; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius:12px; background:#FFFFFF; }
[data-testid="stForm"] { background:#FFFFFF; border:1px solid #DCE4EE; border-radius:13px; padding:18px; }
[data-testid="stMetric"] { padding:12px 15px; background:white; border:1px solid #DCE4EE; border-radius:10px; }
[data-testid="stMetricValue"] { color:#163A63; font-size:1.65rem; }
.stButton button,.stDownloadButton button { border-radius:8px; font-weight:600; min-height:38px; }
[data-testid="stText"] { white-space:pre-wrap; overflow-wrap:anywhere; }
[data-testid="stText"] pre { white-space:pre-wrap; overflow-wrap:anywhere; }
.block-container hr { margin:.65rem 0; }
@media(max-height:850px) { .block-container { padding-top:3.3rem; padding-bottom:1rem; } }
@media(max-width:850px) { .block-container { padding-left:1rem; padding-right:1rem; } }

/* Always-visible sidebar collapse button */
[data-testid="stSidebarCollapseButton"] {
    visibility: visible !important;
    opacity: 1 !important;
}

[data-testid="stSidebarCollapseButton"] button {
    background-color: #087F75 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    opacity: 1 !important;
    visibility: visible !important;
}

[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebarCollapseButton"] span {
    color: #FFFFFF !important;
    opacity: 1 !important;
    visibility: visible !important;
}
</style>
""", unsafe_allow_html=True)

initialize_workspace()

# Keep internal page identifiers unchanged for compatibility
# with the existing workspace and navigation callbacks.
PAGE_LABELS = {
    "Overview": "Home",
    "Banking assistant": "Banking Chat",
    "Project demo": "Project Demo",
    "Knowledge center": "Banking Library",
    "Banking insights": "Analytics",
    "AI settings": "Settings",
}

PAGE_DESCRIPTIONS = {
    "Overview": (
        "Explore available banking services and learn how "
        "BankAssist works."
    ),
    "Banking assistant": (
        "Ask a banking question or get help with a "
        "transaction problem."
    ),
    "Project demo": (
        "See BankAssist in action with a live demonstration."
    ),
    "Knowledge center": (
        "Search banking intent examples and official US "
        "regulatory references."
    ),
    "Banking insights": (
        "Explore statistics from real CFPB consumer "
        "complaint records."
    ),
    "AI settings": (
        "Choose your AI provider and inspect its configuration."
    ),
}

if st.session_state.get("bankassist_page") not in PAGE_LABELS:
    st.session_state.bankassist_page = "Overview"


def new_request():
    reset_workspace()
    st.session_state.bankassist_page = "Banking assistant"


with st.sidebar:
    st.markdown(
        """
        <div class="bank-brand">
            BankAssist
            <small>AI-powered banking assistance</small>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.button(
        "＋ Ask a new question",
        type="primary",
        width="stretch",
        on_click=new_request,
        help="Start a new request and replace the current session case.",
    )

    st.divider()
    st.caption("NAVIGATION")

    page = st.radio(
        "Navigation",
        list(PAGE_LABELS),
        format_func=lambda value: PAGE_LABELS[value],
        key="bankassist_page",
        label_visibility="collapsed",
    )

    st.caption(PAGE_DESCRIPTIONS[page])

    st.divider()
    st.caption("SERVICE COVERAGE")

    st.markdown("**International assistance**")
    st.caption("General banking knowledge and practical guidance.")

    st.markdown("**US regulatory assistance**")
    st.caption("Evidence-based guidance for supported consumer disputes.")

    st.divider()
    st.caption("AI CONFIGURATION")

    provider = st.session_state.get(
        "bankassist_preferred_provider",
        DEFAULT_PROVIDER,
    )

    st.markdown("**Selected AI provider**")
    st.caption(PROVIDER_LABELS.get(provider, provider))

    st.caption(f"University project · COE548 · v{APP_VERSION}")


if page == "Overview":
    render_home()

elif page == "Banking assistant":
    render_workspace()

elif page == "Knowledge center":
    render_knowledge()

elif page == "Banking insights":
    render_analytics()

elif page == "AI settings":
    render_settings()

elif page == "Project demo":
    render_project_demo()
