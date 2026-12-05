"""Banking services landing page; examples are not customer records."""
import streamlit as st
from bankassist.config import SUPPORTED_INTENTS
from tools.intent_search import get_intent_categories
from ui.workspace import initialize_workspace, reset_workspace

SERVICES = [
    ("Card payments", "Duplicate or unfamiliar charges", "💳", "#E7EFFB", "#234C82",
     "I was charged twice for the same debit card purchase. What should I do?", "debit_card"),
    ("Card security", "Lost, stolen or compromised cards", "🛡", "#FCECE8", "#A44132",
     "My debit card was stolen. How can I protect my account?", "debit_card"),
    ("ATM disputes", "Unrecognized cash withdrawals", "ATM", "#FFF1DA", "#8A540B",
     "My bank statement shows a cash withdrawal from an ATM that I did not make. What steps should I take to dispute it?", "atm"),
    ("Domestic transfers", "Missing or failed transfers", "↔", "#E3F3EF", "#087F75",
     "I transferred money, but the recipient has not received it. What should I do?", "domestic_transfer"),
    ("Direct debits", "Unrecognized account deductions", "▤", "#EEEBFA", "#5145A6",
     "A direct debit appeared on my account that I did not authorize. How can I report it?", "direct_debit"),
    ("International transfers", "Problems with cross-border transfers", "◎", "#E5F1F8", "#246384",
     "I sent an international money transfer, but the recipient has not received it. What should I do?", "international_transfer"),
]


def start_service(service=None):
    initialize_workspace()
    reset_workspace()
    if service is not None:
        st.session_state.bankassist_starter = {"description": service[5], "payment_method": service[6]}
    st.session_state.bankassist_page = "Banking assistant"


def render_home():
    initialize_workspace()
    st.markdown('''<div class="bank-pagehead"><div class="bank-kicker">Support center</div>
        <h1>How can we help you?</h1><p>Choose a banking service or describe a transaction problem.</p></div>''',
        unsafe_allow_html=True)
    main, side = st.columns([2.2, 1], gap="medium")
    with main:
        for start in range(0, len(SERVICES), 2):
            for column, service in zip(st.columns(2), SERVICES[start:start+2]):
                title, description, icon, background, color, _, _ = service
                with column, st.container(border=True):
                    st.markdown(f'''<div class="bank-service"><div class="bank-service-icon" style="background:{background};color:{color}">{icon}</div>
                        <div><strong>{title}</strong><small>{description}</small></div></div>''', unsafe_allow_html=True)
                    st.button("Open example →", key=f"service_{title}", width="stretch",
                              on_click=start_service, args=(service,))
        st.caption("Examples are editable test scenarios. Opening one replaces the current session case.")
    with side:
        st.markdown('''<div class="bank-overview"><strong>Start a new request</strong><p>Get conditional assistance with a US consumer banking issue.</p></div>''', unsafe_allow_html=True)
        st.button("Describe my issue", type="primary", width="stretch", on_click=start_service)
        with st.container(border=True):
            st.markdown("**How your request is handled**")
            st.markdown("**01 · Understand**  \nIdentify the banking issue.")
            st.markdown("**02 · Investigate**  \nRetrieve official regulatory evidence.")
            st.markdown("**03 · Review**  \nCheck findings and prepare a draft if approved.")
        with st.container(border=True):
            try:
                categories = len(get_intent_categories())
                st.markdown(f"**{categories}** classification categories · **{len(SUPPORTED_INTENTS)}** investigation categories")
            except (OSError, ValueError):
                st.caption("Intent inventory unavailable. Check local dataset setup.")
            st.caption("Coverage counts, not measured accuracy.")
    st.caption("BankAssist does not access accounts, make payments or submit disputes. Do not enter sensitive details.")
