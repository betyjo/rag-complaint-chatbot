"""
app.py  —  Task 4: Streamlit UI for the CrediTrust RAG Chatbot.

Run with:
    streamlit run app.py
"""

import streamlit as st

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CrediTrust Complaint Chatbot",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("💬 CrediTrust Complaint Intelligence")
st.caption("Ask plain-English questions about customer complaints.")

# ── Placeholder ──────────────────────────────────────────────────────────────
question = st.text_input("Your question", placeholder="e.g. Why are customers unhappy with credit cards?")
if st.button("Ask"):
    if question.strip():
        st.info("Pipeline not connected yet — coming in next commit.")
    else:
        st.warning("Please enter a question.")
