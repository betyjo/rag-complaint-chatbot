"""
app.py  —  Task 4: Streamlit interactive chat UI for CrediTrust RAG Chatbot.

Run with:
    streamlit run app.py
"""

import logging
import streamlit as st

from src.utils import setup_logging, format_sources_markdown
from src.rag_pipeline import RAGPipeline
from src.config import TARGET_PRODUCTS

setup_logging(logging.WARNING)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CrediTrust Complaint Chatbot",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.main-header { font-size: 2rem; font-weight: 700; color: #1a3c5e; }
.sub-header  { font-size: 0.95rem; color: #666; margin-bottom: 1.5rem; }
.answer-box  {
    background: #f0f4f8;
    border-left: 4px solid #1a3c5e;
    padding: 1rem 1.2rem;
    border-radius: 6px;
    font-size: 0.95rem;
    line-height: 1.7;
}
.source-box {
    background: #fafafa;
    border: 1px solid #dde3ea;
    padding: 0.8rem 1rem;
    border-radius: 6px;
    font-size: 0.85rem;
}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">💬 CrediTrust Complaint Intelligence</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Ask plain-English questions about customer complaints '
    'across Credit Cards, Personal Loans, Savings Accounts and Money Transfers.</div>',
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")

    product_options = ["All products"] + [p.title() for p in TARGET_PRODUCTS]
    selected_product = st.selectbox(
        "Filter by product",
        product_options,
        help="Restrict retrieval to a single product category.",
    )
    product_filter = None if selected_product == "All products" else selected_product.lower()

    top_k = st.slider("Sources to retrieve (k)", min_value=1, max_value=10, value=5)

    st.divider()
    st.markdown("**💡 Example questions**")
    examples = [
        "Why are customers unhappy with credit cards?",
        "What are the most common personal loan complaints?",
        "What issues do customers face with money transfers?",
        "Are there fraud complaints for savings accounts?",
        "Which company has the most credit card complaints?",
        "What billing problems do credit card users report?",
        "Are there complaints about unexpected fees?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state["prefill"] = ex

    st.divider()
    st.caption("CrediTrust Financial · Internal AI Tool · v1.0")

# ── Session state ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# ── Load pipeline (cached across sessions) ────────────────────────────────────
@st.cache_resource(show_spinner="Loading RAG pipeline …")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline(top_k=5)

# ── Question form ─────────────────────────────────────────────────────────────
prefill = st.session_state.pop("prefill", "")

with st.form("chat_form", clear_on_submit=True):
    col1, col2 = st.columns([5, 1])
    with col1:
        question = st.text_input(
            "Question",
            value=prefill,
            placeholder="e.g. Why are customers complaining about credit card fees?",
            label_visibility="collapsed",
        )
    with col2:
        submitted = st.form_submit_button("Ask ➤", use_container_width=True)

if st.button("🗑️ Clear history", use_container_width=False):
    st.session_state.history = []
    st.rerun()

# ── Run pipeline ──────────────────────────────────────────────────────────────
if submitted and question.strip():
    pipeline = load_pipeline()
    with st.spinner("Searching complaints and generating answer …"):
        result = pipeline.query(
            question=question.strip(),
            k=top_k,
            product_filter=product_filter,
        )
    st.session_state.history.append({
        "question":       question.strip(),
        "answer":         result["answer"],
        "sources":        result["sources"],
        "product_filter": selected_product,
    })

# ── Render chat history ───────────────────────────────────────────────────────
for turn in reversed(st.session_state.history):
    st.markdown(f"**🧑 You** _(filter: {turn['product_filter']})_\n\n> {turn['question']}")
    st.markdown("**🤖 CrediTrust AI**")
    st.markdown(f'<div class="answer-box">{turn["answer"]}</div>', unsafe_allow_html=True)

    with st.expander("📄 View retrieved sources", expanded=False):
        st.markdown(
            f'<div class="source-box">{format_sources_markdown(turn["sources"])}</div>',
            unsafe_allow_html=True,
        )
    st.divider()

# ── Empty state ───────────────────────────────────────────────────────────────
if not st.session_state.history:
    st.info(
        "👋 Type a question above or pick one from the sidebar. "
        "The system retrieves real complaint excerpts and generates a synthesised answer."
    )
