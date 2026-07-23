"""
config.py  —  Central configuration for the CrediTrust RAG Chatbot.
"""

import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT_DIR         = Path(__file__).resolve().parent.parent
DATA_DIR         = ROOT_DIR / "data"
RAW_DATA_DIR     = DATA_DIR / "raw"
PROCESSED_DIR    = DATA_DIR / "processed"
VECTOR_STORE_DIR = ROOT_DIR / "vector_store"

FILTERED_CSV       = PROCESSED_DIR / "filtered_complaints.csv"
SAMPLE_CSV         = PROCESSED_DIR / "sample_complaints.csv"
EMBEDDINGS_PARQUET = PROCESSED_DIR / "complaint_embeddings.parquet"

# ── Raw CFPB column names ──────────────────────────────────────────────────
RAW_PRODUCT_COL   = "Product"
RAW_NARRATIVE_COL = "Consumer complaint narrative"
RAW_ISSUE_COL     = "Issue"
RAW_SUBISSUE_COL  = "Sub-issue"
RAW_COMPANY_COL   = "Company"
RAW_STATE_COL     = "State"
RAW_DATE_COL      = "Date received"
RAW_ID_COL        = "Complaint ID"

# ── Target product categories ──────────────────────────────────────────────
TARGET_PRODUCTS = [
    "credit card",
    "personal loan",
    "savings account",
    "money transfer",
]

# ── Sampling ───────────────────────────────────────────────────────────────
SAMPLE_SIZE = 12_000
RANDOM_SEED = 42

# ── Chunking ───────────────────────────────────────────────────────────────
CHUNK_SIZE    = 500   # characters per chunk
CHUNK_OVERLAP = 50    # overlap between consecutive chunks

# ── Embedding model ────────────────────────────────────────────────────────
# all-MiniLM-L6-v2: 384-dim, ~80MB, fast on CPU, strong semantic similarity
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ── Vector store ───────────────────────────────────────────────────────────
CHROMA_COLLECTION = "cfpb_complaints"
FAISS_INDEX_FILE  = VECTOR_STORE_DIR / "faiss_index"

# ── Retrieval ──────────────────────────────────────────────────────────────
TOP_K = 5   # number of chunks returned per query

# ── LLM ───────────────────────────────────────────────────────────────────
LLM_MODEL          = os.getenv("LLM_MODEL", "google/flan-t5-base")
LLM_MAX_NEW_TOKENS = 512
LLM_TEMPERATURE    = 0.2

# ── Prompt template ────────────────────────────────────────────────────────
PROMPT_TEMPLATE = """You are a financial analyst assistant for CrediTrust Financial.
Your task is to answer questions about customer complaints submitted by real consumers.
Use ONLY the retrieved complaint excerpts provided below to formulate your answer.
If the context does not contain enough information to answer the question, clearly state:
"I don't have enough information in the retrieved complaints to answer this question."

Do NOT make up information. Be concise, factual, and helpful.

Retrieved Complaint Excerpts:
{context}

Question: {question}

Answer:"""
