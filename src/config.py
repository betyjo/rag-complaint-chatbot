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
