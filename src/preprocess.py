"""
preprocess.py  —  Task 1: EDA & Preprocessing for CFPB complaint data.

Functions:
    load_raw_data(path)       -> pd.DataFrame
    filter_products(df)       -> pd.DataFrame
    clean_narrative(text)     -> str
    preprocess(df)            -> pd.DataFrame
    save_filtered(df, path)   -> None
"""

import re
import logging
import pandas as pd
from pathlib import Path

from src.config import (
    RAW_PRODUCT_COL, RAW_NARRATIVE_COL, RAW_ISSUE_COL,
    RAW_SUBISSUE_COL, RAW_COMPANY_COL, RAW_STATE_COL,
    RAW_DATE_COL, RAW_ID_COL, TARGET_PRODUCTS, FILTERED_CSV,
)

logger = logging.getLogger(__name__)

# ── Product normalisation map ───────────────────────────────────────────────
_PRODUCT_MAP = {
    "credit card":                                        "credit card",
    "credit card or prepaid card":                        "credit card",
    "prepaid card":                                       "credit card",
    "consumer loan":                                      "personal loan",
    "personal loan":                                      "personal loan",
    "student loan":                                       "personal loan",
    "payday loan":                                        "personal loan",
    "payday loan, title loan, or personal loan":          "personal loan",
    "vehicle loan or lease":                              "personal loan",
    "checking or savings account":                        "savings account",
    "savings account":                                    "savings account",
    "bank account or service":                            "savings account",
    "money transfers":                                    "money transfer",
    "money transfer":                                     "money transfer",
    "money transfer, virtual currency, or money service": "money transfer",
    "virtual currency":                                   "money transfer",
}

# ── Boilerplate regex ───────────────────────────────────────────────────────
_BOILERPLATE_RE = re.compile(
    r"i am writing to (file|submit|make) a (complaint|formal complaint)"
    r"|to whom it may concern[,\.]?"
    r"|dear (sir|madam|cfpb|consumer financial protection bureau)[,\.]?"
    r"|this letter is (to|in) (inform|notify|file)"
    r"|xxxx",
    flags=re.IGNORECASE,
)


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Load the raw CFPB CSV (supports .csv and .csv.gz)."""
    path = Path(path)
    logger.info("Loading raw data from %s …", path)
    df = pd.read_csv(path, low_memory=False)
    logger.info("Loaded %d rows, %d columns.", len(df), df.shape[1])
    return df


def filter_products(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the four target product categories with non-empty narratives."""
    df = df.copy()
    df["product_category"] = (
        df[RAW_PRODUCT_COL].str.lower().str.strip().map(_PRODUCT_MAP)
    )
    before = len(df)
    df = df[df["product_category"].isin(TARGET_PRODUCTS)].copy()
    logger.info("Product filter: %d → %d rows.", before, len(df))

    before = len(df)
    df = df[df[RAW_NARRATIVE_COL].notna()].copy()
    df = df[df[RAW_NARRATIVE_COL].str.strip() != ""].copy()
    logger.info("Narrative filter: %d → %d rows.", before, len(df))
    return df


def clean_narrative(text: str) -> str:
    """
    Clean a single complaint narrative:
      1. Lowercase
      2. Remove boilerplate / CFPB redaction tokens
      3. Remove URLs and special characters
      4. Collapse whitespace
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _BOILERPLATE_RE.sub(" ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s.,!?'\"-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Full preprocessing pipeline: filter → clean → rename → select."""
    df = filter_products(df)
    logger.info("Cleaning narratives …")
    df["clean_narrative"] = df[RAW_NARRATIVE_COL].apply(clean_narrative)

    before = len(df)
    df = df[df["clean_narrative"].str.len() > 20].copy()
    logger.info("Post-clean filter: %d → %d rows.", before, len(df))

    df = df.rename(columns={
        RAW_ID_COL: "complaint_id", RAW_ISSUE_COL: "issue",
        RAW_SUBISSUE_COL: "sub_issue", RAW_COMPANY_COL: "company",
        RAW_STATE_COL: "state", RAW_DATE_COL: "date_received",
        RAW_PRODUCT_COL: "product",
    })
    keep = ["complaint_id", "product", "product_category", "issue",
            "sub_issue", "company", "state", "date_received", "clean_narrative"]
    df = df[[c for c in keep if c in df.columns]].reset_index(drop=True)
    logger.info("Preprocessing complete. Final shape: %s", df.shape)
    return df


def save_filtered(df: pd.DataFrame, path: str | Path = FILTERED_CSV) -> None:
    """Save the preprocessed DataFrame to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved filtered dataset to %s (%d rows).", path, len(df))
