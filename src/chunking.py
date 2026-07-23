"""
chunking.py  —  Task 2: Stratified sampling and text chunking.

Functions:
    stratified_sample(df, n, seed)    -> pd.DataFrame
    chunk_text(text, size, overlap)   -> list[str]
    chunk_dataframe(df)               -> list[dict]
"""

import logging
import pandas as pd
from typing import List, Dict, Any

from src.config import CHUNK_SIZE, CHUNK_OVERLAP, SAMPLE_SIZE, RANDOM_SEED

logger = logging.getLogger(__name__)


def stratified_sample(
    df: pd.DataFrame,
    n: int = SAMPLE_SIZE,
    seed: int = RANDOM_SEED,
    stratify_col: str = "product_category",
) -> pd.DataFrame:
    """
    Draw a stratified sample of n rows preserving the product_category
    distribution of the full dataset.

    For each category c with count N_c:
        sample_size_c = round(n * N_c / total)
    Any rounding deficit is filled from the largest category.
    """
    total = len(df)
    if n >= total:
        logger.warning("Requested sample (%d) >= dataset (%d). Returning full dataset.", n, total)
        return df.copy()

    counts = df[stratify_col].value_counts()
    fractions = (counts / total * n).round().astype(int)
    deficit = n - fractions.sum()
    if deficit != 0:
        fractions[fractions.idxmax()] += deficit

    parts: List[pd.DataFrame] = []
    for cat, k in fractions.items():
        subset = df[df[stratify_col] == cat]
        parts.append(subset.sample(n=min(k, len(subset)), random_state=seed))

    sampled = (
        pd.concat(parts, ignore_index=True)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )
    logger.info(
        "Stratified sample: %d rows from %d (%.1f%%)\n%s",
        len(sampled), total, 100 * len(sampled) / total,
        sampled[stratify_col].value_counts().to_string(),
    )
    return sampled


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """
    Split text into overlapping character-level chunks.

    Uses a sliding window with sentence-boundary snapping
    (looks for '. ', '! ', '? ' within ±30 chars of the cut point).

    Defaults: chunk_size=500, overlap=50
      - 500 chars ≈ 80-100 words; enough context per chunk.
      - 50-char overlap preserves continuity across boundaries.
    """
    if not text:
        return []
    step = chunk_size - overlap
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            window = text[max(end - 30, start): min(end + 30, len(text))]
            for sep in (". ", "! ", "? ", "\n"):
                idx = window.find(sep)
                if idx != -1:
                    end = max(end - 30, start) + idx + len(sep)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def chunk_dataframe(
    df: pd.DataFrame,
    text_col: str = "clean_narrative",
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    Chunk every narrative in df and return a flat list of dicts,
    each containing the chunk text plus all complaint metadata.
    """
    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        text   = str(row.get(text_col, ""))
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        total  = len(chunks)
        for idx, chunk in enumerate(chunks):
            records.append({
                "text":             chunk,
                "complaint_id":     row.get("complaint_id", ""),
                "product_category": row.get("product_category", ""),
                "product":          row.get("product", ""),
                "issue":            row.get("issue", ""),
                "sub_issue":        row.get("sub_issue", ""),
                "company":          row.get("company", ""),
                "state":            row.get("state", ""),
                "date_received":    row.get("date_received", ""),
                "chunk_index":      idx,
                "total_chunks":     total,
            })
    logger.info("Chunking complete: %d complaints → %d chunks.", len(df), len(records))
    return records
