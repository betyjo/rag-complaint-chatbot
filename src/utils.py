"""
utils.py  —  Shared utility functions for the CrediTrust RAG Chatbot.
"""

import logging
import sys
from pathlib import Path
from typing import List, Dict, Any

from src.config import DATA_DIR, PROCESSED_DIR, VECTOR_STORE_DIR, RAW_DATA_DIR


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger with a readable format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def ensure_dirs() -> None:
    """Create all required project directories if they don't exist."""
    for d in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DIR, VECTOR_STORE_DIR]:
        Path(d).mkdir(parents=True, exist_ok=True)


def word_count(text: str) -> int:
    """Return the number of whitespace-separated tokens in text."""
    if not text or not isinstance(text, str):
        return 0
    return len(text.split())


def truncate(text: str, max_chars: int = 300) -> str:
    """Return text truncated to max_chars with an ellipsis if cut."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + " …"


def format_sources_markdown(sources: List[Dict[str, Any]]) -> str:
    """
    Format retrieved source chunks into a Markdown string
    for display in the Streamlit UI.
    """
    if not sources:
        return "_No sources retrieved._"

    parts = []
    for i, src in enumerate(sources, start=1):
        score   = src.get("score", 0)
        product = src.get("product_category", "N/A")
        issue   = src.get("issue", "N/A")
        company = src.get("company", "N/A")
        date    = src.get("date_received", "N/A")
        text    = truncate(src.get("text", ""), max_chars=250)
        parts.append(
            f"**Source {i}** (relevance: {score:.3f})\n"
            f"- **Product:** {product}\n"
            f"- **Issue:** {issue}\n"
            f"- **Company:** {company}\n"
            f"- **Date:** {date}\n"
            f"- **Excerpt:** {text}"
        )
    return "\n\n---\n\n".join(parts)
