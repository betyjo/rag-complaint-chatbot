"""
03_rag_evaluation.py  —  Task 3: Qualitative RAG Evaluation.

Run from the project root:
    python notebooks/03_rag_evaluation.py

Outputs:
    assets/rag_evaluation_table.md
"""

# %% [markdown]
# # Task 3 — RAG Pipeline Qualitative Evaluation
# **CrediTrust Financial | RAG Complaint Chatbot**
#
# We run 8 representative questions through the full pipeline and record:
# Question | Generated Answer | Top Sources | Quality Score (1-5) | Comments

# %%
import sys, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import setup_logging
from src.rag_pipeline import RAGPipeline

setup_logging(logging.WARNING)
ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(exist_ok=True)

# %% [markdown]
# ## 1 — Load Pipeline

# %%
pipeline = RAGPipeline()

# %% [markdown]
# ## 2 — Evaluation Questions

# %%
QUESTIONS = [
    {"q": "Why are customers unhappy with credit cards?",             "f": "credit card"},
    {"q": "What are the most common personal loan complaints?",       "f": "personal loan"},
    {"q": "What issues do customers face with money transfers?",      "f": "money transfer"},
    {"q": "Are there fraud-related complaints for savings accounts?", "f": "savings account"},
    {"q": "Which company has the most credit card billing complaints?","f": None},
    {"q": "How long do complaint resolution delays typically last?",   "f": None},
    {"q": "What do customers say about unexpected fees?",              "f": None},
    {"q": "Are customers reporting issues with account closures?",     "f": None},
]

# %% [markdown]
# ## 3 — Run & Display Results

# %%
rows = []
for item in QUESTIONS:
    result = pipeline.query(question=item["q"], product_filter=item["f"])
    answer = result["answer"]
    srcs   = result["sources"]

    top2 = " | ".join(
        f"{s.get('product_category','?')} — {s.get('issue','?')} (score={s.get('score',0):.3f})"
        for s in srcs[:2]
    ) or "_none_"

    rows.append({"question": item["q"], "filter": item["f"] or "all",
                 "answer": answer, "sources": top2})

    print(f"\n{'='*65}")
    print(f"Q  : {item['q']}")
    print(f"F  : {item['f'] or 'all'}")
    print(f"A  : {answer[:300]}")
    print(f"SRC: {top2}")

# %% [markdown]
# ## 4 — Markdown Evaluation Table

# %%
header = (
    "| # | Question | Filter | Answer (truncated) | Top Sources | Score | Notes |\n"
    "|---|----------|--------|-------------------|-------------|-------|-------|\n"
)
body = ""
for i, r in enumerate(rows, 1):
    a = r["answer"][:120].replace("|", "\\|").replace("\n", " ") + "…"
    q = r["question"].replace("|", "\\|")
    body += f"| {i} | {q} | {r['filter']} | {a} | {r['sources']} | _/5_ | |\n"

table = header + body
print("\n" + "="*65)
print("MARKDOWN TABLE (copy to report)")
print("="*65)
print(table)

out = ASSETS / "rag_evaluation_table.md"
out.write_text(table, encoding="utf-8")
print(f"\n✅ Saved to {out}")
