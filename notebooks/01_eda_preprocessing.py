"""
01_eda_preprocessing.py  —  Task 1: EDA and Data Preprocessing.

Run from the project root:
    python notebooks/01_eda_preprocessing.py

Outputs:
    data/processed/filtered_complaints.csv
    assets/eda_product_distribution.png
    assets/eda_word_count.png
    assets/eda_filtered_distribution.png
"""

# %% [markdown]
# # Task 1 — Exploratory Data Analysis & Preprocessing
# **CrediTrust Financial | RAG Complaint Chatbot**

# %%
import sys, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from src.utils import setup_logging, word_count
from src.preprocess import load_raw_data, preprocess, save_filtered
from src.config import (
    RAW_DATA_DIR, FILTERED_CSV,
    RAW_PRODUCT_COL, RAW_NARRATIVE_COL,
)

setup_logging(logging.INFO)
sns.set_theme(style="whitegrid", palette="muted")
ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(exist_ok=True)

# %% [markdown]
# ## 1 — Load Raw Data

# %%
RAW_FILE = RAW_DATA_DIR / "complaints.csv"

if not RAW_FILE.exists():
    import random, string, numpy as np
    print(f"[DEMO] {RAW_FILE} not found — generating synthetic data …")
    rng = random.Random(42)
    products = [
        "Credit card", "Credit Card or Prepaid Card",
        "Payday loan, title loan, or personal loan",
        "Checking or Savings Account", "Money transfers",
        "Money transfer, virtual currency, or money service",
        "Mortgage", "Debt collection",
    ]
    issues = ["Billing dispute", "Fraud", "Account closure", "Fees", "Transfer delay"]
    companies = ["Bank A", "Bank B", "FinCorp", "PayQuick"]
    states = ["CA", "TX", "NY", "FL", "WA"]

    def fake_narrative(n=60):
        return " ".join(
            "".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 9)))
            for _ in range(n)
        )

    n = 3000
    raw_df = pd.DataFrame({
        "Complaint ID":                 range(1, n + 1),
        "Product":                      [rng.choice(products) for _ in range(n)],
        "Issue":                        [rng.choice(issues) for _ in range(n)],
        "Sub-issue":                    [rng.choice(issues + [None]) for _ in range(n)],
        "Consumer complaint narrative": [
            fake_narrative(rng.randint(10, 150)) if rng.random() > 0.2 else None
            for _ in range(n)
        ],
        "Company":       [rng.choice(companies) for _ in range(n)],
        "State":         [rng.choice(states) for _ in range(n)],
        "Date received": pd.date_range("2020-01-01", periods=n, freq="h").strftime("%Y-%m-%d"),
    })
    RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(RAW_FILE, index=False)
    print(f"[DEMO] Synthetic CSV saved to {RAW_FILE}")

df_raw = load_raw_data(RAW_FILE)
print(f"\nRaw shape: {df_raw.shape}")
print(df_raw[RAW_PRODUCT_COL].value_counts().head(10))

# %% [markdown]
# ## 2 — Complaint Distribution Across Products

# %%
product_counts = df_raw[RAW_PRODUCT_COL].value_counts()
fig, ax = plt.subplots(figsize=(10, 6))
product_counts.head(15).plot(kind="barh", ax=ax, color="#1a3c5e")
ax.set_title("Top 15 Products by Complaint Volume", fontweight="bold")
ax.set_xlabel("Complaints")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(ASSETS / "eda_product_distribution.png", dpi=120)
plt.show()

# %% [markdown]
# ## 3 — Narrative Coverage and Length

# %%
df_raw["has_narrative"] = (
    df_raw[RAW_NARRATIVE_COL].notna()
    & (df_raw[RAW_NARRATIVE_COL].str.strip() != "")
)
print(f"With narrative:    {df_raw['has_narrative'].sum():,}")
print(f"Without narrative: {(~df_raw['has_narrative']).sum():,}")
print(f"Coverage:          {100 * df_raw['has_narrative'].mean():.1f}%")

df_with = df_raw[df_raw["has_narrative"]].copy()
df_with["word_count"] = df_with[RAW_NARRATIVE_COL].apply(word_count)
print("\nWord count stats:")
print(df_with["word_count"].describe(percentiles=[.05, .25, .5, .75, .95]))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df_with["word_count"].clip(upper=800), bins=50, color="#2e86ab", edgecolor="white")
axes[0].set_title("Word Count Distribution")
axes[0].set_xlabel("Words")
axes[1].hist(df_with["word_count"].clip(upper=800), bins=50, color="#e84855", edgecolor="white", log=True)
axes[1].set_title("Word Count Distribution (log scale)")
axes[1].set_xlabel("Words")
plt.tight_layout()
plt.savefig(ASSETS / "eda_word_count.png", dpi=120)
plt.show()

# %% [markdown]
# ## 4 — Filter, Clean, Save

# %%
df_clean = preprocess(df_raw)
print(f"\nCleaned shape: {df_clean.shape}")
print(df_clean["product_category"].value_counts())

fig, ax = plt.subplots(figsize=(7, 4))
df_clean["product_category"].value_counts().plot(
    kind="bar", ax=ax,
    color=["#1a3c5e", "#2e86ab", "#e84855", "#f4a261"],
    edgecolor="white",
)
ax.set_title("Filtered Dataset — Complaints by Product Category", fontweight="bold")
ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.savefig(ASSETS / "eda_filtered_distribution.png", dpi=120)
plt.show()

save_filtered(df_clean, FILTERED_CSV)
print(f"\n✅ Saved: {FILTERED_CSV}")
