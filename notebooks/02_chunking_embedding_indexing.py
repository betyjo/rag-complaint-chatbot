"""
02_chunking_embedding_indexing.py  —  Task 2: Chunking, Embedding & Indexing.

Run from the project root:
    python notebooks/02_chunking_embedding_indexing.py

Outputs:
    data/processed/sample_complaints.csv
    vector_store/  (persisted ChromaDB index)
    assets/sampling_distribution.png
    assets/chunk_length_distribution.png
"""

# %% [markdown]
# # Task 2 — Text Chunking, Embedding & Vector Store Indexing
# **CrediTrust Financial | RAG Complaint Chatbot**

# %%
import sys, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import setup_logging
from src.config import (
    FILTERED_CSV, SAMPLE_CSV, VECTOR_STORE_DIR,
    SAMPLE_SIZE, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL,
)
from src.chunking import stratified_sample, chunk_dataframe
from src.embeddings import EmbeddingModel
from src.vector_store import ChromaVectorStore

setup_logging(logging.INFO)
sns.set_theme(style="whitegrid")
ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(exist_ok=True)

# %% [markdown]
# ## 1 — Load Filtered Dataset

# %%
if not Path(FILTERED_CSV).exists():
    raise FileNotFoundError(
        f"Run 01_eda_preprocessing.py first to generate {FILTERED_CSV}"
    )
df = pd.read_csv(FILTERED_CSV, low_memory=False)
print(f"Loaded: {df.shape}")
print(df["product_category"].value_counts())

# %% [markdown]
# ## 2 — Stratified Sample (10K–15K)

# %%
df_sample = stratified_sample(df, n=SAMPLE_SIZE)
print(f"\nSample size: {len(df_sample):,}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
colors = ["#1a3c5e", "#2e86ab", "#e84855", "#f4a261"]
df["product_category"].value_counts().plot(
    kind="pie", ax=axes[0], autopct="%1.1f%%", colors=colors, startangle=90
)
axes[0].set_title("Full Dataset", fontweight="bold"); axes[0].set_ylabel("")
df_sample["product_category"].value_counts().plot(
    kind="pie", ax=axes[1], autopct="%1.1f%%", colors=colors, startangle=90
)
axes[1].set_title(f"Stratified Sample (n={len(df_sample):,})", fontweight="bold")
axes[1].set_ylabel("")
plt.tight_layout()
plt.savefig(ASSETS / "sampling_distribution.png", dpi=120)
plt.show()

df_sample.to_csv(SAMPLE_CSV, index=False)
print(f"Sample saved to {SAMPLE_CSV}")

# %% [markdown]
# ## 3 — Text Chunking (size=500, overlap=50)

# %%
chunks = chunk_dataframe(df_sample, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
print(f"\nTotal chunks: {len(chunks):,}")
print(f"Avg per complaint: {len(chunks)/len(df_sample):.1f}")

chunk_lens = [len(c["text"]) for c in chunks]
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(chunk_lens, bins=50, color="#2e86ab", edgecolor="white")
ax.set_title("Chunk Character Length Distribution", fontweight="bold")
ax.set_xlabel("Characters")
ax.set_ylabel("Frequency")
plt.tight_layout()
plt.savefig(ASSETS / "chunk_length_distribution.png", dpi=120)
plt.show()

# %% [markdown]
# ## 4 — Embed with all-MiniLM-L6-v2

# %%
embedder   = EmbeddingModel(model_name=EMBEDDING_MODEL)
texts      = [c["text"] for c in chunks]
print(f"\nEmbedding {len(texts):,} chunks …")
embeddings = embedder.embed(texts, batch_size=128, show_progress=True)
print(f"Shape: {embeddings.shape}")
print(f"L2 norm of first vector: {np.linalg.norm(embeddings[0]):.4f}  (should be ~1.0)")

# %% [markdown]
# ## 5 — Index into ChromaDB

# %%
store = ChromaVectorStore(persist_dir=VECTOR_STORE_DIR)
store.add(embeddings=embeddings, metadata_list=chunks, batch_size=500)
print(f"\nChromaDB total: {store.collection.count():,} documents")

# %% [markdown]
# ## 6 — Smoke Test

# %%
q      = "credit card billing dispute unexpected charge"
q_vec  = embedder.embed_query(q)
results = store.search(q_vec, k=3)
print(f"\nQuery: {q!r}")
for i, r in enumerate(results, 1):
    print(f"\n[{i}] score={r['score']:.4f} | product={r.get('product_category')} | issue={r.get('issue')}")
    print(f"    {r.get('text','')[:180]} …")

print("\n✅ Task 2 complete. Vector store saved to", VECTOR_STORE_DIR)
