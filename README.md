# CrediTrust RAG Complaint Chatbot

An internal AI tool that lets product, support, and compliance teams ask plain-English questions about customer complaints — powered by Retrieval-Augmented Generation (RAG).

## Project Structure

```
rag-complaint-chatbot/
├── src/
│   ├── config.py          # Central configuration
│   ├── preprocess.py      # Task 1: EDA & data cleaning
│   ├── chunking.py        # Task 2: Stratified sampling & text chunking
│   ├── embeddings.py      # Task 2: Embedding model wrapper (all-MiniLM-L6-v2)
│   ├── vector_store.py    # Task 2: FAISS & ChromaDB vector stores
│   ├── retriever.py       # Task 3: Semantic retriever
│   ├── generator.py       # Task 3: HuggingFace LLM generator
│   ├── rag_pipeline.py    # Task 3: End-to-end RAG pipeline
│   └── utils.py           # Shared helpers
├── notebooks/
│   ├── 01_eda_preprocessing.py          # Task 1 walkthrough
│   ├── 02_chunking_embedding_indexing.py # Task 2 walkthrough
│   └── 03_rag_evaluation.py             # Task 3 evaluation
├── tests/
│   └── test_preprocess.py
├── app.py                 # Task 4: Streamlit chat UI
├── requirements.txt
└── .gitignore
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

## Running the Tasks

```bash
# Task 1 — EDA & preprocessing
python notebooks/01_eda_preprocessing.py

# Task 2 — Chunking, embedding & indexing (builds the vector store)
python notebooks/02_chunking_embedding_indexing.py

# Task 3 — RAG evaluation
python notebooks/03_rag_evaluation.py

# Task 4 — Launch the Streamlit UI
streamlit run app.py
```

## Data

Download the CFPB complaints dataset and place it at `data/raw/complaints.csv`.  
Pre-built embeddings (`complaint_embeddings.parquet`) go in `data/processed/`.

## Tech Stack

| Component | Choice |
|-----------|--------|
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | ChromaDB (primary) / FAISS (alternative) |
| LLM | `google/flan-t5-base` (swappable via `LLM_MODEL` env var) |
| UI | Streamlit |
| Tests | pytest |
