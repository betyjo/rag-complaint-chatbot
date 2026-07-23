"""
vector_store.py  —  Task 2: Vector store management (FAISS + ChromaDB).

Classes:
    FAISSVectorStore   — flat inner-product index with metadata sidecar
    ChromaVectorStore  — persistent ChromaDB collection
    get_vector_store() — factory function

Default backend: ChromaDB (matches the pre-built challenge dataset spec).
"""

import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional

from src.config import VECTOR_STORE_DIR, CHROMA_COLLECTION, FAISS_INDEX_FILE, TOP_K

logger = logging.getLogger(__name__)


# ── FAISS ───────────────────────────────────────────────────────────────────

class FAISSVectorStore:
    """FAISS flat index with a parallel metadata list."""

    def __init__(self, dimension: int):
        import faiss
        self.dimension = dimension
        self.index     = faiss.IndexFlatIP(dimension)
        self.metadata: List[Dict[str, Any]] = []

    def add(self, embeddings: np.ndarray, metadata_list: List[Dict[str, Any]]) -> None:
        self.index.add(embeddings.astype(np.float32))
        self.metadata.extend(metadata_list)
        logger.info("FAISS: added %d vectors. Total: %d.", len(metadata_list), self.index.ntotal)

    def search(self, query_embedding: np.ndarray, k: int = TOP_K) -> List[Dict[str, Any]]:
        q = query_embedding.astype(np.float32)
        if q.ndim == 1:
            q = q[np.newaxis, :]
        distances, indices = self.index.search(q, k)
        results = []
        for score, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            r = dict(self.metadata[idx])
            r["score"] = float(score)
            results.append(r)
        return results

    def save(self, path: Path = FAISS_INDEX_FILE) -> None:
        import faiss, pickle
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path) + ".index")
        with open(str(path) + ".meta.pkl", "wb") as f:
            pickle.dump(self.metadata, f)
        logger.info("FAISS saved to %s.", path)

    @classmethod
    def load(cls, path: Path = FAISS_INDEX_FILE, dimension: int = 384):
        import faiss, pickle
        path  = Path(path)
        store = cls(dimension)
        store.index    = faiss.read_index(str(path) + ".index")
        with open(str(path) + ".meta.pkl", "rb") as f:
            store.metadata = pickle.load(f)
        logger.info("FAISS loaded from %s. Vectors: %d.", path, store.index.ntotal)
        return store


# ── ChromaDB ────────────────────────────────────────────────────────────────

class ChromaVectorStore:
    """Persistent ChromaDB collection with cosine similarity."""

    def __init__(
        self,
        collection_name: str = CHROMA_COLLECTION,
        persist_dir: Path   = VECTOR_STORE_DIR,
    ):
        import chromadb
        persist_dir = Path(persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)
        self.client     = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ChromaDB '%s' loaded. Documents: %d.",
            collection_name, self.collection.count(),
        )

    def add(
        self,
        embeddings: np.ndarray,
        metadata_list: List[Dict[str, Any]],
        batch_size: int = 500,
    ) -> None:
        n     = len(metadata_list)
        texts = [m.get("text", "") for m in metadata_list]
        ids   = [
            f"{m.get('complaint_id', i)}_{m.get('chunk_index', i)}"
            for i, m in enumerate(metadata_list)
        ]
        safe_meta = [
            {k: (str(v) if v is not None else "") for k, v in m.items() if k != "text"}
            for m in metadata_list
        ]
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            self.collection.add(
                ids=ids[start:end],
                embeddings=embeddings[start:end].tolist(),
                documents=texts[start:end],
                metadatas=safe_meta[start:end],
            )
        logger.info("ChromaDB: added %d docs. Total: %d.", n, self.collection.count())

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = TOP_K,
        filter_dict: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        if query_embedding.ndim == 2:
            query_embedding = query_embedding[0]
        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": k,
            "include": ["documents", "metadatas", "distances"],
        }
        if filter_dict:
            kwargs["where"] = filter_dict
        res = self.collection.query(**kwargs)
        output = []
        for doc, meta, dist in zip(
            res.get("documents", [[]])[0],
            res.get("metadatas", [[]])[0],
            res.get("distances", [[]])[0],
        ):
            item = dict(meta)
            item["text"]  = doc
            item["score"] = float(1 - dist)
            output.append(item)
        return output


# ── Factory ─────────────────────────────────────────────────────────────────

def get_vector_store(backend: str = "chroma", **kwargs):
    """Return a ChromaVectorStore or FAISSVectorStore."""
    if backend == "chroma":
        return ChromaVectorStore(**kwargs)
    elif backend == "faiss":
        dimension = kwargs.pop("dimension", 384)
        return FAISSVectorStore(dimension=dimension)
    raise ValueError(f"Unknown backend '{backend}'. Choose 'chroma' or 'faiss'.")
