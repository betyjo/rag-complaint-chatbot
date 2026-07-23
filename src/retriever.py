"""
retriever.py  —  Task 3: Retriever component of the RAG pipeline.

Takes a user query, embeds it, and searches the vector store for the
top-k most semantically similar complaint chunks.

Classes:
    Retriever
"""

import logging
from typing import List, Dict, Any, Optional

from src.config import TOP_K
from src.embeddings import EmbeddingModel
from src.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)


class Retriever:
    """
    Couples an EmbeddingModel with a VectorStore for semantic retrieval.

    Parameters
    ----------
    vector_store    : ChromaVectorStore or FAISSVectorStore instance
    embedding_model : shared EmbeddingModel instance
    top_k           : default number of chunks to retrieve
    """

    def __init__(self, vector_store, embedding_model: EmbeddingModel, top_k: int = TOP_K):
        self.store    = vector_store
        self.embedder = embedding_model
        self.top_k    = top_k

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        filter_dict: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Embed query and return top-k most relevant complaint chunks.

        Parameters
        ----------
        query       : plain-English question from the user
        k           : override the default top_k
        filter_dict : optional metadata filter, e.g. {"product_category": "credit card"}
                      Only supported by ChromaVectorStore.

        Returns
        -------
        List of dicts with keys: text, complaint_id, product_category,
        product, issue, sub_issue, company, state, date_received,
        chunk_index, total_chunks, score
        """
        k = k or self.top_k
        logger.debug("Retrieving top-%d chunks for: %r", k, query)

        query_vec = self.embedder.embed_query(query)

        if isinstance(self.store, ChromaVectorStore) and filter_dict:
            results = self.store.search(query_vec, k=k, filter_dict=filter_dict)
        else:
            results = self.store.search(query_vec, k=k)

        logger.debug("Retrieved %d chunks.", len(results))
        return results

    def format_context(self, results: List[Dict[str, Any]]) -> str:
        """
        Format retrieved chunks into a single context string for the LLM.
        Each chunk is prefixed with source metadata for traceability.
        """
        parts = []
        for i, r in enumerate(results, start=1):
            header = (
                f"[Source {i} | Product: {r.get('product_category', 'N/A')} | "
                f"Issue: {r.get('issue', 'N/A')} | "
                f"Company: {r.get('company', 'N/A')} | "
                f"Date: {r.get('date_received', 'N/A')}]"
            )
            parts.append(f"{header}\n{r.get('text', '')}")
        return "\n\n".join(parts)
