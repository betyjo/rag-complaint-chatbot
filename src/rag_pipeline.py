"""
rag_pipeline.py  —  Task 3: End-to-end RAG pipeline.

Ties together EmbeddingModel, Retriever, and Generator into one
RAGPipeline class used by both the evaluation scripts and the UI.

Classes:
    RAGPipeline
"""

import logging
from typing import Optional, Dict, Any, List

from src.config import TOP_K, VECTOR_STORE_DIR, CHROMA_COLLECTION
from src.embeddings import EmbeddingModel
from src.retriever import Retriever
from src.generator import Generator
from src.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Full retrieval-augmented generation pipeline.

    Usage
    -----
    >>> pipeline = RAGPipeline()
    >>> result = pipeline.query("Why are customers complaining about credit cards?")
    >>> print(result["answer"])
    >>> for src in result["sources"]:
    ...     print(src["score"], src["text"][:80])
    """

    def __init__(
        self,
        vector_store=None,
        embedding_model: Optional[EmbeddingModel] = None,
        generator: Optional[Generator] = None,
        top_k: int = TOP_K,
    ):
        logger.info("Initialising RAG pipeline …")

        self.embedder = embedding_model or EmbeddingModel()

        if vector_store is None:
            logger.info("Loading ChromaDB from %s …", VECTOR_STORE_DIR)
            vector_store = ChromaVectorStore(
                collection_name=CHROMA_COLLECTION,
                persist_dir=VECTOR_STORE_DIR,
            )

        self.retriever = Retriever(
            vector_store=vector_store,
            embedding_model=self.embedder,
            top_k=top_k,
        )
        self.generator = generator or Generator()
        logger.info("RAG pipeline ready.")

    def query(
        self,
        question: str,
        k: Optional[int] = None,
        product_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run the full RAG pipeline for a single question.

        Parameters
        ----------
        question       : user's plain-English question
        k              : number of chunks to retrieve (overrides TOP_K)
        product_filter : restrict retrieval to one product category,
                         e.g. "credit card"

        Returns
        -------
        dict with keys:
            "answer"  : str   — LLM-generated answer
            "sources" : list  — retrieved chunks with metadata + scores
            "context" : str   — formatted context sent to the LLM
        """
        if not question or not question.strip():
            return {"answer": "Please enter a question.", "sources": [], "context": ""}

        logger.info("Query: %r | filter: %r", question, product_filter)

        filter_dict = {"product_category": product_filter.lower()} if product_filter else None

        results = self.retriever.retrieve(question, k=k, filter_dict=filter_dict)

        if not results:
            return {
                "answer": (
                    "I couldn't find any relevant complaints for your question. "
                    "Try rephrasing or selecting a different product filter."
                ),
                "sources": [],
                "context": "",
            }

        context = self.retriever.format_context(results)
        answer  = self.generator.generate(question=question, context=context)

        return {"answer": answer, "sources": results, "context": context}

    def batch_query(self, questions: List[str], **kwargs) -> List[Dict[str, Any]]:
        """Run multiple questions through the pipeline."""
        return [self.query(q, **kwargs) for q in questions]
