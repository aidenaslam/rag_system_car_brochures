"""Hybrid retriever module for the RAG system handling car brochures."""

from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from rag_system_car_brochures.retrieval.dense_retriever import DenseRetriever
from rag_system_car_brochures.retrieval.sparse_retriever import BM25Retriever


class BM25RetrieverWrapper(BaseRetriever):
    """Sparse (keyword) retriever that wraps BM25Retriever as a LangChain retriever.

    Acts as an adapter so the BM25 search can be used anywhere LangChain
    expects a retriever, e.g. as one of the retrievers in an EnsembleRetriever.

    Attributes:
        index: BM25 retriever to search with.
        k: Number of top-scoring chunks to return per query.
    """

    index: BM25Retriever
    k: int = 5

    def _get_relevant_documents(
        self,
        query: str,
    ) -> list[Document]:
        """Return the top k chunks for a query, ranked by BM25 score."""
        top_k_chunks = self.index.retrieve(query, self.k)

        # Convert to Langchain Document format
        top_k_chunks_docs = [
            Document(page_content=doc["page_content"], metadata=doc["metadata"])
            for doc in top_k_chunks
        ]

        return top_k_chunks_docs


class DenseRetrieverWrapper(BaseRetriever):
    """Dense (semantic) retriever that wraps DenseRetriever as a LangChain retriever.

    Acts as an adapter so the embedding search can be used anywhere LangChain
    expects a retriever, e.g. as one of the retrievers in an EnsembleRetriever.

    Attributes:
        index: Dense retriever to search with.
        k: Number of most similar chunks to return per query.
    """

    index: DenseRetriever
    k: int = 5

    def _get_relevant_documents(
        self,
        query: str,
    ) -> list[Document]:
        """Return the top k chunks for a query, ranked by embedding similarity."""
        top_k_chunks = self.index.retrieve(query, self.k)

        # Convert to Langchain Document format
        top_k_chunks_docs = [
            Document(page_content=doc["page_content"], metadata=doc["metadata"])
            for doc in top_k_chunks
        ]

        return top_k_chunks_docs


class HybridRetriever:
    """Retrieves chunks by combining dense and BM25 results with rank fusion.

    Attributes:
        ensemble_retriever: LangChain retriever that fuses the two rankings.
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        k_per_retriever: int = 5,
    ):
        """Initialize the retriever with the two retrievers to combine.

        Args:
            dense_retriever: Retriever that searches by meaning.
            bm25_retriever: Retriever that searches by keyword.
            k_per_retriever: Number of chunks to take from each retriever.
        """
        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[
                DenseRetrieverWrapper(index=dense_retriever, k=k_per_retriever),
                BM25RetrieverWrapper(index=bm25_retriever, k=k_per_retriever),
            ],
            weights=[0.5, 0.5],
            c=60,
            id_key="chunk_id",
        )

    def retrieve(self, user_query: str, k: int = 3) -> list[dict]:
        """Retrieve the chunks ranked highest across both retrievers.

        Args:
            user_query: Question to find matching chunks for.
            k: Maximum number of chunks to return.

        Returns:
            Up to k chunks, with the best match first. They have no "chunk_score"
            key, because LangChain does not return the fused scores.
        """
        documents = self.ensemble_retriever.invoke(user_query)
        return [
            {"metadata": doc.metadata, "page_content": doc.page_content}
            for doc in documents[:k]
        ]
