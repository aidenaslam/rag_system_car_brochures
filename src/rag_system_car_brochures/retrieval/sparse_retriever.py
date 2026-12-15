"""Sparse retriever module for the RAG system handling car brochures."""

from rag_system_car_brochures.ingestion.embedder import BM25Index


class BM25Retriever:
    """Retrieves the brochure chunks that best match a query's keywords."""

    def __init__(self, bm25_index: BM25Index, chunk_data: dict[int, dict]):
        """Initialize the retriever with an index and its chunks."""
        self.bm25_index = bm25_index
        self.chunk_data = chunk_data

    def retrieve(self, user_query: str, k: int = 3) -> list[dict]:
        """Retrieve up to k chunks, with the best match first."""
        results = self.bm25_index.search(user_query, k)
        return [
            {**self.chunk_data[row_id], "chunk_score": score}
            for row_id, score in results.items()
        ]
