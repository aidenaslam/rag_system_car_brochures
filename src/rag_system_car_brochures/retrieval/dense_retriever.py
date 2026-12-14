"""Dense retriever module for the RAG system handling car brochures."""

from rag_system_car_brochures.ingestion.embedder import FaissIndex, GeminiEmbedder


class DenseRetriever:
    """Retrieves the brochure chunks most similar to a user query.

    Attributes:
        faiss_index: Index holding one embedding per chunk.
        embedder: Embedder used to embed user queries.
        chunk_data: Chunks keyed by their row id in the index.
    """

    def __init__(
        self,
        faiss_index: FaissIndex,
        embedder: GeminiEmbedder,
        chunk_data: dict[int, dict],
    ):
        """Initialize the retriever with an index, an embedder and chunks.

        Args:
            faiss_index: Index holding one embedding per chunk.
            embedder: Embedder used to embed user queries. Must use the same
                model that created the embeddings in the index.
            chunk_data: Chunks keyed by their row id in the index.

        Raises:
            ValueError: If the number of chunks and embeddings differ.
        """
        self.faiss_index = faiss_index
        self.embedder = embedder
        self.chunk_data = chunk_data

        if len(chunk_data) != faiss_index.index.ntotal:
            raise ValueError(
                "Number of chunks does not match the number of embeddings "
                "in the FAISS index."
            )

    def _get_top_k_matches_faiss(
        self, query_embedding: list[float], k: int
    ) -> dict[int, float]:
        """Find the rows of the index most similar to a query embedding.

        Args:
            query_embedding: Embedding of the user query.
            k: Number of matches to return.

        Returns:
            Similarity scores keyed by row id, with the best match first.
        """
        chunk_scores, chunk_indices = self.faiss_index.search(query_embedding, k)
        chunk_scores_dict = {
            int(idx): float(score)
            for idx, score in zip(chunk_indices[0], chunk_scores[0])
        }

        return chunk_scores_dict

    def _add_scores_to_chunk(self, top_chunks_dict: dict[int, float]) -> list[dict]:
        """Look up the matched chunks and add their similarity scores.

        Args:
            top_chunks_dict: Similarity scores keyed by row id.

        Returns:
            Copies of the matched chunks, each with a "chunk_score" key, in the
            same order as top_chunks_dict.

        Raises:
            ValueError: If a row id has no matching chunk.
        """
        best_matched_chunks = []
        for idx, score in top_chunks_dict.items():
            if idx not in self.chunk_data:
                raise ValueError(f"Chunk index {idx} not found in chunk data.")
            best_matched_chunks.append({**self.chunk_data[idx], "chunk_score": score})
        return best_matched_chunks

    def retrieve(self, user_query: str, k: int = 3) -> list[dict]:
        """Retrieve the chunks most similar to a user query.

        Args:
            user_query: Question to find matching chunks for.
            k: Number of chunks to return.

        Returns:
            Copies of the k best chunks, with the best match first. Each has a
            "chunk_score" key holding its similarity to the query.

        Raises:
            TypeError: If k is not an integer.
            ValueError: If k is not positive or exceeds the number of chunks.
        """
        if not isinstance(k, int):
            raise TypeError("k must be an integer.")
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        if k > len(self.chunk_data):
            raise ValueError("k cannot be greater than the number of chunks available.")

        user_query_embedded = self.embedder.embed_query(user_query)
        top_chunks_dict = self._get_top_k_matches_faiss(user_query_embedded, k)
        best_matched_chunks = self._add_scores_to_chunk(top_chunks_dict)

        return best_matched_chunks
