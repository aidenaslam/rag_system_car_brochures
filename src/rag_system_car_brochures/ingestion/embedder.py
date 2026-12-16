"""Embedding module for the RAG system handling car brochures."""

import json
from pathlib import Path

import bm25s
import faiss
import numpy as np
import Stemmer
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def load_chunks_json(path):
    """Load saved chunks from JSON, keyed by their integer position."""
    with open(f"{path}", "r", encoding="utf-8") as file:
        chunk_data_json = json.load(file)

    chunk_data_json = {int(key): value for key, value in chunk_data_json.items()}
    return chunk_data_json


def save_chunks_json(document_chunks, output_path):
    """Save chunked documents to JSON."""
    chunks_json = {}
    for i, chunk in enumerate(document_chunks):
        chunks_json[i] = {
            "metadata": chunk.metadata,
            "page_content": chunk.page_content,
        }
    # output_path = Path(output_dir, "chunk_data.json")
    if output_path.exists():
        print(f"File {output_path} already exists.")
        return
    output_path.write_text(
        json.dumps(chunks_json, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )


class GeminiEmbedder:
    """Embedder class for Gemini embeddings."""

    def __init__(self, embedder_model: Embeddings):
        """Initialize the embedder class."""
        self.embedder_model = embedder_model

    @staticmethod
    def prepare_query_for_gemini_embedding(query: str) -> str:
        """Format a user query as a Gemini retrieval query."""
        return f"task: question answering | query: {query}"

    def embed_query(self, query: str) -> list[float]:
        """Embed a user query using Gemini via LangChain."""
        query_formatted = self.prepare_query_for_gemini_embedding(query)
        embedding = self.embedder_model.embed_query(query_formatted)
        self.check_normal_embeddings_langchain([embedding])
        return embedding

    def embed_chunks(self, chunks: list[Document]) -> list[list[float]]:
        """Embed chunks using Gemini via LangChain."""
        all_embeddings = self.embedder_model.embed_documents(
            [chunk.page_content for chunk in chunks]
        )

        self.check_normal_embeddings_langchain(all_embeddings)

        return all_embeddings

    @staticmethod
    def check_normal_embeddings_langchain(
        embeddings: list[list[float]], tolerance: float = 0.02
    ) -> None:
        """Raise an error if any embedding is not normalised."""
        for i, embedding in enumerate(embeddings):
            vector = np.asarray(embedding, dtype=np.float32)
            norm = np.linalg.norm(vector)
            if not np.isclose(norm, 1.0, atol=tolerance):
                raise ValueError(
                    f"Embedding {i} is not normalised. L2 norm: {norm:.6f}"
                )


class FaissIndex:
    """FAISS inner-product index over chunk embeddings."""

    def __init__(self, index: faiss.Index):
        """Initialize the FAISS index class."""
        self.index = index

    @classmethod
    def from_embeddings(cls, embeddings: list[list[float]]) -> "FaissIndex":
        """Build a new index from embeddings."""
        if not len(embeddings):
            raise ValueError("Embeddings list is empty.")
        embeddings_array = cls.format_embeddings(embeddings)
        index = faiss.IndexFlatIP(embeddings_array.shape[1])
        index.add(embeddings_array)
        return cls(index)

    @classmethod
    def from_file(cls, file_path: str | Path) -> "FaissIndex":
        """Load an existing index from disk — no embeddings required."""
        index = faiss.read_index(str(file_path))
        print(f"FAISS index loaded from {file_path}")
        return cls(index)

    @staticmethod
    def format_embeddings(embeddings: list[list[float]]) -> np.ndarray:
        """Format embeddings as a float32 numpy array."""
        return np.asarray(embeddings, dtype="float32")

    def add_embeddings(self, new_embeddings: list[list[float]]) -> None:
        """Add embeddings to the existing FAISS index."""
        if not len(new_embeddings):
            raise ValueError("No new embeddings provided.")
        embeddings_array = self.format_embeddings(new_embeddings)
        self.index.add(embeddings_array)

    def save(self, file_path: str | Path) -> None:
        """Save the FAISS index to the specified file path."""
        if Path(file_path).exists():
            print(f"Index at {file_path} exists.")
            return
        faiss.write_index(self.index, str(file_path))

    def search(
        self, query_embeddings: list[float], k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search the FAISS index for the top k matches for the given query embeddings."""
        query_embeddings = self.format_embeddings([query_embeddings])
        return self.index.search(query_embeddings, k)


class BM25Index:
    """BM25 keyword index over the text of brochure chunks.

    Attributes:
        index: The bm25s index, holding one row per chunk.
    """

    def __init__(self, index: bm25s.BM25):
        """Initialize the BM25 index class.

        Args:
            index: A bm25s index that has already been built or loaded.
        """
        self.index = index

    @classmethod
    def from_chunks(cls, document_chunks: dict[int, dict]) -> "BM25Index":
        """Build a new index from document chunks.

        Args:
            document_chunks: Chunks keyed by position, as returned by
                load_chunks_json. Each needs a "page_content" key.

        Returns:
            An index whose row ids match the keys of document_chunks.

        Raises:
            ValueError: If document_chunks is empty.
        """
        if not document_chunks:
            raise ValueError("No document chunks provided.")
        index = cls._index_chunks(document_chunks)
        return cls(index)

    @classmethod
    def from_file(cls, file_path: str | Path) -> "BM25Index":
        """Load an existing index from disk.

        Args:
            file_path: Folder the index was saved in.

        Returns:
            The loaded index.
        """
        # With the corpus loaded, bm25s would return chunks instead of row ids
        index = bm25s.BM25.load(str(file_path), load_corpus=False)
        return cls(index)

    @staticmethod
    def _get_corpus(document_chunks: dict[int, dict]) -> list[str]:
        """Extract the text of each chunk.

        Args:
            document_chunks: Chunks keyed by position.

        Returns:
            The text of each chunk, in the same order as document_chunks.
        """
        return [chunk["page_content"] for chunk in document_chunks.values()]

    @staticmethod
    def _index_chunks(document_chunks: dict[int, dict]) -> bm25s.BM25:
        """Tokenize the chunks and index them with BM25.

        Args:
            document_chunks: Chunks keyed by position.

        Returns:
            The bm25s index, holding one row per chunk.
        """
        corpus = BM25Index._get_corpus(document_chunks)
        corpus_tokens = BM25Index.tokenize_text(corpus)

        index = bm25s.BM25(method="lucene", b=0.75, k1=1.5)
        index.index(corpus_tokens)
        return index

    @staticmethod
    def tokenize_text(text: str | list[str]) -> bm25s.tokenization.Tokenized:
        """Split text into lowercase, stemmed tokens without stop words.

        Chunks and queries must both use this method so that their tokens match.

        Args:
            text: A single text, or a list of texts.

        Returns:
            The token ids of each text and the vocabulary they refer to.
        """
        stemmer = Stemmer.Stemmer("english")
        return bm25s.tokenize(text, stopwords="en", stemmer=stemmer)

    def search(self, query: str, k: int) -> dict[int, float]:
        """Search the index for the chunks that best match a query.

        Chunks that share no words with the query score 0 and are left out, so
        fewer than k results can be returned.

        Args:
            query: Text to search for.
            k: Maximum number of results to return.

        Returns:
            BM25 scores keyed by row id, with the best match first.

        Raises:
            ValueError: If k is negative or exceeds the number of chunks.
        """
        query_tokens = BM25Index.tokenize_text(query)
        chunk_indices, chunk_scores = self.index.retrieve(query_tokens, k=k)
        chunk_scores_dict = {
            int(idx): float(score)
            for idx, score in zip(chunk_indices[0], chunk_scores[0])
            if score > 0
        }
        return chunk_scores_dict

    def save(self, file_path: str | Path) -> None:
        """Save the index to disk, without the chunk text.

        Args:
            file_path: Folder to save the index in. Created if it does not exist.
        """
        if Path(file_path).exists():
            print(f"Index at {file_path} exists.")
            return
        self.index.save(str(file_path))
