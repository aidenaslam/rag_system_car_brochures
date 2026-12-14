"""Embedding module for the RAG system handling car brochures."""

import json

import faiss
import numpy as np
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
    output_path.write_text(
        json.dumps(chunks_json, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )


class GeminiEmbedder:
    """Embedder class for Gemini embeddings."""

    def __init__(self, embeddings: Embeddings):
        """Initialize the embedder class."""
        self.embeddings = embeddings

    @staticmethod
    def prepare_chunk_for_gemini_embedding(
        content: str, title: str | None = None
    ) -> str:
        """Format a chunk's text and title as a Gemini document prompt."""
        if content.startswith("title:"):
            return content
        if title is None:
            title = "none"
        return f"title: {title} | text: {content}"

    def embed_chunks(self, chunks: list[Document]) -> list[list[float]]:
        """Embed chunks using Gemini via LangChain."""
        for chunk in chunks:
            title_for_model = (
                f"{chunk.metadata['car_manufacturer']} {chunk.metadata['car_model']}"
            )
            text_to_embed_prefix = self.prepare_chunk_for_gemini_embedding(
                chunk.page_content, title=title_for_model
            )
            chunk.page_content = text_to_embed_prefix

        all_embeddings = self.embeddings.embed_documents(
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
    def from_file(cls, file_path: str) -> "FaissIndex":
        """Load an existing index from disk — no embeddings required."""
        index = faiss.read_index(cls._format_file_path(file_path))
        print(f"FAISS index loaded from {file_path}")
        return cls(index)

    @staticmethod
    def _format_file_path(file_path: str) -> str:
        """Ensure the file path is a string."""
        return str(file_path)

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

    def save(self, file_path: str) -> None:
        """Save the FAISS index to the specified file path."""
        faiss.write_index(self.index, self._format_file_path(file_path))
