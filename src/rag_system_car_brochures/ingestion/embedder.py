"""Embedding module for the RAG system handling car brochures."""

import json

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings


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

    def __init__(self, chunks: list[Document], embeddings=None):
        """Initialize the embedder class."""
        self.chunks = chunks
        self.embeddings = embeddings

    @staticmethod
    def prepare_chunk_for_gemini_embedding(
        content: str, title: str | None = None
    ) -> str:
        """Format a chunk's text and title as a Gemini document prompt."""
        if title is None:
            title = "none"
        return f"title: {title} | text: {content}"

    def embed_chunks(self) -> list[np.ndarray]:
        """Embed chunks using Gemini via LangChain."""
        for chunk in self.chunks:
            title_for_model = (
                f"{chunk.metadata['car_manufacturer']} {chunk.metadata['car_model']}"
            )
            text_to_embed_prefix = self.prepare_chunk_for_gemini_embedding(
                chunk.page_content, title=title_for_model
            )
            chunk.page_content = text_to_embed_prefix

        if self.embeddings is None:
            self.embeddings = GoogleGenerativeAIEmbeddings(
                model="gemini-embedding-001",
                task_type="RETRIEVAL_DOCUMENT",
            )

        all_embeddings = self.embeddings.embed_documents(
            [chunk.page_content for chunk in self.chunks]
        )

        return all_embeddings

    @staticmethod
    def check_normal_embeddings_langchain(
        embeddings: list[np.ndarray], tolerance: float = 0.02
    ) -> None:
        """Raise an error if any embedding is not normalised."""
        for embedding in embeddings:
            vector = np.asarray(embedding, dtype=np.float32)
            norm = np.linalg.norm(vector)
            if not np.isclose(norm, 1.0, atol=tolerance):
                raise ValueError(
                    f"Embedding {embedding} is not normalised. L2 norm: {norm:.6f}"
                )


class FaissIndex:
    """FAISS inner-product index over chunk embeddings."""

    def __init__(self, index: faiss.Index, embeddings: list[np.ndarray] | None = None):
        """Initialize the FAISS index class."""
        self.index = index
        self.embeddings = embeddings  # may be None if loaded from disk

    @classmethod
    def from_embeddings(cls, embeddings: list[np.ndarray]) -> "FaissIndex":
        """Build a new index from embeddings."""
        embeddings_array = cls.format_embeddings(embeddings)
        index = faiss.IndexFlatIP(embeddings_array.shape[1])
        index.add(embeddings_array)
        return cls(index, embeddings_array)

    @classmethod
    def from_file(cls, file_path: str) -> "FaissIndex":
        """Load an existing index from disk — no embeddings required."""
        index = faiss.read_index(file_path)
        print(f"FAISS index loaded from {file_path}")
        return cls(index)

    @staticmethod
    def format_embeddings(embeddings: list[np.ndarray]) -> np.ndarray:
        """Format embeddings as a float32 numpy array."""
        return np.array([embedding for embedding in embeddings], dtype="float32")

    def add_embeddings_to_index(self, new_embeddings: list[np.ndarray]) -> None:
        """Add embeddings to the existing FAISS index."""
        embeddings_array = self.format_embeddings(new_embeddings)
        self.index.add(embeddings_array)
        if self.embeddings is None:
            self.embeddings = embeddings_array
        else:
            self.embeddings = np.vstack([self.embeddings, embeddings_array])

    def save_index(self, file_path: str) -> None:
        """Save the FAISS index to the specified file path."""
        faiss.write_index(self.index, str(file_path))
