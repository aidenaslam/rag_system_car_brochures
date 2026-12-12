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


# def prepare_chunk_for_gemini_embedding(content, title=None):
#     if title is None:
#         title = "none"
#     return f"title: {title} | text: {content}"


# def embed_chunk_gemini_langchain(document_chunks, embeddings=None):
#     """
#     """
#     for chunk in document_chunks:
#         title_for_model = f"{chunk.metadata["car_manufacturer"]} {chunk.metadata["car_model"]}"
#         text_to_embed_prefix = prepare_chunk_for_gemini_embedding(
#             chunk.page_content,
#             title=title_for_model
#         )
#         chunk.page_content = text_to_embed_prefix

#     if embeddings is None:
#         embeddings = GoogleGenerativeAIEmbeddings(
#             model="gemini-embedding-001",
#             task_type="RETRIEVAL_DOCUMENT",
#         )

#     all_embeddings = embeddings.embed_documents(
#         [chunk.page_content for chunk in document_chunks]
#     )

#     return document_chunks, all_embeddings


# def check_normal_embeddings_langchain(all_embeddings, tolerance=0.02):
#     """
#     """
#     # Check embeddings are normalised
#     for embedding in all_embeddings:
#         vector = np.asarray(embedding, dtype=np.float32)
#         norm = np.linalg.norm(vector)
#         if not np.isclose(norm, 1.0, atol=tolerance):
#             raise ValueError(
#                 f"Embedding {embedding} is not normalised. L2 norm: {norm:.6f}"
#             )


# def create_faiss_index(all_embeddings):
#     """
#     """
#     # Add embeddings to float32 np array (FAISS uses float32 not float64 python default)
#     embeddings_array = np.array(
#         [embedding for embedding in all_embeddings], dtype="float32"
#     )

#     # Create the Flat IP Index (IP is inner product, which is dot product)
#     embedding_dim = embeddings_array.shape[1]
#     index = faiss.IndexFlatIP(embedding_dim)

#     # Add embeddings to the index
#     index.add(embeddings_array)

#     # Check size of index
#     print(f"Index Size: {index.ntotal}")

#     # Check it is trained (as we are using Flat i.e. exact search there is no training happening)
#     print(f"Train Status: {index.is_trained}")

#     return index


# def chunk_embed_docs(manifest_df, version_num, brochures_to_load="all"):
#     """
#     brochures_to_load:
#     - all: runs process for every brochure in markdown files dir
#     - otherwise use name of brochure_id to run for single brochure
#     """
#     print(f"Loading documents for {brochures_to_load}")
#     input_dir = f"markdown_files/{version_num}"
#     documents = chunker.load_docs(brochures_to_load, input_dir)
#     print(f"No. of documents loaded: {len(documents)}")

#     print("Creating Chunks")
#     # Define markdown splitter
#     splitter = chunker.split_documents_markdown()

#     # Create Chunks
#     document_chunks = chunker.create_chunks(documents, splitter, manifest_df)
#     total_chunks = len(document_chunks)
#     print(f"Total Chunks created: {total_chunks}")

#     # Embed Chunks
#     print(f"Embedding {total_chunks} Chunks")
#     document_chunks_for_embed, all_embeddings = embed_chunk_gemini_langchain(
#         document_chunks
#         )

#     # Save chunks to json file
#     print("Writing chunks to json")
#     output_dir = Path(f"chunk_data/{version_num}/{brochures_to_load}")
#     chunker.save_chunks_json(document_chunks_for_embed, output_dir)

#     # Store embeddings into FAISS Index
#     print("Create FAISS index and add embeddings")
#     # Check embeddings are normalised
#     check_normal_embeddings_langchain(all_embeddings, tolerance=0.01)

#     # Create FAISS Index and add embeddings
#     faiss_index = create_faiss_index(all_embeddings)

#     # Save index
#     faiss.write_index(
#         faiss_index, f"chunk_data/{version_num}/{brochures_to_load}/index.faiss"
#     )

#     print("Process completed")

#     return True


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

    def embed_chunk_gemini_langchain(self) -> list[np.ndarray]:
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
