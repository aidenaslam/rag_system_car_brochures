"""Main entry point for the RAG system for car brochures."""

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from rag_system_car_brochures.ingestion import chunker, embedder
from rag_system_car_brochures.ingestion.chunker import DocumentChunker
from rag_system_car_brochures.ingestion.embedder import (
    BM25Index,
    FaissIndex,
    GeminiEmbedder,
)

ROOT = Path(__file__).resolve().parents[2]

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError("GOOGLE_API_KEY is not set")


def run_ingestion(version_num, brochures_to_load):
    """Run the ingestion process for the RAG system."""
    print(f"Running ingestion for version: {version_num}")
    print(f"Brochures to load: {brochures_to_load}")

    output_dir = ROOT / "chunk_data" / f"{version_num}" / f"{brochures_to_load}"
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_df = pd.read_csv(ROOT / "raw_data/manifest.csv")
    print(f"Manifest loaded with {len(manifest_df)} entries")

    print(f"Loading documents for {brochures_to_load}")
    input_dir = ROOT / f"markdown_files/{version_num}"
    documents = chunker.load_docs(brochures_to_load, input_dir)
    print(f"No. of documents loaded: {len(documents)}")

    print("Creating Chunks")
    splitter = chunker.create_markdown_splitter()
    document_chunker = DocumentChunker(splitter, manifest_df)
    chunks = document_chunker.create_chunks(documents)
    embedder.save_chunks_json(chunks, output_dir / f"chunks_{version_num}.json")
    print(f"No. of chunks created: {len(chunks)}")

    print("Embedding Chunks")
    google_embedder = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        task_type="RETRIEVAL_DOCUMENT",
    )
    embedder_instance = GeminiEmbedder(google_embedder)
    embeddings = embedder_instance.embed_chunks(chunks)
    print(f"No. of embeddings created: {len(embeddings)}")

    print("Creating FAISS Index")
    faiss_index = FaissIndex.from_embeddings(embeddings)
    faiss_index.save(output_dir / f"faiss_index_{version_num}.index")

    print("Creating BM25 Index")
    # Implement sparse retriever logic here if needed
    chunks_json = embedder.load_chunks_json(output_dir / f"chunks_{version_num}.json")
    bm25_index = BM25Index.from_chunks(chunks_json)
    bm25_index.save(output_dir / f"bm25_index_{version_num}")

    print("Process completed")


def main(version_num, brochures_to_load):
    """Main entry point for the ingestion process."""
    run_ingestion(version_num, brochures_to_load)


if __name__ == "__main__":
    # Replace with the desired version number
    version_num = "v3"
    # Replace with the desired brochures to load
    brochures_to_load = "byd_atto2dm-i_v3"
    main(version_num, brochures_to_load)
