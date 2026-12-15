"""Test module for the hybrid retriever of the RAG system handling car brochures."""

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings

from rag_system_car_brochures.ingestion.embedder import (
    BM25Index,
    FaissIndex,
    GeminiEmbedder,
)
from rag_system_car_brochures.retrieval.dense_retriever import DenseRetriever
from rag_system_car_brochures.retrieval.hybrid_retriever import HybridRetriever
from rag_system_car_brochures.retrieval.sparse_retriever import BM25Retriever


class FixedQueryEmbedding(Embeddings):
    """Fake embedding model that returns the same vector for every query."""

    def embed_query(self, text: str) -> list[float]:
        return [5 / 9, 2 / 9, 6 / 9, 4 / 9]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("The retriever should only embed queries.")


@pytest.fixture
def chunk_data():
    """Four chunks keyed by row id. Only chunk 0 mentions privacy glass"""
    texts = [
        "Privacy glass is fitted to the rear windows.",
        "The boot holds 450 litres of luggage.",
        "Heated front seats and a heated steering wheel.",
        "Five doors with fabric trim.",
    ]
    return {
        i: {"metadata": {"chunk_id": f"chunk_{i}"}, "page_content": text}
        for i, text in enumerate(texts)
    }


@pytest.fixture
def retriever(chunk_data):
    """Hybrid retriever that takes two chunks from each retriever"""
    # Dense search always ranks chunk 2 first and chunk 0 second
    dense_retriever = DenseRetriever(
        FaissIndex.from_embeddings(np.eye(4).tolist()),
        GeminiEmbedder(FixedQueryEmbedding()),
        chunk_data,
    )
    bm25_retriever = BM25Retriever(BM25Index.from_chunks(chunk_data), chunk_data)
    return HybridRetriever(dense_retriever, bm25_retriever, k_per_retriever=2)


def test_retrieve_ranks_chunk_found_by_both_retrievers_first(retriever, chunk_data):
    """Test that a chunk found twice is moved to the top and returned once"""
    results = retriever.retrieve("privacy glass", k=4)

    assert results == [chunk_data[0], chunk_data[2]]


def test_retrieve_returns_at_most_k_chunks(retriever, chunk_data):
    """Test that only the best k of the combined chunks are returned"""
    assert retriever.retrieve("privacy glass", k=1) == [chunk_data[0]]


def test_retrieve_uses_dense_results_when_no_keywords_match(retriever, chunk_data):
    """Test that a query with no BM25 matches still returns the dense results"""
    results = retriever.retrieve("sunroof", k=4)

    assert results == [chunk_data[2], chunk_data[0]]
