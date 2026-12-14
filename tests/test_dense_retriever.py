"""Test module for the dense retriever of the RAG system handling car brochures."""

import copy

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings

from rag_system_car_brochures.ingestion.embedder import FaissIndex, GeminiEmbedder
from rag_system_car_brochures.retrieval.dense_retriever import DenseRetriever

# Each chunk's embedding is a row of the identity matrix, so a chunk's score is the
# query value at the same position. From best to worst, the rows are 2, 0, 3, 1.
QUERY_EMBEDDING = [5 / 9, 2 / 9, 6 / 9, 4 / 9]


class FixedQueryEmbedding(Embeddings):
    """Fake embedding model that returns QUERY_EMBEDDING for every query."""

    def embed_query(self, text: str) -> list[float]:
        return QUERY_EMBEDDING

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("The retriever should only embed queries.")


@pytest.fixture
def faiss_index():
    """Index of four embeddings with known scores against QUERY_EMBEDDING"""
    return FaissIndex.from_embeddings(np.eye(4).tolist())


@pytest.fixture
def embedder():
    """Embedder that needs no API key"""
    return GeminiEmbedder(FixedQueryEmbedding())


@pytest.fixture
def chunk_data():
    """Four chunks keyed by row id, in the format load_chunks_json returns"""
    return {
        i: {"metadata": {"page": i + 1}, "page_content": f"Text of chunk {i}"}
        for i in range(4)
    }


@pytest.fixture
def retriever(faiss_index, embedder, chunk_data):
    """Retriever over the four chunks"""
    return DenseRetriever(faiss_index, embedder, chunk_data)


def test_retrieve_returns_best_chunks_first_with_scores(retriever):
    """Test that the right chunks are returned in order, with their scores"""
    results = retriever.retrieve("How many seats does it have?", k=2)

    assert results == [
        {
            "metadata": {"page": 3},
            "page_content": "Text of chunk 2",
            "chunk_score": pytest.approx(6 / 9),
        },
        {
            "metadata": {"page": 1},
            "page_content": "Text of chunk 0",
            "chunk_score": pytest.approx(5 / 9),
        },
    ]


@pytest.mark.parametrize("k", [1, 4])
def test_retrieve_returns_k_chunks(retriever, k):
    """Test that k sets the number of results, up to every chunk"""
    assert len(retriever.retrieve("How many seats does it have?", k=k)) == k


def test_retrieve_returns_three_chunks_by_default(retriever):
    """Test the default value of k"""
    assert len(retriever.retrieve("How many seats does it have?")) == 3


def test_retrieve_does_not_change_chunk_data(retriever, chunk_data):
    """Test that scores are added to copies, not to the stored chunks"""
    original_chunk_data = copy.deepcopy(chunk_data)

    retriever.retrieve("How many seats does it have?")

    assert chunk_data == original_chunk_data


@pytest.mark.parametrize("k", ["3", 2.5, None])
def test_retrieve_raises_error_when_k_is_not_an_integer(retriever, k):
    """Test that k must be an integer"""
    with pytest.raises(TypeError, match="k must be an integer"):
        retriever.retrieve("How many seats does it have?", k=k)


@pytest.mark.parametrize("k", [0, -1])
def test_retrieve_raises_error_when_k_is_not_positive(retriever, k):
    """Test that k must be at least 1"""
    with pytest.raises(ValueError, match="k must be a positive integer"):
        retriever.retrieve("How many seats does it have?", k=k)


def test_retrieve_raises_error_when_k_exceeds_number_of_chunks(retriever):
    """Test that k cannot be larger than the number of chunks"""
    with pytest.raises(ValueError, match="k cannot be greater than"):
        retriever.retrieve("How many seats does it have?", k=5)


def test_retrieve_raises_error_when_row_has_no_chunk(faiss_index, embedder, chunk_data):
    """Test that a matched row with no chunk raises an error"""
    chunk_data[99] = chunk_data.pop(2)  # Row 2 is the best match
    retriever = DenseRetriever(faiss_index, embedder, chunk_data)

    with pytest.raises(ValueError, match="Chunk index 2 not found"):
        retriever.retrieve("How many seats does it have?")


@pytest.mark.parametrize("number_of_chunks", [3, 5])
def test_init_raises_error_when_chunks_and_index_differ_in_size(
    faiss_index, embedder, number_of_chunks
):
    """Test that too few or too many chunks for the index raises an error"""
    chunk_data = {i: {"page_content": ""} for i in range(number_of_chunks)}

    with pytest.raises(ValueError, match="Number of chunks does not match"):
        DenseRetriever(faiss_index, embedder, chunk_data)
