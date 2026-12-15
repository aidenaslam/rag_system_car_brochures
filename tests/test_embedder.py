"""Test module for the embedding functionality of the RAG system handling car brochures."""

import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag_system_car_brochures.ingestion import embedder
from rag_system_car_brochures.ingestion.embedder import (
    BM25Index,
    FaissIndex,
    GeminiEmbedder,
)


class NormalisedFakeEmbedding(DeterministicFakeEmbedding):
    """Fake embedding model that returns unit-length vectors, like Gemini."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed texts as deterministic vectors with an L2 norm of 1."""
        vectors = np.asarray(super().embed_documents(texts))
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return (vectors / norms).tolist()

    def embed_query(self, text: str) -> list[float]:
        """Embed text as a deterministic vector with an L2 norm of 1."""
        return self.embed_documents([text])[0]


@pytest.fixture
def sample_chunk():
    """Two chunks — enough to test multi-item ordering on a flat index."""
    data = [
        {
            "metadata": {
                "header_1": "Vehicle Overview",
                "car_manufacturer": "Toyota",
                "car_model": "Corolla",
                "brochure_id": "toyota_corolla_1",
                "version": 1,
                "page": 1,
                "chunk_index": 0,
                "chunk_id": "toyota_corolla_1_p001_c000",
            },
            "page_content": "title: Toyota Corolla | text: Vehicle Overview \n\n The car has a total weight of 1500kg",
        },
        {
            "metadata": {
                "header_1": "Vehicle Overview",
                "car_manufacturer": "Honda",
                "car_model": "Civic",
                "brochure_id": "honda_civic_1",
                "version": 2,
                "page": 2,
                "chunk_index": 1,
                "chunk_id": "honda_civic_1_p002_c001",
            },
            "page_content": "title: Honda Civic | text: Vehicle Overview \n\n The car has a total weight of 2000kg",
        },
    ]
    return [Document(**chunk) for chunk in data]


def test_embed_chunks(sample_chunk):
    """Test using a deterministic fake embedding for gemini embedder"""
    embedder_instance = GeminiEmbedder(
        embedder_model=NormalisedFakeEmbedding(size=3072)
    )
    all_embeddings = embedder_instance.embed_chunks(sample_chunk)

    assert len(all_embeddings) == 2
    assert len(all_embeddings[0]) == 3072
    assert len(all_embeddings[1]) == 3072


def test_embed_chunks_raises_error_when_not_normalised(sample_chunk):
    """Test that embed_chunks rejects embeddings that are not normalised"""
    embedder_instance = GeminiEmbedder(
        embedder_model=DeterministicFakeEmbedding(size=3072)
    )

    with pytest.raises(ValueError, match="not normalised"):
        embedder_instance.embed_chunks(sample_chunk)


def test_embed_query_embeds_query_with_prefix():
    """Test that the query is embedded with Gemini's question answering prefix"""
    model = NormalisedFakeEmbedding(size=3072)
    query = "How many seats does it have?"

    result = GeminiEmbedder(embedder_model=model).embed_query(query)

    assert result == model.embed_query(f"task: question answering | query: {query}")


def test_embed_query_raises_error_when_not_normalised():
    """Test that embed_query rejects an embedding that is not normalised"""
    embedder_instance = GeminiEmbedder(
        embedder_model=DeterministicFakeEmbedding(size=3072)
    )

    with pytest.raises(ValueError, match="not normalised"):
        embedder_instance.embed_query("How many seats does it have?")


def test_check_normal_embeddings_langchain():
    """Test to check normal embeddings do not raise an error"""
    one_hot = np.zeros(3072)
    one_hot[0] = 1.0
    embedder_instance = GeminiEmbedder(
        embedder_model=DeterministicFakeEmbedding(size=3072)
    )
    embedder_instance.check_normal_embeddings_langchain([one_hot])


def test_check_normal_embeddings_langchain_raises_error():
    """Test that fake embeddings are not normal"""
    embedder_instance = GeminiEmbedder(
        embedder_model=DeterministicFakeEmbedding(size=3072)
    )

    with pytest.raises(ValueError, match="Embedding"):
        embedder_instance.check_normal_embeddings_langchain([np.zeros(3072)])


def test_format_embeddings():
    """Test that embeddings are correctly formatted as float32 numpy array"""
    embeddings = [np.random.rand(3072), np.random.rand(3072)]
    formatted = FaissIndex.format_embeddings(embeddings)
    assert isinstance(formatted, np.ndarray)
    assert formatted.dtype == np.float32
    assert formatted.shape == (2, 3072)


def test_faiss_index_from_embeddings_has_correct_count():
    """Test that the FAISS index created from embeddings has the correct number of vectors"""
    embeddings = np.random.rand(2, 3072)
    faiss_index = FaissIndex.from_embeddings(embeddings)
    assert faiss_index.index.ntotal == 2


def test_from_embeddings_raises_error_when_no_new_embeddings():
    """Test that creating index from no embeddings raises an error"""
    with pytest.raises(ValueError, match="Embeddings list is empty."):
        FaissIndex.from_embeddings([])


def test_add_embeddings_raises_error_when_no_new_embeddings_langchain():
    """Test that adding no new embeddings raises an error for the FAISS index"""
    embeddings = np.random.rand(2, 3072)
    faiss_index = FaissIndex.from_embeddings(embeddings)

    with pytest.raises(ValueError, match="No new embeddings provided."):
        faiss_index.add_embeddings([])


def test_faiss_index_from_file(tmp_path):
    """Test that a FAISS index can be saved to and loaded from a file correctly"""
    embeddings = np.random.rand(2, 3072)
    faiss_index = FaissIndex.from_embeddings(embeddings)
    index_file = tmp_path / "index.faiss"
    faiss_index.save(index_file)
    loaded_index = FaissIndex.from_file(index_file)
    assert loaded_index.index.ntotal == faiss_index.index.ntotal


def test_add_embeddings_from_embeddings_increases_count():
    """Test adding embeddings to a FAISS index that already has embeddings"""
    embeddings = np.random.rand(2, 3072)
    faiss_index = FaissIndex.from_embeddings(embeddings)
    new_embeddings = np.random.rand(3, 3072)
    faiss_index.add_embeddings(new_embeddings)
    assert faiss_index.index.ntotal == 5


def test_add_embeddings_from_file_increases_count(tmp_path):
    """Test adding embeddings to a FAISS index loaded from a file increases the total count"""
    embeddings = np.random.rand(2, 3072)
    faiss_index = FaissIndex.from_embeddings(embeddings)
    index_file = tmp_path / "index.faiss"
    faiss_index.save(index_file)
    loaded_index = FaissIndex.from_file(index_file)
    new_embeddings = np.random.rand(3, 3072)
    loaded_index.add_embeddings(new_embeddings)
    assert loaded_index.index.ntotal == 5


def test_query_returns_itself_as_top_match():
    """Test that querying with a vector already in the index returns that same vector as the top match"""
    embeddings = np.random.rand(2, 3072)
    faiss_index = FaissIndex.from_embeddings(embeddings)
    query_vector = np.asarray([embeddings[0]], dtype=np.float32)
    _, indices = faiss_index.index.search(query_vector, k=1)
    assert indices[0][0] == 0


def test_save_chunks_json(tmp_path, sample_chunk):
    """Test that chunks are correctly saved to a JSON file"""
    embedder_instance = embedder.GeminiEmbedder(
        embedder_model=NormalisedFakeEmbedding(size=3072)
    )
    _ = embedder_instance.embed_chunks(sample_chunk)

    output_dir = tmp_path
    embedder.save_chunks_json(sample_chunk, output_dir / "chunk_data.json")
    output_file = output_dir / "chunk_data.json"
    assert output_file.exists()


def test_load_chunks_json(tmp_path, sample_chunk):
    """Test that chunks are correctly loaded from a JSON file"""
    embedder_instance = embedder.GeminiEmbedder(
        embedder_model=NormalisedFakeEmbedding(size=3072)
    )
    _ = embedder_instance.embed_chunks(sample_chunk)
    output_dir = tmp_path / "chunk_data.json"
    embedder.save_chunks_json(sample_chunk, output_dir)
    result = embedder.load_chunks_json(output_dir)

    assert len(result) == 2
    assert result[0]["metadata"]["car_manufacturer"] == "Toyota"
    assert result[0]["page_content"].startswith("title: Toyota Corolla | text:")
    assert result[1]["metadata"]["car_manufacturer"] == "Honda"
    assert result[1]["page_content"].startswith("title: Honda Civic | text:")


@pytest.fixture
def bm25_chunks():
    """Four chunks keyed by position, in the format load_chunks_json returns"""
    texts = [
        "The boot holds 450 litres of luggage.",
        "Privacy glass is fitted to the rear windows.",
        "Heated front seats and a heated steering wheel.",
        "Five seats with fabric trim.",
    ]
    return {
        i: {"metadata": {"page": i + 1}, "page_content": text}
        for i, text in enumerate(texts)
    }


def test_bm25_search_returns_best_match_first(bm25_chunks):
    """Test that the chunk matching more of the query is ranked higher"""
    results = BM25Index.from_chunks(bm25_chunks).search("heated seats", k=2)

    assert list(results) == [2, 3]  # Chunk 3 only matches "seats"
    assert results[2] > results[3]


def test_bm25_search_row_ids_match_saved_chunks(tmp_path, bm25_chunks):
    """Test that a result can be looked up in the saved chunks JSON"""
    chunks_path = tmp_path / "chunks.json"
    documents = [Document(**chunk) for chunk in bm25_chunks.values()]
    embedder.save_chunks_json(documents, chunks_path)
    chunks_json = embedder.load_chunks_json(chunks_path)

    results = BM25Index.from_chunks(chunks_json).search("privacy glass", k=1)

    best_match = next(iter(results))
    assert chunks_json[best_match]["metadata"]["page"] == 2


def test_bm25_search_gives_same_results_after_save_and_load(tmp_path, bm25_chunks):
    """Test that an index loaded from disk can be searched like the original"""
    bm25_index = BM25Index.from_chunks(bm25_chunks)
    bm25_index.save(tmp_path / "bm25_index")
    loaded_index = BM25Index.from_file(tmp_path / "bm25_index")

    results = loaded_index.search("heated seats", k=4)

    assert results  # Two empty results would also be equal
    assert results == bm25_index.search("heated seats", k=4)


@pytest.mark.parametrize("query", ["PRIVACY", "window"])
def test_bm25_search_ignores_case_and_word_endings(bm25_chunks, query):
    """Test that "PRIVACY" matches "Privacy" and "window" matches "windows" """
    results = BM25Index.from_chunks(bm25_chunks).search(query, k=1)

    assert list(results) == [1]


@pytest.mark.parametrize(
    ("query", "expected_rows"), [("privacy glass", [1]), ("sunroof", [])]
)
def test_bm25_search_leaves_out_chunks_that_do_not_match(
    bm25_chunks, query, expected_rows
):
    """Test that chunks scoring 0 are dropped, even if fewer than k are left"""
    results = BM25Index.from_chunks(bm25_chunks).search(query, k=4)

    assert list(results) == expected_rows


def test_bm25_from_chunks_raises_error_when_no_chunks():
    """Test that creating an index from no chunks raises an error"""
    with pytest.raises(ValueError, match="No document chunks provided"):
        BM25Index.from_chunks({})
