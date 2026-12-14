"""Test module for the embedding functionality of the RAG system handling car brochures."""

import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag_system_car_brochures.ingestion import embedder
from rag_system_car_brochures.ingestion.embedder import FaissIndex, GeminiEmbedder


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
            "page_content": "# Vehicle Overview \n\n The car has a total weight of 1500kg",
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
            "page_content": "# Vehicle Overview \n\n The car has a total weight of 2000kg",
        },
    ]
    return [Document(**chunk) for chunk in data]


def test_prepare_chunk_for_gemini_embedding(sample_chunk):
    """Test that title and text format is correct for gemini embedder"""
    title_for_model = f"{sample_chunk[0].metadata['car_manufacturer']} {sample_chunk[0].metadata['car_model']}"

    result = GeminiEmbedder(
        embedder_model=NormalisedFakeEmbedding(size=3072)
    ).prepare_chunk_for_gemini_embedding(
        sample_chunk[0].page_content, title=title_for_model
    )

    assert result.startswith("title: Toyota Corolla | text:")


def test_embed_chunks_adds_prefix_once(sample_chunk):
    """Test that embedding the same chunks twice does not repeat the prefix"""
    embedder_instance = GeminiEmbedder(
        embedder_model=NormalisedFakeEmbedding(size=3072)
    )
    embedder_instance.embed_chunks(sample_chunk)
    embedder_instance.embed_chunks(sample_chunk)

    assert sample_chunk[0].page_content.count("title:") == 1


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
