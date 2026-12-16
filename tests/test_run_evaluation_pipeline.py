"""Test module for the evaluation pipeline of the RAG system handling car brochures."""

import numpy as np
import pandas as pd
import pytest
from langchain_core.embeddings import Embeddings

from rag_system_car_brochures.ingestion.embedder import (
    BM25Index,
    FaissIndex,
    GeminiEmbedder,
)
from rag_system_car_brochures.retrieval.dense_retriever import DenseRetriever
from rag_system_car_brochures.retrieval.sparse_retriever import BM25Retriever
from rag_system_car_brochures.run_evaluation_pipeline import evaluate_queries

# Pages retrieved for each question, with the best match first
RETRIEVED_PAGES = {
    "How high is it?": [4, 8, 5],  # Relevant: 4, 5, 6. Found first, but not all pages
    "Is it four wheel drive?": [1, 2, 7],  # Relevant: 7. Found only at rank 3
    "Does it have a sunroof?": [1, 2, 3],  # Relevant: 9. Never found
}


class FakeRetriever:
    """Returns chunks from chosen pages and records how it was called."""

    def __init__(self, pages_by_question, scores=(0.9, 0.8, 0.7)):
        self.pages_by_question = pages_by_question
        self.scores = scores
        self.calls = []

    def retrieve(self, user_query, k):
        self.calls.append((user_query, k))
        pages = self.pages_by_question[user_query][:k]
        return [
            {
                "metadata": {
                    "brochure_id": "toyota_corolla_v1",
                    "chunk_id": f"chunk_{i}",
                    "page": page,
                    "header_1": "Not needed in the results",
                },
                "page_content": f"Text of chunk {i}",
                "chunk_score": score,
            }
            for i, (page, score) in enumerate(zip(pages, self.scores))
        ]


class FixedQueryEmbedding(Embeddings):
    """Fake embedding model that returns the same vector for every query."""

    def embed_query(self, text: str) -> list[float]:
        return [5 / 9, 2 / 9, 6 / 9, 4 / 9]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("The retriever should only embed queries.")


@pytest.fixture
def questions():
    """Three test questions, with gaps in the index like the filtered real data"""
    return pd.DataFrame(
        {
            "question_id": [1, 2, 3],
            "question": list(RETRIEVED_PAGES),
            "relevant_pages": ["4;5;6", "7", "9"],
        },
        index=[0, 4, 7],
    )


@pytest.fixture
def retriever():
    """Fake retriever that returns RETRIEVED_PAGES"""
    return FakeRetriever(RETRIEVED_PAGES)


@pytest.mark.parametrize(
    ("k", "expected_scores"),
    [
        (
            1,
            {
                "retrieved_pages_@1": ["4", "1", "1"],
                "recall_@1": [0.333, 0, 0],
                "hit_@1": [1, 0, 0],
                "first_relevant_@1": [1, 0, 0],
                "reciprocal_rank_@1": [1, 0, 0],
            },
        ),
        (
            3,
            {
                "retrieved_pages_@3": ["4;8;5", "1;2;7", "1;2;3"],
                "recall_@3": [0.667, 1, 0],
                "hit_@3": [1, 1, 0],
                "first_relevant_@3": [1, 3, 0],
                "reciprocal_rank_@3": [1, 0.333, 0],
            },
        ),
    ],
)
def test_evaluate_queries_scores_each_question(
    questions, retriever, k, expected_scores
):
    """Test the scores of each question against values worked out by hand"""
    results, _, _ = evaluate_queries(questions, [1, 3], retriever)

    assert results[list(expected_scores)].to_dict("list") == expected_scores
    assert results["question_id"].tolist() == [1, 2, 3]


def test_evaluate_queries_counts_repeated_page_once(questions):
    """Test that several chunks from one page do not increase recall"""
    question = questions.head(1).assign(relevant_pages="4;5")
    retriever = FakeRetriever({"How high is it?": [4, 4, 4]})

    results, _, _ = evaluate_queries(question, [3], retriever)

    assert results["recall_@3"].tolist() == [0.5]


@pytest.mark.parametrize("column", ["hit", "first_relevant"])
def test_evaluate_queries_returns_whole_numbers_for_every_k(
    questions, retriever, column
):
    """Test that the column types do not depend on the position of k in list_k"""
    results, _, _ = evaluate_queries(questions, [1, 3], retriever)

    assert pd.api.types.is_integer_dtype(results[f"{column}_@1"])
    assert pd.api.types.is_integer_dtype(results[f"{column}_@3"])


def test_evaluate_queries_returns_mean_metrics_for_each_k(questions, retriever):
    """Test that the metrics are the means of the unrounded question scores"""
    _, metrics, _ = evaluate_queries(questions, [1, 3], retriever)

    expected_metrics = pd.DataFrame(
        {
            "k": [1, 3],
            "mean_recall": [1 / 9, 5 / 9],
            "mean_hit": [1 / 3, 2 / 3],
            "MRR": [1 / 3, 4 / 9],
        }
    )
    pd.testing.assert_frame_equal(metrics, expected_metrics)


def test_evaluate_queries_retrieves_once_per_question_at_largest_k(
    questions, retriever
):
    """Test that extra values of k do not cause extra retrievals"""
    evaluate_queries(questions, [3, 1], retriever)

    assert retriever.calls == [(question, 3) for question in RETRIEVED_PAGES]


def test_evaluate_queries_scores_do_not_depend_on_order_of_k(questions, retriever):
    """Test that list_k does not need to be sorted"""
    sorted_results, _, _ = evaluate_queries(questions.copy(), [1, 3], retriever)
    unsorted_results, _, _ = evaluate_queries(questions.copy(), [3, 1], retriever)

    pd.testing.assert_frame_equal(sorted_results, unsorted_results, check_like=True)


def test_evaluate_queries_returns_chunks_of_every_question(questions, retriever):
    """Test that the chunks retrieved at the largest k are returned for each question"""
    _, _, retrieved_chunks = evaluate_queries(questions, [1, 3], retriever)

    assert retrieved_chunks.columns.tolist() == [
        "question_id",
        "metadata.brochure_id",
        "metadata.chunk_id",
        "metadata.page",
        "page_content",
        "chunk_score",
        "rank",
    ]
    assert retrieved_chunks.index.tolist() == list(range(9))
    assert retrieved_chunks["question_id"].tolist() == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert retrieved_chunks["metadata.page"].tolist() == [4, 8, 5, 1, 2, 7, 1, 2, 3]
    assert retrieved_chunks["rank"].tolist() == [1, 2, 3, 1, 2, 3, 1, 2, 3]


def test_evaluate_queries_ranks_chunks_in_the_order_returned(questions):
    """Test that the rank follows the retriever's order, even when scores are equal"""
    retriever = FakeRetriever(RETRIEVED_PAGES, scores=(0.9, 0.9, 0.5))

    _, _, retrieved_chunks = evaluate_queries(questions.head(1), [3], retriever)

    assert retrieved_chunks["metadata.page"].tolist() == [4, 8, 5]
    assert retrieved_chunks["rank"].tolist() == [1, 2, 3]


def test_evaluate_queries_scores_chunks_without_a_chunk_score(questions):
    """Test that a retriever like HybridRetriever, which gives no scores, works"""

    class FakeRetrieverWithoutScores(FakeRetriever):
        def retrieve(self, user_query, k):
            chunks = super().retrieve(user_query, k)
            return [
                {"metadata": chunk["metadata"], "page_content": chunk["page_content"]}
                for chunk in chunks
            ]

    retriever = FakeRetrieverWithoutScores(RETRIEVED_PAGES)

    results, _, retrieved_chunks = evaluate_queries(questions, [3], retriever)

    assert results["hit_@3"].tolist() == [1, 1, 0]
    assert retrieved_chunks["rank"].tolist() == [1, 2, 3, 1, 2, 3, 1, 2, 3]
    assert retrieved_chunks["chunk_score"].isna().all()


def test_evaluate_queries_scores_question_with_no_chunks_as_a_miss(questions):
    """Test that a question that matches no chunks scores 0 instead of failing"""
    retriever = FakeRetriever({**RETRIEVED_PAGES, "How high is it?": []})

    results, metrics, retrieved_chunks = evaluate_queries(questions, [3], retriever)

    assert results["retrieved_pages_@3"].tolist() == ["", "1;2;7", "1;2;3"]
    assert results["recall_@3"].tolist() == [0, 1, 0]
    assert results["hit_@3"].tolist() == [0, 1, 0]
    assert results["reciprocal_rank_@3"].tolist() == [0, 0.333, 0]
    assert metrics["mean_hit"].tolist() == [pytest.approx(1 / 3)]
    assert retrieved_chunks["question_id"].tolist() == [2, 2, 2, 3, 3, 3]


def test_evaluate_queries_scores_dense_retriever(questions):
    """Test that the chunks DenseRetriever returns can be scored"""
    # The chunk scores are 5/9, 2/9, 6/9 and 4/9, so pages 3 and 1 match best
    chunk_data = {
        i: {
            "metadata": {
                "brochure_id": "toyota_corolla_v1",
                "chunk_id": f"chunk_{i}",
                "page": i + 1,
            },
            "page_content": f"Text of chunk {i}",
        }
        for i in range(4)
    }
    dense_retriever = DenseRetriever(
        FaissIndex.from_embeddings(np.eye(4).tolist()),
        GeminiEmbedder(FixedQueryEmbedding()),
        chunk_data,
    )
    question = questions.head(1).assign(relevant_pages="1")

    results, _, _ = evaluate_queries(question, [1, 2], dense_retriever)

    assert results["retrieved_pages_@2"].tolist() == ["3;1"]
    assert results["hit_@1"].tolist() == [0]
    assert results["first_relevant_@2"].tolist() == [2]


def test_evaluate_queries_scores_bm25_retriever(questions):
    """Test that the chunks BM25Retriever returns can be scored"""
    # Page 3 matches "how" and "high", page 1 only matches "high"
    texts = [
        "The roof is high enough for tall passengers.",
        "Five seats with fabric trim.",
        "How high is the car? It is 1675 mm high.",
        "The boot holds 450 litres of luggage.",
    ]
    chunk_data = {
        i: {
            "metadata": {
                "brochure_id": "toyota_corolla_v1",
                "chunk_id": f"chunk_{i}",
                "page": i + 1,
            },
            "page_content": text,
        }
        for i, text in enumerate(texts)
    }
    bm25_retriever = BM25Retriever(
        BM25Index.from_chunks(chunk_data),
        chunk_data,
    )
    question = questions.head(1).assign(relevant_pages="1")

    results, _, _ = evaluate_queries(question, [1, 2], bm25_retriever)

    assert results["retrieved_pages_@2"].tolist() == ["3;1"]
    assert results["hit_@1"].tolist() == [0]
    assert results["first_relevant_@2"].tolist() == [2]
