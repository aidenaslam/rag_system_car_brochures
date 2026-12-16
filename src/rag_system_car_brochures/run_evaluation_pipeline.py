"""Main module for running the evaluation pipeline of the RAG system handling car brochures."""

import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from rag_system_car_brochures.ingestion import embedder
from rag_system_car_brochures.ingestion.embedder import (
    BM25Index,
    FaissIndex,
    GeminiEmbedder,
)
from rag_system_car_brochures.retrieval.dense_retriever import DenseRetriever
from rag_system_car_brochures.retrieval.hybrid_retriever import HybridRetriever
from rag_system_car_brochures.retrieval.sparse_retriever import BM25Retriever

ROOT = Path(__file__).resolve().parents[2]


def evaluate_queries(test_data, list_k, retriever):
    """Score the retriever on every test question at each value of k.

    Args:
        test_data: Test questions, with their relevant pages separated by ";". The
            scores are added to it as new columns.
        list_k: Values of k to score the retriever at.
        retriever: Retriever to evaluate. Its retrieve method must return the best
            match first.

    Returns:
        A tuple of three DataFrames: the test questions with their scores at each k,
        the mean recall, mean hit and MRR at each k, and the chunks retrieved for
        every question at the largest k.
    """
    max_k = max(list_k)
    all_retrieved_chunks = []

    for index, row in test_data.iterrows():
        query = row.question
        print(f"Scoring test query: {query}")

        cols_to_keep = [
            "question_id",
            "metadata.brochure_id",
            "metadata.chunk_id",
            "metadata.page",
            "page_content",
            "chunk_score",
            "rank",
        ]

        # Retrieve once at the largest k. Smaller values of k use the first k rows.
        question_chunks_df = pd.json_normalize(retriever.retrieve(query, max_k))
        # Add any missing columns: hybrid has no chunk_score, and a question that
        # matches no chunks has no columns at all
        question_chunks_df = question_chunks_df.reindex(columns=cols_to_keep)
        question_chunks_df["question_id"] = row.question_id
        # Retrievers return the best match first
        question_chunks_df["rank"] = range(1, len(question_chunks_df) + 1)
        all_retrieved_chunks.append(question_chunks_df)

        # Score the query at each k
        results_dict = defaultdict(dict)
        for k in list_k:
            print(f"Scoring @{k}")
            returned_chunks_df = question_chunks_df.head(k)

            # Pages retrieved from FAISS index
            retrieved_pages = returned_chunks_df["metadata.page"].tolist()
            formatted_retrieved_pages = ";".join(map(str, retrieved_pages))

            # Actual page numbers from test dataset
            true_pages = row["relevant_pages"].split(";")
            true_pages = [int(num) for num in true_pages]

            # Calculate recall
            overlap = set(true_pages) & set(retrieved_pages)
            recall_at_k = len(overlap) / len(set(true_pages))

            # Calculate hit
            hit_at_k = int(bool(overlap))

            # Get position of retrieved page compared to relevant page
            # e.g. [4,5] [6,5,7] returns 2
            first_relevant_at = next(
                (
                    rank
                    for rank, item in enumerate(retrieved_pages, start=1)
                    if item in true_pages
                ),
                0,
            )

            # Calculate reciprocal rank
            reciprocal_rank = 1 / first_relevant_at if first_relevant_at else 0

            test_data.at[index, f"retrieved_pages_@{k}"] = formatted_retrieved_pages
            test_data.at[index, f"recall_@{k}"] = recall_at_k
            test_data.at[index, f"hit_@{k}"] = hit_at_k
            test_data.at[index, f"first_relevant_@{k}"] = first_relevant_at
            test_data.at[index, f"reciprocal_rank_@{k}"] = reciprocal_rank

            # Get MRR, mean recall and hit @k
            results_dict[k]["mean_recall"] = test_data[f"recall_@{k}"].mean()
            results_dict[k]["mean_hit"] = test_data[f"hit_@{k}"].mean()
            results_dict[k]["MRR"] = test_data[f"reciprocal_rank_@{k}"].mean()
            results_df = (
                pd.DataFrame.from_dict(results_dict, orient="index")
                .rename_axis("k")
                .reset_index()
            )

    # Tidy the score columns for every k
    for k in list_k:
        test_data[f"recall_@{k}"] = round(test_data[f"recall_@{k}"], 3)
        test_data[f"hit_@{k}"] = test_data[f"hit_@{k}"].astype(int)
        test_data[f"first_relevant_@{k}"] = test_data[f"first_relevant_@{k}"].astype(
            int
        )
        test_data[f"reciprocal_rank_@{k}"] = round(
            test_data[f"reciprocal_rank_@{k}"], 3
        )

    retrieved_chunks_df = pd.concat(all_retrieved_chunks, ignore_index=True)

    return test_data, results_df, retrieved_chunks_df


def save_evaluation_outputs(
    output_dir, run_name, test_data_results, metrics_df, retrieved_chunks_df
):
    """Save the evaluation outputs as CSV files.

    Args:
        output_dir: Folder to save the files in. Created if it does not exist.
        run_name: Name of the run, added to each file name, e.g. "dense_v3".
        test_data_results: Test questions with their scores at each k.
        metrics_df: Mean recall, mean hit and MRR at each k.
        retrieved_chunks_df: Chunks retrieved for every question.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    test_data_results.to_csv(
        output_dir / f"test_data_results_{run_name}.csv", index=False
    )
    metrics_df.to_csv(output_dir / f"metrics_df_{run_name}.csv", index=False)
    retrieved_chunks_df.to_csv(
        output_dir / f"retrieved_chunks_{run_name}.csv", index=False
    )


def run_evaluation_pipeline(
    version_num, brochures_to_load, list_k, retrieval_type, run_id
):
    """Evaluate the dense retriever and save the results.

    Args:
        version_num: Data processing version to evaluate, e.g. "v3".
        brochures_to_load: Brochure to evaluate, e.g. "byd_atto2dm-i_v3".
        list_k: Values of k to score the retriever at.
        retrieval_type: Type of retriever to use, e.g. "dense", "bm25", or "hybrid".
        run_id: Identifier for the evaluation run, used in output file names.
    """
    print("running evaluation pipeline for brochures:", brochures_to_load)
    print(f"version: {version_num}")
    print(f"retrieval type: {retrieval_type}")

    evaluation_dir = Path(ROOT / f"retrieval_testing/{brochures_to_load}")
    retriever_dir = Path(ROOT / f"chunk_data/{version_num}/{brochures_to_load}")
    output_dir = evaluation_dir / run_id

    print(f"loading test data from: {evaluation_dir}")
    test_data = pd.read_csv(evaluation_dir / "test_questions_for_retrieval.csv")
    test_data = test_data[
        (test_data["expected_behaviour"] == "answer")
        & (test_data["brochure_id"] == brochures_to_load)
    ]

    embedder_model = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        task_type="RETRIEVAL_QUERY",
    )
    embedder_instance = GeminiEmbedder(embedder_model)

    # Load FAISS index
    index_path = retriever_dir / f"faiss_index_{version_num}.index"
    try:
        faiss_index = FaissIndex.from_file(index_path)
    except RuntimeError as error:
        raise FileNotFoundError(
            f"Could not load the FAISS index from {index_path}. "
            "Check that the file exists."
        ) from error

    # Load chunks
    chunks_path = retriever_dir / f"chunks_{version_num}.json"
    try:
        chunks = embedder.load_chunks_json(chunks_path)
    except (FileNotFoundError, ValueError) as error:  # ValueError: invalid JSON
        raise FileNotFoundError(
            f"Could not load the chunks from {chunks_path}. Check that the file exists."
        ) from error

    # Load BM25 index
    bm25_index_path = retriever_dir / f"bm25_index_{version_num}"
    try:
        bm25_index = BM25Index.from_file(bm25_index_path)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Could not load the BM25 index from {bm25_index_path}. "
            "Check that the index exists."
        ) from error

    dense_retriever = DenseRetriever(faiss_index, embedder_instance, chunks)
    bm25_retriever = BM25Retriever(bm25_index, chunks)

    if retrieval_type == "dense":
        retriever = dense_retriever
    elif retrieval_type == "bm25":
        retriever = bm25_retriever
    elif retrieval_type == "hybrid":
        # Each retriever must supply enough chunks to fill the largest k
        retriever = HybridRetriever(
            dense_retriever, bm25_retriever, k_per_retriever=max(list_k)
        )
    else:
        raise ValueError(f"Unsupported retrieval type: {retrieval_type}")

    print(f"running evaluation with k values: {list_k}")
    test_data_results, metrics_df, retrieved_chunks_df = evaluate_queries(
        test_data, list_k, retriever
    )

    print(f"evaluation completed, saving outputs to: {output_dir}")
    save_evaluation_outputs(
        output_dir,
        f"{retrieval_type}_{version_num}",
        test_data_results,
        metrics_df,
        retrieved_chunks_df,
    )
    print("evaluation completed successfully")


def main(version_num, brochures_to_load, list_k, retrieval_type, run_id):
    """Main entry point for the evaluation process."""
    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is not set")
    run_evaluation_pipeline(
        version_num,
        brochures_to_load,
        list_k,
        retrieval_type,
        run_id,
    )


if __name__ == "__main__":
    run_id = datetime.now().strftime("%Y%m%d%H%M%S")
    # Replace with the desired version number
    version_num = "v3"
    # Replace with the desired brochures to load
    brochures_to_load = "byd_atto2dm-i_v3"
    # Replace with the desired list of k values for evaluation§
    list_k = [1, 3, 5, 7, 10]
    # retrieval_type can be set to "dense", "bm25" or "hybrid"
    retrieval_types = ["bm25", "dense", "hybrid"]
    for retrieval_type in retrieval_types:
        main(version_num, brochures_to_load, list_k, retrieval_type, run_id)
