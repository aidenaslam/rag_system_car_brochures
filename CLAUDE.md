# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A RAG system over car manufacturer brochures (PDFs). Brochure pages are converted to markdown (by a vision LLM; see "Lessons learned" below), chunked by markdown headers, and indexed twice: embeddings from Google's `gemini-embedding-001` in a FAISS index (dense search), and the chunk text in a BM25 index (keyword search). A hybrid retriever combines the two. Most of the research happened in `notebooks/` (numbered 01–10, gitignored). The `src/` package is the work of moving those prototypes into tested modules.

## Commands

The project uses `uv` with a src layout (`src/rag_system_car_brochures`). Python is pinned to 3.13 in `.python-version`.

```bash
.venv/bin/python -m pytest                                    # all tests
.venv/bin/python -m pytest tests/test_chunker.py::test_splitter   # single test
.venv/bin/ruff check --fix . && .venv/bin/ruff format .       # lint + format (what pre-commit runs)
pre-commit run --all-files                                    # ruff check, ruff format, then the full pytest suite
.venv/bin/python -m rag_system_car_brochures.run_ingestion_pipeline
.venv/bin/python -m rag_system_car_brochures.run_evaluation_pipeline
```

**Dependencies:** everything `src/` and `tests/` import is declared in `pyproject.toml`, so `uv sync` is enough on a new device. The notebooks also use packages that are not declared (for example `pymupdf`, `pymupdf4llm` and `google-cloud-documentai`). `uv sync` and plain `uv run` remove these from an existing `.venv`, so use `.venv/bin/python` or `uv run --no-sync`, and add packages with `uv add --no-sync`. The dev group lists black/isort/pylint, but ruff is the linter actually in use.

## Coding style

- Follow the Google Python Style Guide, except line length, which is 88 (ruff's default).
- Names should say what the code does: functions start with a verb, no unclear abbreviations.

## Architecture

### Ingestion

The ingestion pipeline (`run_ingestion_pipeline.py`) does these steps:

1. **Manifest:** `raw_data/manifest.csv` is the lookup table for brochures (`car_manufacturer, car_model, file_name, version, powertrain, id`). The `id` column is the brochure ID.
2. **Load** (`ingestion/chunker.load_docs`): reads `markdown_files/<version_num>/<brochure_id>/page_NNN.md`. Passing `brochures_to_load="all"` globs every brochure; any other value is a single brochure directory name. Any path that contains a `test` directory component is skipped.
3. **Chunk** (`DocumentChunker`): `MarkdownHeaderTextSplitter` on `#`/`##`/`###`, with `strip_headers=False`. The chunker works out `brochure_id` from the parent directory name and the page number from the filename stem, then joins to the manifest to add metadata (`car_manufacturer`, `car_model`, `brochure_id`, `version`, `page`, `chunk_index`, `chunk_id`). `chunk_id` has the format `{brochure_id}_p{page:03d}_c{chunk:03d}`. It then prefixes the text with `add_title_to_chunk`, giving `"title: {manufacturer} {model} | text: {content}"` (Gemini's document prompt format). The saved chunks and both indexes use this prefixed text.
4. **Save chunks** (`embedder.save_chunks_json`): writes `chunks_<version>.json`, keyed by integer position. `load_chunks_json` converts the keys back to `int`. The position is the row id in both indexes.
5. **Embed** (`GeminiEmbedder`): embeds the chunk text with the embedding model passed in as `embedder_model`. Documents use `task_type="RETRIEVAL_DOCUMENT"` and queries use `"RETRIEVAL_QUERY"`. Tests pass a fake model instead. `check_normal_embeddings_langchain` raises an error if an embedding is not L2-normalised.
6. **FAISS index** (`FaissIndex`): `IndexFlatIP` (exact inner-product search). The embeddings are normalised, so this is cosine similarity. Saved as `faiss_index_<version>.index`.
7. **BM25 index** (`BM25Index`): built with `bm25s` from the saved chunks JSON (`b=0.75`, `k1=1.5`). Chunks and queries must both go through `tokenize_text` (lowercases, removes English stop words and stems). Saved as the folder `bm25_index_<version>`, without the chunk text.

Outputs go to `chunk_data/<version_num>/<brochures_to_load>/`.

### Retrieval

Every retriever in `retrieval/` has the method `retrieve(user_query, k)`, which returns a list of chunk dicts (`metadata`, `page_content`) with the best match first. The index classes only return row ids and scores. The retrievers look up the chunks.

- `DenseRetriever`: embeds the query and searches the FAISS index. Always returns `k` chunks, each with a `chunk_score`.
- `BM25Retriever`: keyword search. `BM25Index.search` leaves out chunks that score 0, so it can return fewer than `k` chunks, or none.
- `HybridRetriever`: takes `k_per_retriever` chunks from each of the other two and combines them with LangChain's `EnsembleRetriever` (reciprocal rank fusion, equal weights, `c=60`, matched on `chunk_id`). The two wrapper classes adapt the retrievers to LangChain. Its chunks have no `chunk_score`.

### Evaluation

`run_evaluation_pipeline.py` scores one retriever (`retrieval_type`: `"dense"`, `"bm25"` or `"hybrid"`) on the questions in `retrieval_testing/<brochure>/test_questions_for_retrieval.csv` whose `expected_behaviour` is `answer`.

- `evaluate_queries` works with any object that has `retrieve(user_query, k)`. Keep it free of retriever-specific branches.
- It retrieves once per question at `max(list_k)`, and works out recall, hit and MRR for each `k` from the first `k` chunks. The rank is the order the chunks are returned in.
- A question that matches no chunks is scored as a miss.
- For hybrid, `k_per_retriever` is `max(list_k)`. This changes the fused ranking, so only compare hybrid runs that used the same largest `k`.
- Outputs are `test_data_results_`, `metrics_df_` and `retrieved_chunks_<retrieval_type>_<version>.csv`, in the same folder as the questions. Each run overwrites the previous files for that type and version.

### Other notes

- `version_num` (`v1`, `v2`, `v2_langchain`, `v3`, `test`) is a **data-processing iteration**, not the brochure version. The same brochure appears under several of these iterations.
- `run_ingestion_pipeline.py` calls `load_dotenv()` and raises if `GOOGLE_API_KEY` is unset **at import time**, so importing that module in tests needs the env var. `run_evaluation_pipeline.py` checks it in `main`, so it can be imported without a key. The key is needed for every `retrieval_type`, including `"bm25"`.
- The settings for a run (version, brochure, `list_k`, `retrieval_type`) are hardcoded in the `__main__` block of each pipeline. Change them there.
- FAISS raises `RuntimeError` for a missing file, while `bm25s` raises `FileNotFoundError`. The evaluation pipeline turns both into `FileNotFoundError`.
- All data directories (`raw_data/`, `markdown_files/`, `chunk_data/`, `retrieval_testing/`, `logs/`, `notebooks/`) are gitignored. Tests build their own fixtures under `tmp_path`.

## Lessons learned (some from `documentation.txt`)

- PDF text extraction with pymupdf garbled the symbols in spec tables. A vision LLM is used to extract the brochure markdown instead.
- **Do not put page numbers in chunk text.** For the Atto 2, the "2" in a page number made every query retrieve page 2. Removing page numbers from the chunk content raised MRR a lot. Keep the page number in metadata only.
- Dense retrieval does badly on queries that mix a model word with a generic word (for example, "Hybrid" + "seats"). BM25 handles these better, which is why hybrid search was added.
- **BM25 needs the title prefix.** Without it, chunks that mention the model name win most queries: MRR@5 on the Atto 2 DM-i (v3, 10 questions) fell from 0.85 to 0.32.
- The BM25 tokenizer drops single characters, so decimals like "4.5" cannot be matched by keyword. This is accepted for now. Keeping single digits made results worse, probably because of the "2" in "Atto 2".
