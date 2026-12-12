# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A RAG system over car manufacturer brochures (PDFs). Brochure pages are converted to markdown (by a vision LLM; see "Lessons learned" below), chunked by markdown headers, embedded with Google's `gemini-embedding-001`, and stored in a FAISS index. Most of the research happened in `notebooks/` (numbered 01–10, gitignored). The `src/` package is the work of moving those prototypes into tested modules (branch `story_123_mvp`).

## Commands

The project uses `uv` with a src layout (`src/rag_system_car_brochures`). Python is pinned to 3.13 in `.python-version`.

```bash
uv run pytest                                   # all tests
uv run pytest tests/test_chunker.py::test_splitter   # single test
uv run ruff check --fix . && uv run ruff format .     # lint + format (what pre-commit runs)
pre-commit run --all-files                     # ruff check, ruff format, then the full pytest suite
uv run python -m rag_system_car_brochures.run_ingestion_pipeline
```

**Dependency caveat:** `pyproject.toml` / `uv.lock` declare only `pandas` and `polars`. The code also needs `langchain-community`, `langchain-core`, `langchain-text-splitters`, `langchain-google-genai`, `faiss-cpu`, `python-dotenv`, `numpy`, and `pytest`/`ruff` for development. These are installed in `.venv` but not declared, so `uv sync` (and `uv run`, which syncs first) can remove them. Add them with `uv add` before relying on `uv run`. Until then, use `.venv/bin/python -m pytest`. The dev group lists black/isort/pylint, but ruff (through pre-commit) is the linter actually in use.

## Coding style

- Follow the Google Python Style Guide, except line length, which is 88 (ruff's default).
- Names should say what the code does: functions start with a verb, no unclear abbreviations.

## Architecture

The ingestion pipeline (`run_ingestion_pipeline.py`) does these steps:

1. **Manifest:** `raw_data/manifest.csv` is the lookup table for brochures (`car_manufacturer, car_model, file_name, version, powertrain, id`). The `id` column is the brochure ID.
2. **Load** (`ingestion/chunker.load_docs`): reads `markdown_files/<version_num>/<brochure_id>/page_NNN.md`. Passing `brochures_to_load="all"` globs every brochure; any other value is a single brochure directory name. Any path that contains a `test` directory component is skipped.
3. **Chunk** (`DocumentChunker`): `MarkdownHeaderTextSplitter` on `#`/`##`/`###`, with `strip_headers=False`. The chunker works out `brochure_id` from the parent directory name and the page number from the filename stem, then joins to the manifest to add metadata (`car_manufacturer`, `car_model`, `brochure_id`, `version`, `page`, `chunk_index`, `chunk_id`). `chunk_id` has the format `{brochure_id}_p{page:03d}_c{chunk:03d}`.
4. **Embed** (`GeminiEmbedder`): this step **changes `chunk.page_content` in place** to `"title: {manufacturer} {model} | text: {content}"` (Gemini's document prompt format) before it embeds. The saved chunks contain this prefixed text. You can inject an `embeddings` object, which tests use to pass `DeterministicFakeEmbedding(size=3072)`. If you don't, it creates `GoogleGenerativeAIEmbeddings` with `task_type="RETRIEVAL_DOCUMENT"`.
5. **Index** (`FaissIndex`): `IndexFlatIP` (exact inner-product search). Gemini embeddings are L2-normalised, so this is cosine similarity. `check_normal_embeddings_langchain` checks the normalisation.
6. **Persist**: writes `chunk_data/<version_num>/<brochures_to_load>/faiss_index_<version>.index` and `chunks_<version>.json`. The JSON is keyed by integer position, and that position matches the FAISS row id. `load_chunks_json` converts the keys back to `int`.

Other notes:
- `version_num` (`v1`, `v2`, `v2_langchain`, `v3`, `test`) is a **data-processing iteration**, not the brochure version. The same brochure appears under several of these iterations.
- `run_ingestion_pipeline.py` calls `load_dotenv()` and raises if `GOOGLE_API_KEY` is unset **at import time**, so importing that module in tests needs the env var.
- The target version and brochure are hardcoded in the `__main__` block of `run_ingestion_pipeline.py`. Change them there.
- `run_evaluation_pipeline.py` is a stub. Evaluation (hit@k, recall@k, MRR; dense, BM25 and hybrid retrieval) still lives in the notebooks, and its outputs are in `retrieval_testing/`.
- Large commented-out blocks in `chunker.py` and `embedder.py` are the old function-based versions that the classes replaced.
- All data directories (`raw_data/`, `markdown_files/`, `chunk_data/`, `retrieval_testing/`, `logs/`, `notebooks/`) are gitignored. Tests build their own fixtures under `tmp_path`.

## Lessons learned (from `documentation.txt`)

- PDF text extraction with pymupdf garbled the symbols in spec tables. A vision LLM is used to extract the brochure markdown instead.
- **Do not put page numbers in chunk text.** For the Atto 2, the "2" in a page number made every query retrieve page 2. Removing page numbers from the chunk content raised MRR a lot. Keep the page number in metadata only.
- Dense retrieval does badly on queries that mix a model word with a generic word (for example, "Hybrid" + "seats"). BM25 handles these better, which is why hybrid search is being explored.
