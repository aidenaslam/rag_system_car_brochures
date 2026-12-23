# Car Brochure RAG System

A retrieval-augmented generation (RAG) system for asking questions about cars, using the manufacturers' PDF brochures as the source.

The aim is an end-to-end system where a user can ask something like *"Does the BYD Atto 2 DM-i have parking sensors?"* and get an answer based on the brochure.

> **Status: work in progress.** Extraction, indexing, retrieval and retrieval evaluation work. The system does not generate answers yet: it returns the brochure chunks that best match a question.

## Progress

- [x] Extract brochure pages to markdown with a Gemini model
- [x] Split pages into chunks and index them for dense (FAISS) and keyword (BM25) search
- [x] Dense, BM25 and hybrid retrieval
- [x] Evaluate retrieval on a set of test questions
- [ ] Support multiple brochures (in progress)
- [ ] Generate answers from the retrieved chunks
- [ ] Ask for clarification, or decline, when a question is unclear or cannot be answered
- [ ] User interface for asking questions

## How it works

```mermaid
flowchart LR
    PDF[Brochure PDFs] -->|Gemini| MD[Markdown pages]
    MD --> Chunks
    Chunks --> FAISS[FAISS index]
    Chunks --> BM25[BM25 index]
    FAISS --> Retriever[Dense / BM25 / hybrid retriever]
    BM25 --> Retriever
    Question --> Retriever
    Retriever --> Top[Top k chunks]
    Top -.->|planned| Answer
```

1. **Extraction:** each PDF page is sent to a Gemini model, which writes it out as markdown. Brochures use symbols in their spec tables to show which trim has which feature, and plain PDF text extraction garbled them.
2. **Chunking:** pages are split on their markdown headers. Each chunk is prefixed with the car's manufacturer and model.
3. **Indexing:** chunks are embedded with `gemini-embedding-001` and stored in a FAISS index. The same text goes into a BM25 index.
4. **Retrieval:** dense search matches on meaning and BM25 matches on keywords. The hybrid retriever combines both rankings with reciprocal rank fusion.

## Setup

You need [uv](https://docs.astral.sh/uv/), a Gemini API key, and a Google Cloud project with Vertex AI enabled (for extraction only).

```bash
git clone git@github.com:aidenaslam/rag_system_car_brochures.git
cd rag_system_car_brochures
uv sync
```

**Embeddings:** create a `.env` file in the project root:

```
GOOGLE_API_KEY=your-key
```

**Extraction:** sign in to Google Cloud, then change the `project` passed to `genai.Client` in `src/rag_system_car_brochures/ingestion/data_extractor.py` to your own project ID.

```bash
gcloud auth application-default login
```

### Add your brochures

The brochures and all generated data are not in the repository. Put your PDFs in `raw_data/`, along with a `manifest.csv` that has one row per brochure:

```csv
car_manufacturer,car_model,file_name,version,powertrain,id
BYD,Atto 2 DM-i,BYD ATTO 2 DM-i UK Leaflet v3.pdf,3,PHEV,byd_atto2dm-i_v3
```

`id` is the brochure ID, which the pipelines use to name folders and select brochures.

## Usage

There are three pipelines, run in this order. Their settings, such as the brochure and the version, are in the `__main__` block at the bottom of each file.

```bash
# 1. PDFs to markdown
.venv/bin/python -m rag_system_car_brochures.run_extraction_pipeline

# 2. Markdown to chunks, FAISS index and BM25 index
.venv/bin/python -m rag_system_car_brochures.run_ingestion_pipeline

# 3. Score the retrievers on the test questions
.venv/bin/python -m rag_system_car_brochures.run_evaluation_pipeline
```

| Pipeline | Output |
| --- | --- |
| Extraction | `markdown_files/<version_num>/<brochure_id>/page_NNN.md` |
| Ingestion | `chunk_data/<version_num>/<brochure_id>/` |
| Evaluation | `retrieval_testing/<brochure_id>/<run_id>/` |

- `version_num` (for example `v3`) is the iteration of the data processing, not the version of the brochure.
- Extraction and ingestion do not overwrite existing output. To rebuild something, delete its output folder or use a new `version_num`.

## Evaluation

Evaluation reads `retrieval_testing/<brochure_id>/test_questions_for_retrieval.csv`, which needs these columns:

| Column | Description |
| --- | --- |
| `question_id` | Unique ID of the question |
| `brochure_id` | Brochure the question is about |
| `question` | The question text |
| `expected_behaviour` | Only questions marked `answer` are scored |
| `relevant_pages` | Pages that contain the answer, separated by `;` |

Each retriever is scored on:

- **Recall@k:** the share of the relevant pages found in the top k chunks.
- **Hit@k:** whether at least one relevant page was found in the top k chunks.
- **MRR@k:** how high the first relevant page was ranked, on average.

### Results so far

30 questions on one brochure (BYD Atto 2 DM-i, data version `v3`), run on 16 December 2026:

| Retriever | MRR@5 | Recall@5 | Hit@5 | Recall@10 | Hit@10 |
| --- | --- | --- | --- | --- | --- |
| Dense | 0.908 | 0.958 | 0.967 | 0.967 | 0.967 |
| BM25 | 0.900 | 0.900 | 0.933 | 1.000 | 1.000 |
| Hybrid | 0.892 | 0.942 | 0.967 | 0.992 | 1.000 |

The three are close, and this is a small test on a single brochure, so it does not show a clear winner yet.

### Lessons learned

- **Keep page numbers out of the chunk text.** For the Atto 2, the "2" in a page number pulled page 2 into the results for most questions. Page numbers are now only in the metadata.
- **BM25 needs the car's name in every chunk.** Without it, the few chunks that mention the model win most searches.
- **Dense and BM25 fail on different questions.** Dense search missed "How many seats does the BYD Atto 2 Hybrid have?", while BM25 ranked the right chunk third.

## Project structure

```
src/rag_system_car_brochures/
├── ingestion/
│   ├── data_extractor.py        # PDF pages to markdown
│   ├── chunker.py               # Markdown to chunks with metadata
│   └── embedder.py              # Embeddings, FAISS index and BM25 index
├── retrieval/
│   ├── dense_retriever.py
│   ├── sparse_retriever.py      # BM25
│   └── hybrid_retriever.py
├── run_extraction_pipeline.py
├── run_ingestion_pipeline.py
└── run_evaluation_pipeline.py
tests/
```

## Development

```bash
.venv/bin/python -m pytest           # run the tests
.venv/bin/ruff check --fix .         # lint
.venv/bin/ruff format .              # format
.venv/bin/pre-commit install         # run all of the above on every commit
```
