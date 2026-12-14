# Company Document QA System (Access-Controlled Hybrid RAG)

Production-style question-answering system over company documents combining **structure-aware ingestion**, **ChromaDB semantic search + BM25 hybrid retrieval (RRF)**, **role-based access control enforced inside retrieval**, **inline citations**, **end-to-end tracing**, and an **automated eval suite in GitHub Actions CI**.

---

## Project Structure

```text
company-rag-qa/
├── fs_tools.py                    # File system tools from Milestone 1 (PDF, DOCX, TXT, MD)
├── rag_pipeline.py                # Part A: Structure-aware chunking, RBAC metadata, ChromaDB + BM25
├── qa_engine.py                   # Part B: Permission-aware cited QA & end-to-end tracing
├── generate_company_docs.py       # Generates 32 company docs + access_rules.json
├── company_docs/                  # 32 company documents across 5 departments
├── evals/
│   ├── eval_dataset.json          # 30 eval questions (16 answerable, 8 permission traps, 6 unanswerable)
│   └── run_evals.py               # Eval runner with CI threshold & zero-leak enforcement
├── notebooks/
│   └── rag_experiments.ipynb      # Chunking, retrieval, failure case study & metrics notebook
├── tests/
│   ├── conftest.py
│   └── test_rag_and_qa.py         # Unit & integration tests
├── .github/workflows/rag_evals.yml# GitHub Actions CI workflow (runs on PRs)
├── .env.example                   # API key template
└── requirements.txt               # Dependencies
```

---

## Setup Instructions

1. **Create and activate a virtual environment**:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API keys (optional for deterministic extractive CI mode, required for live LLM mode)**:

   ```bash
   cp .env.example .env
   # Add COHERE_API_KEY (or OPENAI_API_KEY / ANTHROPIC_API_KEY)
   ```

---

## Ingest Documents

Generate (if needed) and ingest the 32 company documents into ChromaDB + BM25:

```bash
python generate_company_docs.py
python rag_pipeline.py --docs-dir company_docs --persist-dir chroma_db
```

- Uses `fs_tools.list_files` and `fs_tools.read_file` to load `.pdf`, `.docx`, `.txt`, and `.md` files.
- Chunks by headings, sections, and atomic tables with `heading_path` metadata (e.g. `Travel and Expense Policy > Meals`).
- Stores per-role `allow_<role>` metadata on every chunk; documents without declared access rules (tested via `company_docs/unclassified_legacy_notes.txt`) default to `sensitivity="restricted"` and `allowed_roles=["executive"]`.

---

## Ask a Question

With a configured LLM key (Cohere `command-a-03-2025` by default):

```bash
python qa_engine.py --question "What is the daily meal limit when travelling?" --role employee
```

Or using the deterministic grounded extractive mode (no API key needed):

```bash
python qa_engine.py --no-llm --question "What is the daily meal limit when travelling?" --role employee
python qa_engine.py --no-llm --question "What was Q3 revenue?" --role intern
python qa_engine.py --no-llm --question "What was Q3 revenue?" --role finance
```

Every answer returns the structured JSON response with `trace_id` and records a full trace in `traces/` (`question`, `user_role`, `access_filters`, `retrieved_chunks` with semantic & BM25 scores, `prompt`, `answer`, `citations`, and per-stage `latency_ms`).

---

## Run Tests & Evaluations

```bash
pytest -v
python evals/run_evals.py --no-llm --fail-on-threshold
```

### Observed Performance Metrics (`evals/run_evals.py`, K=5, Structure + Hybrid RRF)

| Metric | Result | CI Threshold |
| --- | ---: | ---: |
| Recall@5 | 100.00% | >= 85% |
| MRR | 1.0000 | >= 0.70 |
| Answer Correctness | 100.00% | >= 85% |
| Citation Accuracy | 100.00% | >= 90% |
| Faithfulness | 100.00% | >= 90% |
| Permission Leak Rate | 0.00% (0 leaks) | == 0.00% |
| Latency p50 | 23.26 ms | - |
| Latency p95 | 29.20 ms | - |
