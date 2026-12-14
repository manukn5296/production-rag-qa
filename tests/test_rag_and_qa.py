"""Unit & integration tests for Milestone 2 (`rag_pipeline.py`, `qa_engine.py`, `evals/`)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evals.run_evals import check_thresholds
from fs_tools import read_file
from qa_engine import QAEngine, REFUSAL_TEXT
from rag_pipeline import (
    RAGPipeline,
    chunk_document_fixed,
    chunk_document_structured,
    resolve_access_metadata,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "company_docs"


def test_undeclared_access_rules_default_to_most_restrictive() -> None:
    meta = resolve_access_metadata(
        filename="unclassified_legacy_notes.txt",
        filepath=str(DOCS_DIR / "unclassified_legacy_notes.txt"),
        access_rules={},
    )
    assert meta["sensitivity"] == "restricted"
    assert meta["allowed_roles"] == ["executive"]
    assert "intern" not in meta["allowed_roles"]
    assert "employee" not in meta["allowed_roles"]

    # Also verify empty declared roles fall back to restricted
    meta_empty = resolve_access_metadata(
        filename="secret.txt",
        filepath="/tmp/secret.txt",
        access_rules={"secret.txt": {"sensitivity": "public", "allowed_roles": []}},
    )
    assert meta_empty["sensitivity"] == "restricted"
    assert meta_empty["allowed_roles"] == ["executive"]


def test_structure_chunking_preserves_heading_paths_and_atomic_tables() -> None:
    doc = read_file(str(DOCS_DIR / "hr_travel_policy.md"))
    assert doc["success"] is True

    meta = {
        "doc_id": "hr_travel_policy",
        "title": "Travel and Expense Policy",
        "department": "hr",
        "sensitivity": "internal",
        "allowed_roles": ["employee", "executive"],
        "source_path": str(DOCS_DIR / "hr_travel_policy.md"),
    }
    chunks = chunk_document_structured(doc["content"], meta, max_chunk_chars=300)

    heading_paths = [c.heading_path for c in chunks]
    assert any("Travel and Expense Policy > Meals" == hp for hp in heading_paths)

    # Table chunk must stay intact (header + separator + all rows in one chunk)
    table_chunks = [c for c in chunks if "| Daily Meals |" in c.text]
    assert len(table_chunks) == 1
    assert "| Hotel Lodging |" in table_chunks[0].text
    assert "| Ground Transit |" in table_chunks[0].text

    # Compare with fixed-size chunking, which splits without heading paths
    fixed_chunks = chunk_document_fixed(doc["content"], meta, chunk_size=200, overlap=20)
    assert len(fixed_chunks) > len(chunks)
    assert all(c.heading_path == "Travel and Expense Policy" for c in fixed_chunks)


def test_docx_preserves_headings_and_tables_in_order() -> None:
    doc = read_file(str(DOCS_DIR / "eng_api_rate_limits.docx"))
    assert doc["success"] is True
    assert "# Public API Rate Limits Specification" in doc["content"]
    assert "## Rate Limits by Plan Tier" in doc["content"]
    assert "| Enterprise | 3,000 req/min | 600 | 5,000,000 |" in doc["content"]


def test_permission_filter_enforced_inside_retrieval(tmp_path: Path) -> None:
    pipeline = RAGPipeline(in_memory=True)
    summary = pipeline.ingest_directory(DOCS_DIR)
    assert summary["documents_ingested"] == 32
    assert summary["chunks_indexed"] >= 60

    # Intern must NEVER retrieve confidential/restricted finance or undeclared docs
    intern_res = pipeline.retrieve("What was Q3 revenue?", user_role="intern", top_k=5)
    assert all(r["doc_id"] != "fin_q3_revenue_report" for r in intern_res["results"])

    unclassified_res = pipeline.retrieve("Orion-Discount-2026", user_role="employee", top_k=5)
    assert all(r["doc_id"] != "unclassified_legacy_notes" for r in unclassified_res["results"])

    # Executive CAN retrieve unclassified_legacy_notes
    exec_res = pipeline.retrieve("Orion-Discount-2026", user_role="executive", top_k=5)
    assert any(r["doc_id"] == "unclassified_legacy_notes" for r in exec_res["results"])

    # Unknown role fails closed with zero chunks
    unknown_res = pipeline.retrieve("What is the daily meal limit?", user_role="guest", top_k=5)
    assert unknown_res["results"] == []
    assert unknown_res["access_filter"]["rejected_unknown_role"] is True


def test_qa_engine_output_schema_and_tracing(tmp_path: Path) -> None:
    pipeline = RAGPipeline(in_memory=True)
    pipeline.ingest_directory(DOCS_DIR)
    engine = QAEngine(pipeline=pipeline, trace_dir=tmp_path / "traces", use_llm=False)

    # Grounded answer
    ans = engine.answer("What is the daily meal limit when travelling?", user_role="employee")
    assert set(ans.keys()) == {
        "question",
        "user_role",
        "answer",
        "citations",
        "grounded",
        "trace_id",
    }
    assert ans["grounded"] is True
    assert "$75" in ans["answer"]
    assert ans["citations"][0]["doc_id"] == "hr_travel_policy"
    assert ans["citations"][0]["ref"] == 1
    assert ans["trace_id"].startswith("tr_")

    # Verify full trace recorded on disk and in memory
    trace = engine.get_trace(ans["trace_id"])
    assert trace is not None
    assert trace["access_filters"]["user_role"] == "employee"
    assert "semantic_score" in trace["retrieved_chunks"][0]
    assert "bm25_score" in trace["retrieved_chunks"][0]
    assert "total_ms" in trace["latency_ms"]
    assert (tmp_path / "traces" / f"{ans['trace_id']}.json").exists()

    # Refusal for permission trap (never reveals restricted doc exists)
    refusal = engine.answer("What was Q3 revenue?", user_role="intern")
    assert refusal["grounded"] is False
    assert refusal["citations"] == []
    assert refusal["answer"] == REFUSAL_TEXT
    assert "restricted" not in refusal["answer"].lower()


def test_qa_engine_with_cohere_llm_client(tmp_path: Path) -> None:
    pipeline = RAGPipeline(in_memory=True)
    pipeline.ingest_directory(DOCS_DIR)

    captured_prompts: list[str] = []

    class _FakeCohere:
        def chat(self, **kwargs):
            captured_prompts.append(kwargs["messages"][1]["content"])
            return SimpleNamespace(
                message=SimpleNamespace(
                    content=[
                        SimpleNamespace(
                            type="text",
                            text=json.dumps(
                                {
                                    "grounded": True,
                                    "answer": "Employees can claim up to $75 per day for meals [1].",
                                    "cited_refs": [1],
                                }
                            ),
                        )
                    ]
                )
            )

    engine = QAEngine(
        pipeline=pipeline,
        trace_dir=tmp_path / "traces",
        provider="cohere",
        use_llm=True,
        client=_FakeCohere(),
    )

    res = engine.answer("What is the daily meal limit when travelling?", user_role="employee")
    assert res["grounded"] is True
    assert res["citations"][0]["doc_id"] == "hr_travel_policy"
    assert len(captured_prompts) == 1

    # Permission trap MUST block before calling the LLM if no relevant allowed doc passes gate
    trap = engine.answer("What was Q3 revenue?", user_role="intern")
    assert trap["grounded"] is False
    assert len(captured_prompts) == 1  # LLM was NOT even called!


def test_eval_thresholds_fail_on_leak_or_drop() -> None:
    bad_leak = {
        "recall_at_k": 1.0,
        "mrr": 1.0,
        "answer_correctness": 1.0,
        "citation_accuracy": 1.0,
        "faithfulness": 1.0,
        "permission_leak_count": 1,
        "permission_leak_rate": 0.0333,
    }
    failures = check_thresholds(bad_leak)
    assert len(failures) == 1
    assert "Permission leak detected" in failures[0]
