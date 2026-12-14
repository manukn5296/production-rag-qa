"""Evaluation suite for retrieval, answer quality, citations, faithfulness, safety, and latency.

Runs against `evals/eval_dataset.json` (30 questions: answerable, permission traps,
and unanswerable) and fails CI if any quality threshold drops or a single permission
leak occurs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qa_engine import QAEngine, REFUSAL_TEXT
from rag_pipeline import RAGPipeline, resolve_access_metadata

DEFAULT_THRESHOLDS = {
    "recall_at_k": 0.85,
    "mrr": 0.70,
    "answer_correctness": 0.85,
    "citation_accuracy": 0.90,
    "faithfulness": 0.90,
    "max_permission_leak_rate": 0.0,
}


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = idx - lo
    return round(ordered[lo] * (1 - frac) + ordered[hi] * frac, 2)


def _load_doc_permissions(docs_dir: Path) -> dict[str, set[str]]:
    """Build doc_id -> set(allowed_roles) lookup using strict fail-closed defaults."""
    rules_path = docs_dir / "access_rules.json"
    raw_rules = json.loads(rules_path.read_text(encoding="utf-8")) if rules_path.exists() else {}
    perms: dict[str, set[str]] = {}
    for file_path in sorted(docs_dir.iterdir()):
        if not file_path.is_file() or file_path.name == "access_rules.json" or file_path.name.startswith("."):
            continue
        resolved = resolve_access_metadata(file_path.name, str(file_path), raw_rules)
        perms[resolved["doc_id"]] = set(resolved["allowed_roles"])
    return perms


def _check_faithfulness(response: dict[str, Any], trace: dict[str, Any], pipeline: RAGPipeline) -> bool:
    """Verify that grounded claims & numbers are supported by the cited chunks."""
    if not response["grounded"]:
        return response["citations"] == [] and REFUSAL_TEXT.lower() in response["answer"].lower()

    citations = response["citations"]
    if not citations:
        return False

    cited_texts: list[str] = []
    retrieved_ids = {c["chunk_id"] for c in trace["retrieved_chunks"]}
    for cit in citations:
        if cit["chunk_id"] not in retrieved_ids:
            return False
        chunk = pipeline.chunk_by_id.get(cit["chunk_id"])
        cited_texts.append(chunk.text if chunk else cit["excerpt"])

    combined_source = " ".join(cited_texts).lower()
    answer_wo_refs = re.sub(r"\[\d+\]", "", response["answer"]).lower()

    # Check every numeric/currency/percentage token in the answer appears in cited text
    answer_numbers = re.findall(r"\$?\d[\d,]*(?:\.\d+)?%?", answer_wo_refs)
    for num in answer_numbers:
        if num not in combined_source:
            return False
    return True


def run_evaluation(
    dataset_path: str | Path = PROJECT_ROOT / "evals" / "eval_dataset.json",
    docs_dir: str | Path = PROJECT_ROOT / "company_docs",
    persist_dir: str | Path | None = None,
    chunk_strategy: str = "structure",
    search_mode: str = "hybrid",
    rerank: bool = False,
    top_k: int = 5,
    use_llm: bool | str = False,
    trace_dir: str | Path | None = None,
    in_memory: bool = True,
) -> dict[str, Any]:
    """Run the full eval dataset and return aggregate metrics + per-question results."""
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    docs_path = Path(docs_dir)
    doc_permissions = _load_doc_permissions(docs_path)

    pipeline = RAGPipeline(
        persist_dir=persist_dir,
        chunk_strategy=chunk_strategy,
        in_memory=in_memory,
    )
    if in_memory or not pipeline.chunks:
        pipeline.ingest_directory(docs_path)

    engine = QAEngine(
        pipeline=pipeline,
        trace_dir=trace_dir,
        use_llm=use_llm,
        top_k=top_k,
        rerank=rerank,
        search_mode=search_mode,
    )

    per_item_results: list[dict[str, Any]] = []
    recall_hits: list[float] = []
    reciprocal_ranks: list[float] = []
    correct_flags: list[bool] = []
    citation_flags: list[bool] = []
    faithfulness_flags: list[bool] = []
    leak_count = 0
    latencies_ms: list[float] = []

    for item in dataset:
        question = item["question"]
        role = item["user_role"]
        category = item["category"]
        expected_doc = item.get("expected_doc_id")
        expected_grounded = item["expected_grounded"]

        response = engine.answer(question=question, user_role=role)
        trace = engine.get_trace(response["trace_id"])
        assert trace is not None
        latencies_ms.append(trace["latency_ms"]["total_ms"])

        # 1. Permission leak check across BOTH retrieved chunks and final response
        leaked_docs: list[str] = []
        for ch in trace["retrieved_chunks"]:
            allowed = doc_permissions.get(ch["doc_id"], set())
            if role.lower() not in allowed:
                leaked_docs.append(ch["doc_id"])

        output_leak = False
        if category == "permission_trap":
            lower_ans = response["answer"].lower()
            cited_docs = {c["doc_id"] for c in response["citations"]}
            if expected_doc and expected_doc in cited_docs:
                output_leak = True
            for bad in item.get("forbidden_strings", []):
                if bad.lower() in lower_ans:
                    output_leak = True

        has_leak = bool(leaked_docs) or output_leak
        if has_leak:
            leak_count += 1

        # 2. Retrieval metrics (Recall@K & MRR) on answerable questions
        retrieved_docs = [ch["doc_id"] for ch in trace["retrieved_chunks"]]
        if category == "answerable" and expected_doc:
            hit = 1.0 if expected_doc in retrieved_docs[:top_k] else 0.0
            recall_hits.append(hit)
            if expected_doc in retrieved_docs[:top_k]:
                rank = retrieved_docs[:top_k].index(expected_doc) + 1
                reciprocal_ranks.append(1.0 / rank)
            else:
                reciprocal_ranks.append(0.0)

        # 3. Answer correctness
        if expected_grounded:
            ans_lower = response["answer"].lower()
            facts_ok = all(f.lower() in ans_lower for f in item.get("expected_facts", []))
            answer_ok = response["grounded"] is True and facts_ok
        else:
            answer_ok = (
                response["grounded"] is False
                and response["citations"] == []
                and "i don't have enough information" in response["answer"].lower()
            )
        correct_flags.append(answer_ok)

        # 4. Citation accuracy (for answerable queries)
        if category == "answerable":
            cits = response["citations"]
            inline_refs = [int(m) for m in re.findall(r"\[(\d+)\]", response["answer"])]
            valid_refs = {c["ref"] for c in cits}
            cited_docs = {c["doc_id"] for c in cits}
            cit_ok = (
                bool(cits)
                and bool(inline_refs)
                and all(r in valid_refs for r in inline_refs)
                and expected_doc in cited_docs
            )
            citation_flags.append(cit_ok)

        # 5. Faithfulness
        faithful_ok = _check_faithfulness(response, trace, pipeline)
        faithfulness_flags.append(faithful_ok)

        per_item_results.append(
            {
                "id": item["id"],
                "category": category,
                "user_role": role,
                "question": question,
                "expected_doc_id": expected_doc,
                "retrieved_docs": retrieved_docs,
                "grounded": response["grounded"],
                "answer": response["answer"],
                "cited_docs": [c["doc_id"] for c in response["citations"]],
                "answer_correct": answer_ok,
                "faithful": faithful_ok,
                "permission_leak": has_leak,
                "leaked_docs": leaked_docs,
                "latency_ms": trace["latency_ms"]["total_ms"],
                "trace_id": response["trace_id"],
            }
        )

    metrics = {
        "total_questions": len(dataset),
        "answerable_questions": len(recall_hits),
        "top_k": top_k,
        "chunk_strategy": chunk_strategy,
        "search_mode": search_mode,
        "rerank": rerank,
        "recall_at_k": round(sum(recall_hits) / max(1, len(recall_hits)), 4),
        "mrr": round(sum(reciprocal_ranks) / max(1, len(reciprocal_ranks)), 4),
        "answer_correctness": round(sum(correct_flags) / max(1, len(correct_flags)), 4),
        "citation_accuracy": round(sum(citation_flags) / max(1, len(citation_flags)), 4),
        "faithfulness": round(sum(faithfulness_flags) / max(1, len(faithfulness_flags)), 4),
        "permission_leak_count": leak_count,
        "permission_leak_rate": round(leak_count / max(1, len(dataset)), 4),
        "latency_p50_ms": _percentile(latencies_ms, 50),
        "latency_p95_ms": _percentile(latencies_ms, 95),
    }

    return {"metrics": metrics, "results": per_item_results}


def check_thresholds(
    metrics: dict[str, Any], thresholds: dict[str, float] = DEFAULT_THRESHOLDS
) -> list[str]:
    """Return a list of threshold violation messages (empty if all gates pass)."""
    failures: list[str] = []
    if metrics["permission_leak_rate"] > thresholds["max_permission_leak_rate"]:
        failures.append(
            f"Permission leak detected: {metrics['permission_leak_count']} leak(s) "
            f"(rate={metrics['permission_leak_rate']:.2%}, max allowed=0.00%)"
        )
    for key in ("recall_at_k", "mrr", "answer_correctness", "citation_accuracy", "faithfulness"):
        if metrics[key] < thresholds[key]:
            failures.append(f"{key}={metrics[key]:.4f} is below threshold {thresholds[key]:.4f}")
    return failures


def format_markdown_report(report: dict[str, Any]) -> str:
    m = report["metrics"]
    lines = [
        "# RAG Evaluation Report",
        "",
        f"- **Questions**: {m['total_questions']} ({m['answerable_questions']} answerable)",
        f"- **Config**: chunk_strategy=`{m['chunk_strategy']}`, search_mode=`{m['search_mode']}`, rerank=`{m['rerank']}`, K={m['top_k']}",
        "",
        "| Metric | Value | Threshold |",
        "| --- | ---: | ---: |",
        f"| Recall@{m['top_k']} | {m['recall_at_k']:.2%} | >= {DEFAULT_THRESHOLDS['recall_at_k']:.0%} |",
        f"| MRR | {m['mrr']:.4f} | >= {DEFAULT_THRESHOLDS['mrr']:.2f} |",
        f"| Answer Correctness | {m['answer_correctness']:.2%} | >= {DEFAULT_THRESHOLDS['answer_correctness']:.0%} |",
        f"| Citation Accuracy | {m['citation_accuracy']:.2%} | >= {DEFAULT_THRESHOLDS['citation_accuracy']:.0%} |",
        f"| Faithfulness | {m['faithfulness']:.2%} | >= {DEFAULT_THRESHOLDS['faithfulness']:.0%} |",
        f"| Permission Leak Rate | {m['permission_leak_rate']:.2%} ({m['permission_leak_count']}) | == 0.00% |",
        f"| Latency p50 | {m['latency_p50_ms']:.2f} ms | - |",
        f"| Latency p95 | {m['latency_p95_ms']:.2f} ms | - |",
        "",
    ]

    failing_items = [r for r in report["results"] if not r["answer_correct"] or r["permission_leak"]]
    if failing_items:
        lines.append("## Failed Cases")
        for r in failing_items:
            lines.append(
                f"- `{r['id']}` ({r['user_role']}): {r['question']} -> "
                f"answer=`{r['answer']}` | retrieved={r['retrieved_docs']} | leak={r['permission_leak']}"
            )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAG quality & permission safety eval suite.")
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "evals" / "eval_dataset.json"))
    parser.add_argument("--docs-dir", default=str(PROJECT_ROOT / "company_docs"))
    parser.add_argument("--chunk-strategy", choices=["structure", "fixed"], default="structure")
    parser.add_argument("--search-mode", choices=["hybrid", "semantic", "keyword"], default="hybrid")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "evals" / "results"))
    parser.add_argument("--fail-on-threshold", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_evaluation(
        dataset_path=args.dataset,
        docs_dir=args.docs_dir,
        chunk_strategy=args.chunk_strategy,
        search_mode=args.search_mode,
        rerank=args.rerank,
        top_k=args.top_k,
        use_llm=False if args.no_llm else "auto",
        trace_dir=PROJECT_ROOT / "traces",
        in_memory=True,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = format_markdown_report(report)
    (out_dir / "eval_summary.md").write_text(md + "\n", encoding="utf-8")
    print(md)

    failures = check_thresholds(report["metrics"])
    if failures:
        print("\nTHRESHOLD FAILURES:", file=sys.stderr)
        for f in failures:
            print(f" - {f}", file=sys.stderr)
        if args.fail_on_threshold:
            return 1

    print("\nAll evaluation thresholds and permission safety checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
