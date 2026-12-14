"""Part B: Permission-Aware Grounded QA Engine with Citations and End-to-End Tracing.

Consumes `RAGPipeline` to enforce role-based access control inside retrieval
before any document text reaches the model, produces answers with inline `[1]`
citations mapped to `doc_id` and `chunk_id`, declines safely when evidence is
missing or restricted, and records a full trace (`trace_id`) for every query.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import uuid

from dotenv import load_dotenv

from rag_pipeline import PROJECT_ROOT, RAGPipeline, _tokenize

REFUSAL_TEXT = "I don't have enough information to answer that."

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "get", "have", "how", "i", "in", "is", "it", "many",
    "may", "much", "of", "on", "or", "our", "per", "the", "their", "they",
    "this", "to", "up", "was", "we", "what", "when", "where", "which",
    "who", "will", "with", "would",
}

QA_SYSTEM_PROMPT = """You are an enterprise policy & document QA assistant.

Rules you MUST follow strictly:
1. Answer ONLY using the numbered source excerpts provided below.
2. Cite sources inline after every factual claim using bracket numbers like [1] or [1][2].
3. If the provided sources do NOT contain enough information to answer the question, reply with grounded=false and answer="I don't have enough information to answer that.".
4. Never extrapolate, guess, or mention documents that are not in the numbered sources.

Respond ONLY with valid JSON matching this schema:
{
  "grounded": true,
  "answer": "Concise factual answer with inline citations like [1].",
  "cited_refs": [1]
}"""


def _build_qa_prompt(question: str, chunks: list[dict[str, Any]]) -> str:
    """Format retrieved, permission-filtered chunks into a numbered QA prompt."""
    if not chunks:
        return f"Question: {question}\n\nSources: (none available)"

    source_blocks = []
    for idx, ch in enumerate(chunks, start=1):
        source_blocks.append(
            f"[{idx}] doc_id={ch['doc_id']} | chunk_id={ch['chunk_id']} | "
            f"title={ch['title']} | section={ch['heading_path']}\n{ch['text']}"
        )
    sources_text = "\n\n".join(source_blocks)
    return (
        f"Question: {question}\n\n"
        f"Sources:\n{sources_text}\n\n"
        "Return JSON only:"
    )


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse JSON from an LLM response, handling optional markdown fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def _parse_pipe_row(line: str) -> list[str]:
    """Split a Markdown pipe-table row into trimmed cell strings."""
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _split_candidate_units(text: str) -> list[str]:
    """Split a chunk into sentences and header-enriched markdown table data rows."""
    lines = text.splitlines()
    units: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        stripped = lines[i].strip()
        if not stripped:
            i += 1
            continue

        if stripped.startswith("|") and "|" in stripped[1:]:
            table_rows: list[str] = []
            while i < n and lines[i].strip().startswith("|"):
                table_rows.append(lines[i].strip())
                i += 1

            headers: list[str] = []
            for row_idx, row_line in enumerate(table_rows):
                if re.fullmatch(r"[\|\s\-:]+", row_line):
                    continue
                # Detect header row when immediately followed by a | --- | separator
                if (
                    row_idx + 1 < len(table_rows)
                    and re.fullmatch(r"[\|\s\-:]+", table_rows[row_idx + 1])
                ):
                    headers = _parse_pipe_row(row_line)
                    continue

                cells = _parse_pipe_row(row_line)
                if headers and len(headers) == len(cells):
                    paired = [f"{h}: {c}" for h, c in zip(headers, cells) if c]
                    units.append(" | ".join(paired))
                else:
                    units.append(row_line)
            continue

        sentences = re.split(r"(?<=[.!?])\s+", stripped)
        for sent in sentences:
            s = sent.strip()
            if s:
                units.append(s)
        i += 1

    return units


class QAEngine:
    """Permission-aware, citation-enforcing, fully traced QA engine."""

    def __init__(
        self,
        pipeline: RAGPipeline | None = None,
        persist_dir: str | Path = PROJECT_ROOT / "chroma_db",
        trace_dir: str | Path | None = PROJECT_ROOT / "traces",
        provider: str | None = None,
        model: str | None = None,
        use_llm: bool | str = "auto",
        min_semantic_score: float = 0.32,
        top_k: int = 5,
        rerank: bool = False,
        search_mode: str = "hybrid",
        client: Any | None = None,
    ) -> None:
        load_dotenv()
        self.pipeline = pipeline or RAGPipeline(persist_dir=persist_dir)
        self.trace_dir = Path(trace_dir) if trace_dir is not None else None
        if self.trace_dir is not None:
            self.trace_dir.mkdir(parents=True, exist_ok=True)

        self.min_semantic_score = min_semantic_score
        self.top_k = top_k
        self.rerank = rerank
        self.search_mode = search_mode
        self.traces: dict[str, dict[str, Any]] = {}

        self.provider, self.model, self.client = self._resolve_llm(
            provider=provider, model=model, use_llm=use_llm, injected_client=client
        )

    @staticmethod
    def _resolve_llm(
        provider: str | None,
        model: str | None,
        use_llm: bool | str,
        injected_client: Any | None,
    ) -> tuple[str, str, Any | None]:
        if use_llm is False:
            return "extractive", "extractive-grounded", None

        chosen = (provider or os.getenv("LLM_PROVIDER", "")).strip().lower()
        if injected_client is not None:
            prov = chosen or "cohere"
            default_model = (
                "command-a-03-2025"
                if prov == "cohere"
                else ("gpt-4o-mini" if prov == "openai" else "claude-sonnet-4-20250514")
            )
            return prov, model or default_model, injected_client

        if chosen == "cohere" or (not chosen and os.getenv("COHERE_API_KEY")):
            key = os.getenv("COHERE_API_KEY")
            if key:
                from cohere import ClientV2

                return "cohere", model or os.getenv("COHERE_MODEL", "command-a-03-2025"), ClientV2(api_key=key)

        if chosen == "openai" or (not chosen and os.getenv("OPENAI_API_KEY")):
            key = os.getenv("OPENAI_API_KEY")
            if key:
                from openai import OpenAI

                return "openai", model or os.getenv("OPENAI_MODEL", "gpt-4o-mini"), OpenAI(api_key=key)

        if chosen == "anthropic" or (not chosen and os.getenv("ANTHROPIC_API_KEY")):
            key = os.getenv("ANTHROPIC_API_KEY")
            if key:
                from anthropic import Anthropic

                return (
                    "anthropic",
                    model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
                    Anthropic(api_key=key),
                )

        if use_llm is True:
            raise EnvironmentError(
                "use_llm=True requested, but no COHERE_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY is set."
            )

        return "extractive", "extractive-grounded", None

    def _call_llm(self, prompt: str) -> str:
        """Invoke the configured LLM backend and return raw response text."""
        if self.provider == "cohere":
            resp = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": QA_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
            )
            blocks = getattr(resp.message, "content", None) or []
            if isinstance(blocks, str):
                return blocks
            return "\n".join(b.text for b in blocks if getattr(b, "text", None)).strip()

        if self.provider == "openai":
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": QA_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
            )
            return (resp.choices[0].message.content or "").strip()

        if self.provider == "anthropic":
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=QA_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            return "\n".join(
                b.text for b in resp.content if getattr(b, "type", None) == "text"
            ).strip()

        raise RuntimeError(f"Unsupported LLM provider: {self.provider}")

    def _extractive_generate(
        self, question: str, chunks: list[dict[str, Any]]
    ) -> tuple[bool, str, list[int]]:
        """Deterministic grounded answer synthesizer used when no external LLM key is active."""
        q_tokens = [t for t in _tokenize(question) if t not in STOPWORDS]
        q_token_set = set(q_tokens)
        q_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", question))

        scored_units: list[tuple[float, int, str, dict[str, Any]]] = []
        for ref_idx, ch in enumerate(chunks, start=1):
            units = _split_candidate_units(ch["text"])
            if not units:
                continue

            # Embed question and candidate units together for crisp sentence matching
            vectors = self.pipeline.embedder.embed([question, *units])
            q_vec = vectors[0]

            for u_text, u_vec in zip(units, vectors[1:]):
                cos_sim = sum(a * b for a, b in zip(q_vec, u_vec))
                u_tokens = set(_tokenize(f"{ch['heading_path']} {u_text}")) - STOPWORDS
                overlap = len(q_token_set & u_tokens) / max(1, len(q_token_set))

                # Penalize year/quarter mismatches (e.g., asking Q4 2027 when text only has Q4 2026)
                u_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", u_text))
                num_penalty = 0.0
                for qn in q_numbers:
                    if len(qn) == 4 and qn.startswith("20") and qn not in u_nums:
                        num_penalty += 0.25

                combined = 0.65 * cos_sim + 0.35 * overlap - num_penalty
                if not u_text.startswith("|"):
                    combined += 0.03
                scored_units.append((combined, ref_idx, u_text, ch))

        if not scored_units:
            return False, REFUSAL_TEXT, []

        scored_units.sort(key=lambda item: item[0], reverse=True)
        best_score, best_ref, best_unit, best_chunk = scored_units[0]

        # Check lexical anchor coverage: at least one meaningful non-generic token or strong semantic match
        best_tokens = set(_tokenize(f"{best_chunk['heading_path']} {best_unit}")) - STOPWORDS
        meaningful_hits = len(q_token_set & best_tokens)
        if best_score < 0.34 or (q_token_set and meaningful_hits == 0):
            return False, REFUSAL_TEXT, []

        # If a specific 4-digit year was asked, require it to appear in the chosen chunk
        for qn in q_numbers:
            if len(qn) == 4 and qn.startswith("20") and qn not in best_chunk["text"]:
                return False, REFUSAL_TEXT, []

        # Include a second complementary sentence from the same or next chunk if tightly relevant
        chosen_parts: list[str] = []
        cited_refs: list[int] = []

        if best_unit.startswith("|"):
            chosen_parts.append(f"Relevant table entry: {best_unit} [{best_ref}].")
        else:
            clean_unit = best_unit.rstrip(".")
            chosen_parts.append(f"{clean_unit} [{best_ref}].")
        cited_refs.append(best_ref)

        for score, ref_idx, u_text, _ in scored_units[1:4]:
            if ref_idx not in cited_refs and score >= max(0.48, best_score - 0.06):
                clean_extra = u_text.rstrip(".")
                if not u_text.startswith("|"):
                    chosen_parts.append(f"{clean_extra} [{ref_idx}].")
                    cited_refs.append(ref_idx)
                    break

        return True, " ".join(chosen_parts), cited_refs

    def _build_citations(
        self, answer_text: str, cited_refs: list[int], chunks: list[dict[str, Any]]
    ) -> tuple[str, list[dict[str, Any]]]:
        """Map cited `[n]` indices to sequential `[1]..[m]` structured citations."""
        citations: list[dict[str, Any]] = []
        old_to_new: dict[int, int] = {}
        for ref in cited_refs:
            if not isinstance(ref, int) or ref < 1 or ref > len(chunks) or ref in old_to_new:
                continue
            new_ref = len(citations) + 1
            old_to_new[ref] = new_ref
            ch = chunks[ref - 1]
            excerpt = re.sub(r"\s+", " ", ch["text"]).strip()
            if len(excerpt) > 240:
                excerpt = excerpt[:237] + "..."
            citations.append(
                {
                    "ref": new_ref,
                    "doc_id": ch["doc_id"],
                    "title": ch["title"],
                    "chunk_id": ch["chunk_id"],
                    "excerpt": excerpt,
                }
            )

        def _replace_ref(match: re.Match[str]) -> str:
            old = int(match.group(1))
            return f"[{old_to_new[old]}]" if old in old_to_new else ""

        renumbered_answer = re.sub(r"\[(\d+)\]", _replace_ref, answer_text).strip()
        renumbered_answer = re.sub(r"\s+([.,;:])", r"\1", renumbered_answer)
        return renumbered_answer, citations

    def _record_trace(self, trace: dict[str, Any]) -> None:
        trace_id = trace["trace_id"]
        self.traces[trace_id] = trace
        if self.trace_dir is not None:
            (self.trace_dir / f"{trace_id}.json").write_text(
                json.dumps(trace, indent=2), encoding="utf-8"
            )
            with (self.trace_dir / "traces.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(trace) + "\n")

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        """Retrieve a recorded trace by `trace_id` from memory or disk."""
        if trace_id in self.traces:
            return self.traces[trace_id]
        if self.trace_dir is not None:
            path = self.trace_dir / f"{trace_id}.json"
            if path.exists():
                return json.loads(path.read_text(encoding="utf-8"))
        return None

    def answer(self, question: str, user_role: str) -> dict[str, Any]:
        """Answer `question` strictly within `user_role`'s permitted documents."""
        t_start = time.perf_counter()
        trace_id = f"tr_{uuid.uuid4().hex[:6]}"

        # 1. Permission-filtered hybrid retrieval BEFORE any text reaches the model
        retrieval = self.pipeline.retrieve(
            query=question,
            user_role=user_role,
            top_k=self.top_k,
            mode=self.search_mode,
            rerank=self.rerank,
        )
        chunks = retrieval["results"]
        access_filter = retrieval["access_filter"]
        retrieval_timings = retrieval["timings_ms"]

        t_prompt_start = time.perf_counter()
        prompt = _build_qa_prompt(question, chunks)
        prompt_build_ms = round((time.perf_counter() - t_prompt_start) * 1000, 3)

        # 2. Confidence / relevance gate before generation
        t_gen_start = time.perf_counter()
        max_sem = max((c["semantic_score"] for c in chunks), default=0.0)
        if not chunks or max_sem < self.min_semantic_score:
            grounded = False
            answer_text = REFUSAL_TEXT
            cited_refs: list[int] = []
        elif self.client is not None:
            raw_reply = self._call_llm(prompt)
            parsed = _extract_json_object(raw_reply)
            if parsed is not None:
                grounded = bool(parsed.get("grounded", False))
                answer_text = str(parsed.get("answer") or "").strip()
                raw_refs = parsed.get("cited_refs") or []
                cited_refs = [int(r) for r in raw_refs if str(r).isdigit()]
                if not cited_refs and answer_text:
                    cited_refs = [int(m) for m in re.findall(r"\[(\d+)\]", answer_text)]
            else:
                # Fallback if model answered directly with [1] citations
                cited_refs = [int(m) for m in re.findall(r"\[(\d+)\]", raw_reply)]
                grounded = bool(cited_refs) and REFUSAL_TEXT.lower() not in raw_reply.lower()
                answer_text = raw_reply if grounded else REFUSAL_TEXT
        else:
            grounded, answer_text, cited_refs = self._extractive_generate(question, chunks)

        generation_ms = round((time.perf_counter() - t_gen_start) * 1000, 3)

        # 3. Post-process & enforce strict citation invariant
        t_post_start = time.perf_counter()
        if grounded:
            answer_text, citations = self._build_citations(answer_text, cited_refs, chunks)
        else:
            citations = []
        if not grounded or not citations or not answer_text:
            grounded = False
            answer_text = REFUSAL_TEXT
            citations = []

        response = {
            "question": question,
            "user_role": (user_role or "").strip().lower(),
            "answer": answer_text,
            "citations": citations,
            "grounded": grounded,
            "trace_id": trace_id,
        }
        postprocess_ms = round((time.perf_counter() - t_post_start) * 1000, 3)
        total_ms = round((time.perf_counter() - t_start) * 1000, 3)

        trace_record = {
            "trace_id": trace_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "user_role": response["user_role"],
            "access_filters": access_filter,
            "retrieved_chunks": [
                {
                    "chunk_id": ch["chunk_id"],
                    "doc_id": ch["doc_id"],
                    "title": ch["title"],
                    "heading_path": ch["heading_path"],
                    "sensitivity": ch["sensitivity"],
                    "semantic_score": ch["semantic_score"],
                    "bm25_score": ch["bm25_score"],
                    "rrf_score": ch["rrf_score"],
                    "rerank_score": ch["rerank_score"],
                    "final_score": ch["final_score"],
                }
                for ch in chunks
            ],
            "prompt": prompt,
            "model": self.model,
            "answer": response["answer"],
            "citations": response["citations"],
            "grounded": response["grounded"],
            "latency_ms": {
                "retrieval_ms": retrieval_timings["total_retrieval_ms"],
                "retrieval_breakdown": retrieval_timings,
                "prompt_build_ms": prompt_build_ms,
                "generation_ms": generation_ms,
                "postprocess_ms": postprocess_ms,
                "total_ms": total_ms,
            },
        }
        self._record_trace(trace_record)
        return response


def answer_question(
    question: str,
    user_role: str,
    persist_dir: str | Path = PROJECT_ROOT / "chroma_db",
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience entrypoint for single-call QA."""
    engine = QAEngine(persist_dir=persist_dir, **kwargs)
    return engine.answer(question=question, user_role=user_role)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask a permission-aware RAG question.")
    parser.add_argument("--question", "-q", required=True, help="Question to ask.")
    parser.add_argument(
        "--role",
        "-r",
        default="employee",
        help="Caller role (intern, employee, manager, finance, hr, legal, engineering, executive).",
    )
    parser.add_argument(
        "--persist-dir",
        default=str(PROJECT_ROOT / "chroma_db"),
        help="ChromaDB persistence directory.",
    )
    parser.add_argument(
        "--provider",
        choices=["cohere", "openai", "anthropic"],
        default=None,
        help="Optional LLM provider override.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Use deterministic extractive grounded synthesis instead of external LLM API.",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Enable post-RRF reranking step.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    engine = QAEngine(
        persist_dir=args.persist_dir,
        provider=args.provider,
        use_llm=False if args.no_llm else "auto",
        rerank=args.rerank,
    )
    result = engine.answer(question=args.question, user_role=args.role)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
