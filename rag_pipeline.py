"""Part A: Structure-Aware Document Ingestion, Access-Controlled Vector DB, and Hybrid Search.

Uses Milestone 1 file system tools (`fs_tools.list_files` and `fs_tools.read_file`)
to load PDF, DOCX, TXT, and Markdown documents, chunks them by document structure
(headings, sections, atomic tables), attaches RBAC metadata (defaulting undeclared
documents to `restricted`), stores embeddings in ChromaDB, and performs
permission-filtered hybrid search (ChromaDB semantic + BM25 + Reciprocal Rank Fusion).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable

import chromadb
from rank_bm25 import BM25Okapi

from fs_tools import SUPPORTED_EXTENSIONS, list_files, read_file

ALL_ROLES: tuple[str, ...] = (
    "intern",
    "employee",
    "manager",
    "finance",
    "hr",
    "legal",
    "engineering",
    "executive",
)

DEFAULT_RESTRICTED_SENSITIVITY = "restricted"
DEFAULT_RESTRICTED_ROLES: list[str] = ["executive"]

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_HF_CACHE = PROJECT_ROOT / ".hf_cache"
if LOCAL_HF_CACHE.exists() and not os.environ.get("HF_HOME"):
    os.environ["HF_HOME"] = str(LOCAL_HF_CACHE)


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 keyword indexing and search."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _is_heading_line(line: str) -> tuple[int, str] | None:
    """Detect Markdown headings (`# Title`) or standalone PDF/TXT section headers."""
    stripped = line.strip()
    if not stripped or stripped.startswith("|") or stripped.startswith("- "):
        return None

    md_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
    if md_match:
        return len(md_match.group(1)), md_match.group(2).strip()

    # Heuristic for PDF/TXT headings: short standalone Title/Upper line without terminal period
    if (
        3 <= len(stripped) <= 80
        and len(stripped.split()) <= 10
        and not stripped.endswith((".", "?", "!", ",", ";", ":"))
        and not re.match(r"^\d+[.)]\s", stripped)
        and not stripped.startswith("*")
    ):
        words = [w for w in re.split(r"\s+", stripped) if w]
        alpha_words = [w for w in words if re.search(r"[A-Za-z]", w)]
        if alpha_words:
            cap_ratio = sum(1 for w in alpha_words if w[0].isupper()) / len(alpha_words)
            if cap_ratio >= 0.7:
                return 2, stripped
    return None


def _split_into_blocks(text: str) -> list[tuple[str, str]]:
    """Split text into typed blocks: ('heading', ...), ('table', ...), or ('paragraph', ...)."""
    lines = text.splitlines()
    blocks: list[tuple[str, str]] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        # 1. Markdown/pipe table block (keep entire table intact)
        if stripped.startswith("|") and "|" in stripped[1:]:
            table_lines = [stripped]
            i += 1
            while i < n and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            blocks.append(("table", "\n".join(table_lines)))
            continue

        # 2. Heading line
        heading = _is_heading_line(stripped)
        if heading is not None:
            level, title = heading
            blocks.append(("heading", f"{level}::{title}"))
            i += 1
            continue

        # 3. Regular paragraph (accumulate until blank line, heading, or table)
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if not nxt or (nxt.startswith("|") and "|" in nxt[1:]) or _is_heading_line(nxt):
                break
            para_lines.append(nxt)
            i += 1
        blocks.append(("paragraph", " ".join(para_lines)))

    return blocks


@dataclass
class DocumentChunk:
    """Single indexed document chunk with structural and RBAC metadata."""

    chunk_id: str
    doc_id: str
    title: str
    department: str
    sensitivity: str
    allowed_roles: list[str]
    heading_path: str
    chunk_index: int
    source_path: str
    text: str
    chunk_strategy: str = "structure"

    def to_chroma_metadata(self) -> dict[str, Any]:
        """Serialize scalar + per-role boolean metadata for ChromaDB pre-filtering."""
        meta: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "department": self.department,
            "sensitivity": self.sensitivity,
            "allowed_roles": ",".join(self.allowed_roles),
            "heading_path": self.heading_path,
            "chunk_index": self.chunk_index,
            "source_path": self.source_path,
            "chunk_strategy": self.chunk_strategy,
        }
        allowed_set = set(self.allowed_roles)
        for role in ALL_ROLES:
            meta[f"allow_{role}"] = role in allowed_set
        return meta


def resolve_access_metadata(
    filename: str,
    filepath: str,
    access_rules: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Resolve RBAC metadata for a document, defaulting to most restrictive when undeclared."""
    stem = Path(filename).stem
    raw = access_rules.get(filename) or access_rules.get(stem) or {}

    declared_roles = raw.get("allowed_roles")
    declared_sensitivity = raw.get("sensitivity")

    # Security invariant: undeclared or empty access rules NEVER default to public.
    if not raw or not declared_roles or not declared_sensitivity:
        allowed_roles = list(DEFAULT_RESTRICTED_ROLES)
        sensitivity = DEFAULT_RESTRICTED_SENSITIVITY
    else:
        allowed_roles = [r.strip().lower() for r in declared_roles if r.strip().lower() in ALL_ROLES]
        if not allowed_roles:
            allowed_roles = list(DEFAULT_RESTRICTED_ROLES)
            sensitivity = DEFAULT_RESTRICTED_SENSITIVITY
        else:
            sensitivity = str(declared_sensitivity).strip().lower()

    return {
        "doc_id": str(raw.get("doc_id") or stem),
        "title": str(raw.get("title") or stem.replace("_", " ").title()),
        "department": str(raw.get("department") or "restricted").lower(),
        "sensitivity": sensitivity,
        "allowed_roles": allowed_roles,
        "source_path": filepath,
    }


def chunk_document_structured(
    content: str,
    doc_meta: dict[str, Any],
    max_chunk_chars: int = 900,
) -> list[DocumentChunk]:
    """Chunk text by headings, sections, and atomic tables with heading_path metadata."""
    blocks = _split_into_blocks(content)
    doc_title = doc_meta["title"]

    heading_stack: list[tuple[int, str]] = []
    # Group body blocks per active heading_path
    sections: list[tuple[str, list[tuple[str, str]]]] = []
    current_path = doc_title
    current_blocks: list[tuple[str, str]] = []

    for b_type, b_val in blocks:
        if b_type == "heading":
            if current_blocks:
                sections.append((current_path, current_blocks))
                current_blocks = []
            level_str, h_title = b_val.split("::", 1)
            level = int(level_str)
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            # Avoid duplicating doc title at top of path if H1 matches title
            if level == 1 and h_title.lower() == doc_title.lower():
                heading_stack = [(1, h_title)]
            else:
                if not heading_stack:
                    heading_stack.append((1, doc_title))
                heading_stack.append((level, h_title))
            current_path = " > ".join(item[1] for item in heading_stack)
        else:
            current_blocks.append((b_type, b_val))

    if current_blocks:
        sections.append((current_path, current_blocks))

    if not sections and content.strip():
        sections = [(doc_title, [("paragraph", content.strip())])]

    chunks: list[DocumentChunk] = []
    chunk_idx = 0

    for heading_path, sec_blocks in sections:
        buffer: list[str] = []
        buffer_len = 0

        for b_type, b_val in sec_blocks:
            # Keep tables atomic: flush current buffer before a table if adding it overflows
            if b_type == "table":
                if buffer and buffer_len + len(b_val) + 2 > max_chunk_chars:
                    chunks.append(
                        _make_chunk(doc_meta, heading_path, chunk_idx, "\n\n".join(buffer), "structure")
                    )
                    chunk_idx += 1
                    buffer = []
                    buffer_len = 0
                buffer.append(b_val)
                buffer_len += len(b_val) + 2
                if buffer_len >= max_chunk_chars:
                    chunks.append(
                        _make_chunk(doc_meta, heading_path, chunk_idx, "\n\n".join(buffer), "structure")
                    )
                    chunk_idx += 1
                    buffer = []
                    buffer_len = 0
            else:
                if buffer and buffer_len + len(b_val) + 2 > max_chunk_chars:
                    chunks.append(
                        _make_chunk(doc_meta, heading_path, chunk_idx, "\n\n".join(buffer), "structure")
                    )
                    chunk_idx += 1
                    buffer = []
                    buffer_len = 0
                buffer.append(b_val)
                buffer_len += len(b_val) + 2

        if buffer:
            chunks.append(
                _make_chunk(doc_meta, heading_path, chunk_idx, "\n\n".join(buffer), "structure")
            )
            chunk_idx += 1

    return chunks


def chunk_document_fixed(
    content: str,
    doc_meta: dict[str, Any],
    chunk_size: int = 350,
    overlap: int = 50,
) -> list[DocumentChunk]:
    """Fixed-size sliding-window chunking baseline for ablation experiments."""
    clean = content.strip()
    if not clean:
        return []

    step = max(1, chunk_size - overlap)
    chunks: list[DocumentChunk] = []
    chunk_idx = 0
    for start in range(0, len(clean), step):
        window = clean[start : start + chunk_size].strip()
        if window:
            chunks.append(
                _make_chunk(
                    doc_meta,
                    heading_path=doc_meta["title"],
                    chunk_index=chunk_idx,
                    text=window,
                    strategy="fixed",
                )
            )
            chunk_idx += 1
        if start + chunk_size >= len(clean):
            break
    return chunks


def _make_chunk(
    doc_meta: dict[str, Any],
    heading_path: str,
    chunk_index: int,
    text: str,
    strategy: str,
) -> DocumentChunk:
    doc_id = doc_meta["doc_id"]
    return DocumentChunk(
        chunk_id=f"{doc_id}:{chunk_index}",
        doc_id=doc_id,
        title=doc_meta["title"],
        department=doc_meta["department"],
        sensitivity=doc_meta["sensitivity"],
        allowed_roles=list(doc_meta["allowed_roles"]),
        heading_path=heading_path,
        chunk_index=chunk_index,
        source_path=doc_meta["source_path"],
        text=text,
        chunk_strategy=strategy,
    )


class SentenceTransformerEmbedder:
    """Wrapper around HuggingFace SentenceTransformer with offline cache support."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        try:
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:  # noqa: BLE001 - download if not yet cached locally
            self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()


class RAGPipeline:
    """Access-controlled hybrid RAG pipeline backed by ChromaDB + BM25."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        collection_name: str = "company_docs",
        embedding_model: str = "all-MiniLM-L6-v2",
        embedder: Any | None = None,
        chunk_strategy: str = "structure",
        in_memory: bool = False,
    ) -> None:
        if chunk_strategy not in {"structure", "fixed"}:
            raise ValueError("chunk_strategy must be 'structure' or 'fixed'.")

        self.chunk_strategy = chunk_strategy
        self.collection_name = collection_name
        self.embedder = embedder or SentenceTransformerEmbedder(embedding_model)

        if in_memory or persist_dir is None:
            self.persist_dir = None
            self.client = chromadb.EphemeralClient()
        else:
            self.persist_dir = Path(persist_dir)
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.persist_dir))

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # In-memory BM25 corpus aligned with ChromaDB chunks (saved to disk when persisted)
        self.chunks: list[DocumentChunk] = []
        self.chunk_by_id: dict[str, DocumentChunk] = {}
        self.bm25: BM25Okapi | None = None
        self.tokenized_corpus: list[list[str]] = []

        if self.persist_dir is not None:
            self._load_bm25_cache()

    def _bm25_cache_path(self) -> Path | None:
        if self.persist_dir is None:
            return None
        return self.persist_dir / f"{self.collection_name}_chunks.json"

    def _save_bm25_cache(self) -> None:
        cache_path = self._bm25_cache_path()
        if cache_path is None:
            return
        payload = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "title": c.title,
                "department": c.department,
                "sensitivity": c.sensitivity,
                "allowed_roles": c.allowed_roles,
                "heading_path": c.heading_path,
                "chunk_index": c.chunk_index,
                "source_path": c.source_path,
                "text": c.text,
                "chunk_strategy": c.chunk_strategy,
            }
            for c in self.chunks
        ]
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load_bm25_cache(self) -> None:
        cache_path = self._bm25_cache_path()
        if cache_path is None or not cache_path.exists():
            return
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        self.chunks = [DocumentChunk(**item) for item in raw]
        self._rebuild_bm25()

    def _rebuild_bm25(self) -> None:
        self.chunk_by_id = {c.chunk_id: c for c in self.chunks}
        self.tokenized_corpus = [
            _tokenize(f"{c.title} {c.heading_path} {c.text}") for c in self.chunks
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None

    def ingest_directory(
        self,
        docs_dir: str | Path,
        access_rules: dict[str, dict[str, Any]] | None = None,
        reset: bool = True,
        max_chunk_chars: int = 900,
    ) -> dict[str, Any]:
        """Load all supported docs via `fs_tools`, chunk, embed, and index them."""
        docs_path = Path(docs_dir)
        if access_rules is None:
            rules_file = docs_path / "access_rules.json"
            if rules_file.exists():
                access_rules = json.loads(rules_file.read_text(encoding="utf-8"))
            else:
                access_rules = {}

        listed = list_files(str(docs_path))
        if listed and "error" in listed[0]:
            raise FileNotFoundError(listed[0]["error"])

        if reset:
            try:
                self.client.delete_collection(self.collection_name)
            except Exception:  # noqa: BLE001
                pass
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self.chunks = []

        ingested_docs = 0
        new_chunks: list[DocumentChunk] = []

        for file_entry in listed:
            ext = file_entry["extension"]
            if ext not in SUPPORTED_EXTENSIONS:
                continue

            read_res = read_file(file_entry["filepath"])
            if not read_res["success"] or not read_res["content"]:
                continue

            doc_meta = resolve_access_metadata(
                filename=file_entry["name"],
                filepath=file_entry["filepath"],
                access_rules=access_rules,
            )
            if self.chunk_strategy == "structure":
                doc_chunks = chunk_document_structured(
                    read_res["content"], doc_meta, max_chunk_chars=max_chunk_chars
                )
            else:
                doc_chunks = chunk_document_fixed(read_res["content"], doc_meta)

            new_chunks.extend(doc_chunks)
            ingested_docs += 1

        if new_chunks:
            texts_to_embed = [f"{c.heading_path}\n{c.text}" for c in new_chunks]
            embeddings = self.embedder.embed(texts_to_embed)

            self.collection.upsert(
                ids=[c.chunk_id for c in new_chunks],
                embeddings=embeddings,
                documents=[c.text for c in new_chunks],
                metadatas=[c.to_chroma_metadata() for c in new_chunks],
            )
            self.chunks.extend(new_chunks)
            self._rebuild_bm25()
            self._save_bm25_cache()

        return {
            "documents_ingested": ingested_docs,
            "chunks_indexed": len(new_chunks),
            "chunk_strategy": self.chunk_strategy,
        }

    def retrieve(
        self,
        query: str,
        user_role: str,
        top_k: int = 5,
        mode: str = "hybrid",
        rrf_k: int = 60,
        rerank: bool = False,
        rerank_fn: Callable[[str, list[dict[str, Any]]], list[float]] | None = None,
        min_semantic_score: float = 0.0,
    ) -> dict[str, Any]:
        """Retrieve up to `top_k` permission-filtered chunks using semantic, BM25, or RRF hybrid search."""
        t0 = time.perf_counter()
        normalized_role = (user_role or "").strip().lower()

        if normalized_role not in ALL_ROLES or not self.chunks:
            return {
                "results": [],
                "access_filter": {
                    "user_role": normalized_role,
                    "chroma_where": None,
                    "eligible_chunk_count": 0,
                    "rejected_unknown_role": normalized_role not in ALL_ROLES,
                },
                "timings_ms": {
                    "embed_ms": 0.0,
                    "semantic_ms": 0.0,
                    "bm25_ms": 0.0,
                    "fusion_ms": 0.0,
                    "rerank_ms": 0.0,
                    "total_retrieval_ms": round((time.perf_counter() - t0) * 1000, 3),
                },
            }

        where_filter = {f"allow_{normalized_role}": True}
        eligible_indices = [
            idx for idx, c in enumerate(self.chunks) if normalized_role in c.allowed_roles
        ]
        eligible_count = len(eligible_indices)

        if eligible_count == 0:
            return {
                "results": [],
                "access_filter": {
                    "user_role": normalized_role,
                    "chroma_where": where_filter,
                    "eligible_chunk_count": 0,
                },
                "timings_ms": {
                    "embed_ms": 0.0,
                    "semantic_ms": 0.0,
                    "bm25_ms": 0.0,
                    "fusion_ms": 0.0,
                    "rerank_ms": 0.0,
                    "total_retrieval_ms": round((time.perf_counter() - t0) * 1000, 3),
                },
            }

        candidate_k = min(max(top_k * 4, 15), eligible_count)

        # 1. Semantic retrieval inside ChromaDB with RBAC `where` pre-filter
        semantic_ranks: dict[str, int] = {}
        semantic_scores: dict[str, float] = {}
        embed_ms = 0.0
        semantic_ms = 0.0

        if mode in {"hybrid", "semantic"}:
            t_emb = time.perf_counter()
            q_vec = self.embedder.embed([query])[0]
            embed_ms = (time.perf_counter() - t_emb) * 1000

            t_sem = time.perf_counter()
            chroma_res = self.collection.query(
                query_embeddings=[q_vec],
                n_results=candidate_k,
                where=where_filter,
                include=["distances", "metadatas", "documents"],
            )
            semantic_ms = (time.perf_counter() - t_sem) * 1000

            ids = chroma_res.get("ids", [[]])[0]
            distances = chroma_res.get("distances", [[]])[0]
            for rank, (cid, dist) in enumerate(zip(ids, distances), start=1):
                # Chroma cosine distance = 1 - cosine_similarity
                sim = max(0.0, 1.0 - float(dist))
                if sim >= min_semantic_score:
                    semantic_ranks[cid] = rank
                    semantic_scores[cid] = sim

        # 2. BM25 keyword retrieval (pre-filtered to eligible_indices only)
        bm25_ranks: dict[str, int] = {}
        bm25_scores: dict[str, float] = {}
        t_bm25 = time.perf_counter()

        if mode in {"hybrid", "keyword"} and self.bm25 is not None:
            q_tokens = _tokenize(query)
            if q_tokens:
                all_scores = self.bm25.get_scores(q_tokens)
                scored_eligible = [
                    (self.chunks[idx].chunk_id, float(all_scores[idx]))
                    for idx in eligible_indices
                    if all_scores[idx] > 0.0
                ]
                scored_eligible.sort(key=lambda pair: pair[1], reverse=True)
                for rank, (cid, score) in enumerate(scored_eligible[:candidate_k], start=1):
                    bm25_ranks[cid] = rank
                    bm25_scores[cid] = score

        bm25_ms = (time.perf_counter() - t_bm25) * 1000

        # 3. Combine rankings (RRF for hybrid, single-source rank otherwise)
        t_fus = time.perf_counter()
        if mode == "semantic":
            candidate_ids = list(semantic_ranks.keys())
            score_map = {cid: semantic_scores[cid] for cid in candidate_ids}
        elif mode == "keyword":
            candidate_ids = list(bm25_ranks.keys())
            score_map = {cid: bm25_scores[cid] for cid in candidate_ids}
        else:
            candidate_ids = list(dict.fromkeys([*semantic_ranks.keys(), *bm25_ranks.keys()]))
            score_map = {}
            for cid in candidate_ids:
                rrf = 0.0
                if cid in semantic_ranks:
                    rrf += 1.0 / (rrf_k + semantic_ranks[cid])
                if cid in bm25_ranks:
                    rrf += 1.0 / (rrf_k + bm25_ranks[cid])
                score_map[cid] = rrf

        ranked_ids = sorted(candidate_ids, key=lambda cid: score_map[cid], reverse=True)
        fusion_ms = (time.perf_counter() - t_fus) * 1000

        # Build structured candidate records
        candidates: list[dict[str, Any]] = []
        for cid in ranked_ids[: max(top_k * 2, top_k)]:
            chunk = self.chunk_by_id[cid]
            # Defense-in-depth double check
            if normalized_role not in chunk.allowed_roles:
                continue
            candidates.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "department": chunk.department,
                    "sensitivity": chunk.sensitivity,
                    "heading_path": chunk.heading_path,
                    "text": chunk.text,
                    "semantic_score": round(semantic_scores.get(cid, 0.0), 4),
                    "bm25_score": round(bm25_scores.get(cid, 0.0), 4),
                    "rrf_score": round(score_map.get(cid, 0.0), 6),
                    "semantic_rank": semantic_ranks.get(cid),
                    "bm25_rank": bm25_ranks.get(cid),
                    "rerank_score": None,
                    "final_score": round(score_map.get(cid, 0.0), 6),
                }
            )

        # 4. Optional reranking step (query-term coverage + semantic blend, or custom rerank_fn)
        t_rerank = time.perf_counter()
        if rerank and candidates:
            if rerank_fn is not None:
                custom_scores = rerank_fn(query, candidates)
                for item, r_score in zip(candidates, custom_scores):
                    item["rerank_score"] = round(float(r_score), 4)
                    item["final_score"] = round(float(r_score), 4)
            else:
                q_terms = set(_tokenize(query))
                for item in candidates:
                    doc_terms = set(_tokenize(f"{item['heading_path']} {item['text']}"))
                    overlap = len(q_terms & doc_terms) / max(1, len(q_terms))
                    blended = 0.65 * item["semantic_score"] + 0.35 * overlap
                    item["rerank_score"] = round(blended, 4)
                    item["final_score"] = round(blended, 4)
            candidates.sort(key=lambda item: item["final_score"], reverse=True)
        rerank_ms = (time.perf_counter() - t_rerank) * 1000

        return {
            "results": candidates[:top_k],
            "access_filter": {
                "user_role": normalized_role,
                "chroma_where": where_filter,
                "eligible_chunk_count": eligible_count,
            },
            "timings_ms": {
                "embed_ms": round(embed_ms, 3),
                "semantic_ms": round(semantic_ms, 3),
                "bm25_ms": round(bm25_ms, 3),
                "fusion_ms": round(fusion_ms, 3),
                "rerank_ms": round(rerank_ms, 3),
                "total_retrieval_ms": round((time.perf_counter() - t0) * 1000, 3),
            },
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest company documents into ChromaDB + BM25.")
    parser.add_argument(
        "--docs-dir",
        default=str(PROJECT_ROOT / "company_docs"),
        help="Directory containing company documents and access_rules.json.",
    )
    parser.add_argument(
        "--persist-dir",
        default=str(PROJECT_ROOT / "chroma_db"),
        help="Directory to persist ChromaDB and BM25 index.",
    )
    parser.add_argument(
        "--chunk-strategy",
        choices=["structure", "fixed"],
        default="structure",
        help="Chunking strategy to use during ingestion.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    pipeline = RAGPipeline(
        persist_dir=args.persist_dir,
        chunk_strategy=args.chunk_strategy,
    )
    summary = pipeline.ingest_directory(args.docs_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
