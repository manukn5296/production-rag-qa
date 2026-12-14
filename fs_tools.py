"""Core File System Tools for reading, listing, writing, and searching resume files.

Supports PDF (.pdf), plain text (.txt, .md), and Word (.docx) documents with
structured responses, metadata extraction, and graceful error handling.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Callable

from docx import Document
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

SUPPORTED_TEXT_EXTENSIONS = {".txt", ".md"}
SUPPORTED_EXTENSIONS = {".pdf", ".docx", *SUPPORTED_TEXT_EXTENSIONS}


def _format_size(size_bytes: int) -> str:
    """Convert byte count into a human-readable file size string."""
    size = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024
    return f"{size_bytes} B"


def _extract_pdf_text(path: Path) -> tuple[str, dict[str, Any]]:
    """Extract text and PDF-specific metadata from a PDF file."""
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        raise ValueError("PDF is password-protected/encrypted and cannot be read.")

    pages_text: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages_text.append(page_text.strip())

    return "\n\n".join(pages_text), {"page_count": len(reader.pages)}


def _iter_docx_blocks(doc: DocxDocument):
    """Yield Paragraph and Table objects in document body order."""
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def _extract_docx_text(path: Path) -> tuple[str, dict[str, Any]]:
    """Extract paragraphs (with heading levels) and Markdown tables in document order."""
    doc = Document(str(path))
    blocks: list[str] = []

    for item in _iter_docx_blocks(doc):
        if isinstance(item, Paragraph):
            text = item.text.strip()
            if not text:
                continue
            style_name = (item.style.name or "").strip().lower() if item.style else ""
            if style_name.startswith("heading "):
                level_str = style_name.replace("heading ", "").strip()
                level = int(level_str) if level_str.isdigit() else 1
                level = max(1, min(level, 6))
                blocks.append(f"{'#' * level} {text}")
            elif style_name == "title":
                blocks.append(f"# {text}")
            else:
                blocks.append(text)
        elif isinstance(item, Table):
            rows: list[list[str]] = []
            for row in item.rows:
                cells = [re.sub(r"\s+", " ", cell.text.strip()) for cell in row.cells]
                if any(cells):
                    rows.append(cells)
            if not rows:
                continue
            col_count = max(len(r) for r in rows)
            padded = [r + [""] * (col_count - len(r)) for r in rows]
            table_lines = [
                "| " + " | ".join(padded[0]) + " |",
                "| " + " | ".join("---" for _ in range(col_count)) + " |",
            ]
            for row_cells in padded[1:]:
                table_lines.append("| " + " | ".join(row_cells) + " |")
            blocks.append("\n".join(table_lines))

    extra = {
        "paragraph_count": len(doc.paragraphs),
        "table_count": len(doc.tables),
    }
    return "\n\n".join(blocks), extra


def _extract_txt_text(path: Path) -> tuple[str, dict[str, Any]]:
    """Extract text from a plain-text file with encoding fallback."""
    try:
        text = path.read_text(encoding="utf-8")
        encoding = "utf-8"
    except UnicodeDecodeError:
        text = path.read_text(encoding="latin-1")
        encoding = "latin-1"
    return text.strip(), {"encoding": encoding}


def read_file(filepath: str) -> dict[str, Any]:
    """Read a resume file (PDF, TXT, DOCX) and return structured content + metadata.

    Args:
        filepath: Path to the target file.

    Returns:
        Dictionary with keys: `success`, `filepath`, `content`, `metadata`, `error`.
    """
    if not isinstance(filepath, str) or not filepath.strip():
        return {
            "success": False,
            "filepath": str(filepath),
            "content": None,
            "metadata": {},
            "error": "Invalid filepath: must be a non-empty string.",
        }

    path = Path(filepath).expanduser()

    if not path.exists():
        return {
            "success": False,
            "filepath": str(path),
            "content": None,
            "metadata": {},
            "error": f"File not found: {filepath}",
        }

    if not path.is_file():
        return {
            "success": False,
            "filepath": str(path),
            "content": None,
            "metadata": {},
            "error": f"Path is not a file: {filepath}",
        }

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        return {
            "success": False,
            "filepath": str(path.resolve()),
            "content": None,
            "metadata": {"extension": ext},
            "error": f"Unsupported file extension '{ext}'. Supported types: {supported}",
        }

    try:
        if ext == ".pdf":
            content, format_meta = _extract_pdf_text(path)
        elif ext == ".docx":
            content, format_meta = _extract_docx_text(path)
        else:
            content, format_meta = _extract_txt_text(path)

        stat = path.stat()
        metadata: dict[str, Any] = {
            "filename": path.name,
            "filepath": str(path.resolve()),
            "extension": ext,
            "size_bytes": stat.st_size,
            "size_readable": _format_size(stat.st_size),
            "modified_date": datetime.fromtimestamp(stat.st_mtime).isoformat(
                timespec="seconds"
            ),
            "char_count": len(content),
            "word_count": len(content.split()),
            "line_count": len(content.splitlines()) if content else 0,
            **format_meta,
        }

        return {
            "success": True,
            "filepath": str(path.resolve()),
            "content": content,
            "metadata": metadata,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 - graceful handling for corrupt/unreadable files
        return {
            "success": False,
            "filepath": str(path.resolve()),
            "content": None,
            "metadata": {"filename": path.name, "extension": ext},
            "error": f"Failed to read file '{path.name}': {exc}",
        }


def list_files(directory: str, extension: str | None = None) -> list[dict[str, Any]]:
    """List files in a directory with optional extension filtering and file metadata.

    Args:
        directory: Path to the directory to inspect.
        extension: Optional file extension filter (e.g., '.pdf' or 'pdf').

    Returns:
        List of file metadata dictionaries (`name`, `filepath`, `extension`,
        `size_bytes`, `size_readable`, `modified_date`). If the directory is
        invalid, returns a single-element list containing an `error` dictionary.
    """
    if not isinstance(directory, str) or not directory.strip():
        return [{"error": "Invalid directory: must be a non-empty string."}]

    dir_path = Path(directory).expanduser()
    if not dir_path.exists():
        return [{"error": f"Directory not found: {directory}"}]
    if not dir_path.is_dir():
        return [{"error": f"Path is not a directory: {directory}"}]

    normalized_ext: str | None = None
    if extension is not None and str(extension).strip():
        normalized_ext = str(extension).strip().lower()
        if not normalized_ext.startswith("."):
            normalized_ext = f".{normalized_ext}"

    results: list[dict[str, Any]] = []
    try:
        entries = sorted(dir_path.iterdir(), key=lambda p: p.name.lower())
    except OSError as exc:
        return [{"error": f"Unable to list directory '{directory}': {exc}"}]

    for entry in entries:
        if not entry.is_file() or entry.name.startswith("."):
            continue
        entry_ext = entry.suffix.lower()
        if normalized_ext and entry_ext != normalized_ext:
            continue

        stat = entry.stat()
        results.append(
            {
                "name": entry.name,
                "filepath": str(entry.resolve()),
                "extension": entry_ext,
                "size_bytes": stat.st_size,
                "size_readable": _format_size(stat.st_size),
                "modified_date": datetime.fromtimestamp(stat.st_mtime).isoformat(
                    timespec="seconds"
                ),
            }
        )

    return results


def write_file(filepath: str, content: str) -> dict[str, Any]:
    """Write text content to a file, creating parent directories if needed.

    Args:
        filepath: Destination file path.
        content: Text content to write.

    Returns:
        Dictionary with `success`, `filepath`, `bytes_written`, `message`, `error`.
    """
    if not isinstance(filepath, str) or not filepath.strip():
        return {
            "success": False,
            "filepath": str(filepath),
            "bytes_written": 0,
            "message": None,
            "error": "Invalid filepath: must be a non-empty string.",
        }

    if content is None:
        content = ""
    elif not isinstance(content, str):
        content = str(content)

    path = Path(filepath).expanduser()

    if path.exists() and path.is_dir():
        return {
            "success": False,
            "filepath": str(path.resolve()),
            "bytes_written": 0,
            "message": None,
            "error": f"Cannot write to '{filepath}': target path is a directory.",
        }

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        bytes_written = len(content.encode("utf-8"))
        return {
            "success": True,
            "filepath": str(path.resolve()),
            "bytes_written": bytes_written,
            "message": f"Successfully wrote {bytes_written} bytes to '{path.name}'.",
            "error": None,
        }
    except OSError as exc:
        return {
            "success": False,
            "filepath": str(path),
            "bytes_written": 0,
            "message": None,
            "error": f"Failed to write file '{filepath}': {exc}",
        }


def search_in_file(
    filepath: str, keyword: str, context_chars: int = 120
) -> dict[str, Any]:
    """Search case-insensitively for a keyword inside a file and return matches with context.

    Args:
        filepath: Path to the file to search.
        keyword: Keyword or phrase to search for (case-insensitive).
        context_chars: Number of surrounding characters to include on each side.

    Returns:
        Dictionary with `success`, `filepath`, `filename`, `keyword`,
        `match_count`, `matches`, and `error`.
    """
    if not isinstance(keyword, str) or not keyword.strip():
        return {
            "success": False,
            "filepath": str(filepath),
            "filename": Path(str(filepath)).name if filepath else "",
            "keyword": str(keyword),
            "match_count": 0,
            "matches": [],
            "error": "Invalid keyword: must be a non-empty string.",
        }

    file_result = read_file(filepath)
    if not file_result["success"]:
        return {
            "success": False,
            "filepath": file_result["filepath"],
            "filename": Path(str(filepath)).name,
            "keyword": keyword,
            "match_count": 0,
            "matches": [],
            "error": file_result["error"],
        }

    content = file_result["content"] or ""
    matches: list[dict[str, Any]] = []

    for idx, match in enumerate(
        re.finditer(re.escape(keyword), content, flags=re.IGNORECASE), start=1
    ):
        start, end = match.span()
        ctx_start = max(0, start - context_chars)
        ctx_end = min(len(content), end + context_chars)

        snippet = re.sub(r"\s+", " ", content[ctx_start:ctx_end]).strip()
        if ctx_start > 0:
            snippet = f"...{snippet}"
        if ctx_end < len(content):
            snippet = f"{snippet}..."

        line_number = content[:start].count("\n") + 1
        matches.append(
            {
                "match_index": idx,
                "line_number": line_number,
                "matched_text": match.group(0),
                "context": snippet,
            }
        )

    return {
        "success": True,
        "filepath": file_result["filepath"],
        "filename": file_result["metadata"]["filename"],
        "keyword": keyword,
        "match_count": len(matches),
        "matches": matches,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Tool Registry & Provider Schema Helpers (used by llm_file_assistant.py)
# ---------------------------------------------------------------------------

TOOL_REGISTRY: dict[str, Callable[..., Any]] = {
    "read_file": read_file,
    "list_files": list_files,
    "write_file": write_file,
    "search_in_file": search_in_file,
}

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "list_files",
        "description": (
            "List all files in a directory with metadata (name, filepath, extension, "
            "size, modified_date). Optionally filter by file extension (e.g., '.pdf', '.txt', '.docx')."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Path to the directory to list files from (e.g., 'resumes').",
                },
                "extension": {
                    "type": "string",
                    "description": "Optional extension filter such as '.pdf', '.txt', or '.docx'.",
                },
            },
            "required": ["directory"],
        },
    },
    {
        "name": "read_file",
        "description": (
            "Read a resume or text document (.pdf, .txt, .md, .docx) and return its "
            "extracted text content and file metadata."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "filepath": {
                    "type": "string",
                    "description": "Path to the file to read (e.g., 'resumes/resume_john_doe.pdf').",
                }
            },
            "required": ["filepath"],
        },
    },
    {
        "name": "search_in_file",
        "description": (
            "Perform a case-insensitive keyword search inside a file (.pdf, .txt, .docx) "
            "and return all matches with surrounding context snippets and line numbers."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "filepath": {
                    "type": "string",
                    "description": "Path to the file to search in.",
                },
                "keyword": {
                    "type": "string",
                    "description": "Keyword or phrase to search for (case-insensitive).",
                },
            },
            "required": ["filepath", "keyword"],
        },
    },
    {
        "name": "write_file",
        "description": (
            "Write text content to a file, automatically creating parent directories if needed. "
            "Use this to save summaries, reports, or extracted notes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "filepath": {
                    "type": "string",
                    "description": "Destination file path (e.g., 'summaries/john_doe_summary.md').",
                },
                "content": {
                    "type": "string",
                    "description": "Text content to write into the file.",
                },
            },
            "required": ["filepath", "content"],
        },
    },
]


def get_openai_tools() -> list[dict[str, Any]]:
    """Return tool schemas formatted for OpenAI / Cohere v2 function calling."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": spec["parameters"],
            },
        }
        for spec in TOOL_SPECS
    ]


def get_cohere_tools() -> list[dict[str, Any]]:
    """Return tool schemas formatted for Cohere `ClientV2.chat(tools=...)`."""
    return get_openai_tools()


def get_anthropic_tools() -> list[dict[str, Any]]:
    """Return tool schemas formatted for Anthropic Messages tool use."""
    return [
        {
            "name": spec["name"],
            "description": spec["description"],
            "input_schema": spec["parameters"],
        }
        for spec in TOOL_SPECS
    ]


def execute_tool(tool_name: str, arguments: dict[str, Any]) -> str:
    """Dispatch a tool call by name and return a JSON-serialized string result."""
    func = TOOL_REGISTRY.get(tool_name)
    if func is None:
        return json.dumps({"success": False, "error": f"Unknown tool: {tool_name}"})

    try:
        result = func(**arguments)
        return json.dumps(result, indent=2, ensure_ascii=False)
    except TypeError as exc:
        return json.dumps(
            {
                "success": False,
                "error": f"Invalid arguments for '{tool_name}': {exc}",
            }
        )
    except Exception as exc:  # noqa: BLE001
        return json.dumps(
            {
                "success": False,
                "error": f"Tool execution error in '{tool_name}': {exc}",
            }
        )
