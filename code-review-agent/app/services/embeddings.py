"""
embeddings.py — Codebase indexer and convention retriever.

Two responsibilities:
1. index_file()   — chunk a file and store in ChromaDB
2. retrieve_context() — find similar code for a given diff
"""

import hashlib
import os
import re
from typing import Any

from app.db.chroma import get_codebase_collection

# File extensions we care about
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".go", ".java",
    ".rb", ".rs", ".cpp", ".c", ".cs", ".php", ".swift",
}

# Max characters per chunk
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def should_index_file(filepath: str) -> bool:
    """Decide if a file should be indexed based on extension and path."""
    _, ext = os.path.splitext(filepath)
    if ext not in CODE_EXTENSIONS:
        return False
    # Skip generated / vendored files
    skip_patterns = [
        "node_modules", "__pycache__", ".git", "dist/",
        "build/", ".venv", "venv/", "migrations/",
        "*.min.js", "*.lock",
    ]
    for pat in skip_patterns:
        if pat in filepath:
            return False
    return True


def chunk_code(content: str, filepath: str) -> list[dict[str, str]]:
    """
    Split code into overlapping chunks.
    Each chunk carries metadata about its source file.
    """
    if not content.strip():
        return []

    lines = content.splitlines()
    chunks = []
    current_chunk_lines = []
    current_size = 0
    start_line = 1

    for i, line in enumerate(lines, 1):
        current_chunk_lines.append(line)
        current_size += len(line) + 1  # +1 for newline

        if current_size >= CHUNK_SIZE:
            chunk_text = "\n".join(current_chunk_lines)
            chunks.append({
                "text": chunk_text,
                "filepath": filepath,
                "start_line": start_line,
                "end_line": i,
            })
            # Overlap: keep last N chars worth of lines
            overlap_lines = []
            overlap_size = 0
            for l in reversed(current_chunk_lines):
                if overlap_size + len(l) > CHUNK_OVERLAP:
                    break
                overlap_lines.insert(0, l)
                overlap_size += len(l)
            current_chunk_lines = overlap_lines
            current_size = overlap_size
            start_line = i - len(overlap_lines) + 1

    if current_chunk_lines:
        chunks.append({
            "text": "\n".join(current_chunk_lines),
            "filepath": filepath,
            "start_line": start_line,
            "end_line": len(lines),
        })

    return chunks


def make_chunk_id(filepath: str, start_line: int) -> str:
    """Create a stable ID for a chunk."""
    raw = f"{filepath}:{start_line}"
    return hashlib.md5(raw.encode()).hexdigest()


def index_file(filepath: str, content: str) -> int:
    """
    Index a single file into ChromaDB.
    Returns number of chunks indexed.
    """
    if not should_index_file(filepath):
        return 0

    chunks = chunk_code(content, filepath)
    if not chunks:
        return 0

    collection = get_codebase_collection()

    ids = [make_chunk_id(c["filepath"], c["start_line"]) for c in chunks]
    texts = [c["text"] for c in chunks]
    metadatas = [
        {
            "filepath": c["filepath"],
            "start_line": c["start_line"],
            "end_line": c["end_line"],
            "extension": os.path.splitext(c["filepath"])[1],
        }
        for c in chunks
    ]

    # Upsert so re-indexing is idempotent
    collection.upsert(ids=ids, documents=texts, metadatas=metadatas)
    return len(chunks)


def retrieve_context(
    diff_text: str,
    filepath: str,
    n_results: int = 5,
) -> list[dict[str, Any]]:
    """
    Given a diff patch, retrieve the most similar existing code
    from the codebase index to provide convention context.
    """
    collection = get_codebase_collection()

    # Use the diff as query (ChromaDB will embed it)
    # Focus on added lines only
    added_lines = [
        l[1:] for l in diff_text.splitlines()
        if l.startswith("+") and not l.startswith("+++")
    ]
    query_text = "\n".join(added_lines[:50])  # cap to avoid huge queries

    if not query_text.strip():
        return []

    try:
        results = collection.query(
            query_texts=[query_text],
            n_results=min(n_results, collection.count()),
            where={"extension": os.path.splitext(filepath)[1]} if os.path.splitext(filepath)[1] else None,
        )
    except Exception:
        # Collection might be empty
        return []

    contexts = []
    if results and results["documents"]:
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            contexts.append({
                "code": doc,
                "filepath": meta.get("filepath", ""),
                "start_line": meta.get("start_line", 0),
            })
    return contexts


def get_index_stats() -> dict[str, Any]:
    """Return stats about the current codebase index."""
    collection = get_codebase_collection()
    count = collection.count()
    return {"total_chunks": count}