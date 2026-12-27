"""Optional local document retrieval (TF-IDF lexical search) with secure upload handling.

This is deliberately implemented without external pretrained embedding models so that it
does not blur the line between the from-scratch GPT and external models. Search quality is
lexical/TF-IDF, not neural semantic embeddings; the UI labels it accordingly.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from .experiments import ExperimentStore, new_id, now_iso

ALLOWED_EXTENSIONS = {".txt", ".md", ".markdown", ".csv"}
MAX_UPLOAD_BYTES = 1_000_000
TOKEN_RE = re.compile(r"[a-z0-9']+")


def sanitize_filename(name: str) -> str:
    base = Path(name.replace("\\", "/")).name
    if not base or base in (".", "..") or "\x00" in base:
        raise ValueError("Invalid filename")
    suffix = Path(base).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{suffix}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}")
    return re.sub(r"[^A-Za-z0-9._-]", "_", base)[:120]


def validate_upload(data: bytes, filename: str) -> tuple[str, str]:
    safe = sanitize_filename(filename)
    if len(data) == 0:
        raise ValueError("File is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File exceeds {MAX_UPLOAD_BYTES // 1000} KB limit")
    if b"\x00" in data:
        raise ValueError("Binary content is not allowed")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("File must be valid UTF-8 text") from exc
    return safe, text


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    text = re.sub(r"\r\n?", "\n", text).strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            split = text.rfind("\n", start + max_chars // 2, end)
            if split > start:
                end = split
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def _term_freq(text: str) -> dict[str, int]:
    tf: dict[str, int] = {}
    for tok in TOKEN_RE.findall(text.lower()):
        tf[tok] = tf.get(tok, 0) + 1
    return tf


class DocumentStore:
    def __init__(self, store: ExperimentStore | None = None) -> None:
        self.db = store or ExperimentStore()
        self._init()

    def _init(self) -> None:
        with self.db.connect() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS rag_documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                uploaded_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS rag_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE,
                chunk_idx INTEGER NOT NULL,
                text TEXT NOT NULL,
                tf_json TEXT NOT NULL,
                length INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON rag_chunks(doc_id);
            """)

    def add_document(self, filename: str, data: bytes) -> dict[str, Any]:
        safe, text = validate_upload(data, filename)
        digest = hashlib.sha256(data).hexdigest()
        with self.db.connect() as conn:
            existing = conn.execute(
                "SELECT id FROM rag_documents WHERE sha256=?", (digest,)
            ).fetchone()
            if existing:
                raise ValueError(f"Document already uploaded as {existing['id']}")
        chunks = chunk_text(text)
        if not chunks:
            raise ValueError("Document contains no usable text")
        doc_id = new_id("doc")
        tfs = [_term_freq(c) for c in chunks]
        with self.db.connect() as conn:
            conn.execute(
                """INSERT INTO rag_documents (id, filename, sha256, size_bytes, chunk_count, uploaded_at)
                   VALUES (?,?,?,?,?,?)""",
                (doc_id, safe, digest, len(data), len(chunks), now_iso()),
            )
            conn.executemany(
                "INSERT INTO rag_chunks (doc_id, chunk_idx, text, tf_json, length) VALUES (?,?,?,?,?)",
                [(doc_id, i, c, json.dumps(tf), len(c)) for i, (c, tf) in enumerate(zip(chunks, tfs))],
            )
        return self.get_document(doc_id)

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM rag_documents WHERE id=?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute("SELECT * FROM rag_documents ORDER BY uploaded_at DESC").fetchall()
        return [dict(r) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self.db.connect() as conn:
            cur = conn.execute("DELETE FROM rag_documents WHERE id=?", (doc_id,))
        return cur.rowcount > 0

    def search(self, query: str, top_k: int = 5) -> dict[str, Any]:
        q_tf = _term_freq(query)
        if not q_tf:
            return {"query": query, "method": "TF-IDF lexical retrieval", "results": []}
        with self.db.connect() as conn:
            rows = conn.execute(
                """SELECT c.doc_id, c.chunk_idx, c.text, c.tf_json, c.length, d.filename
                   FROM rag_chunks c JOIN rag_documents d ON d.id = c.doc_id"""
            ).fetchall()
        docs = [dict(r) for r in rows]
        n = len(docs)
        df: dict[str, int] = {}
        for d in docs:
            for term in json.loads(d["tf_json"]):
                df[term] = df.get(term, 0) + 1
        idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}
        q_norm = math.sqrt(sum((v * idf.get(t, 1.0)) ** 2 for t, v in q_tf.items())) or 1.0

        scored = []
        for d in docs:
            tf = json.loads(d["tf_json"])
            dot = sum(q_tf[t] * idf.get(t, 1.0) * tf.get(t, 0) * idf.get(t, 1.0) for t in q_tf)
            d_norm = math.sqrt(sum((v * idf.get(t, 1.0)) ** 2 for t, v in tf.items())) or 1.0
            score = dot / (q_norm * d_norm)
            if score > 0:
                scored.append({
                    "doc_id": d["doc_id"],
                    "filename": d["filename"],
                    "chunk_index": d["chunk_idx"],
                    "text": d["text"],
                    "score": round(score, 5),
                })
        scored.sort(key=lambda r: r["score"], reverse=True)
        return {
            "query": query,
            "method": "TF-IDF lexical retrieval (local, no external model)",
            "chunks_searched": n,
            "results": scored[:top_k],
        }


doc_store = DocumentStore()
