"""Optional RAG: secure document upload, TF-IDF semantic-style lexical retrieval."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile

from minigpt.rag import doc_store

router = APIRouter()


@router.get("/documents")
def list_documents() -> dict[str, Any]:
    return {"documents": doc_store.list_documents()}


@router.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read()
    try:
        doc = doc_store.add_document(file.filename or "document.txt", data)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"document": doc, "note": "Local TF-IDF retrieval; no external embedding model used."}


@router.post("/documents/search")
def search_documents(payload: dict[str, Any]) -> dict[str, Any]:
    query = str(payload.get("query", "")).strip()
    if not query:
        raise HTTPException(400, "Query is required")
    return doc_store.search(query, top_k=min(int(payload.get("top_k", 5)), 10))


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, Any]:
    if not doc_store.delete_document(doc_id):
        raise HTTPException(404, "Document not found")
    return {"deleted": doc_id}
