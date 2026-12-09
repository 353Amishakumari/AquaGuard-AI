"""RAG pipeline orchestration.

Provides public functions:
- ``build_index``: loads documents, chunks, embeds, and stores them in ChromaDB.
- ``answer_query``: retrieves top-k chunks and returns a plain-text answer with numbered citations.
- ``retrieve_evidence``: retrieves structured chunks, citations, and metadata without fabricating sources.
"""

from pathlib import Path
from typing import Any, Dict, List

from .document_loader import load_documents
from .document_processor import process_documents
from .semantic_chunker import chunk_document
from .embedding_manager import embed_texts
from .vector_store import init_collection, add_documents
from .hybrid_retriever import HybridRetriever


def build_index(corpus_dir: Path | str = "data/documents") -> int:
    """Create a fresh ChromaDB collection from *corpus_dir*.

    Returns the number of indexed chunks.
    """
    collection = init_collection()
    root = Path(corpus_dir)
    if not root.exists():
        try:
            existing_ids = collection.get().get("ids") or []
            if existing_ids:
                collection.delete(ids=existing_ids)
        except Exception:
            pass
        return 0
    raw_docs = load_documents(root)
    if not raw_docs:
        try:
            existing_ids = collection.get().get("ids") or []
            if existing_ids:
                collection.delete(ids=existing_ids)
        except Exception:
            pass
        return 0
    processed = process_documents(raw_docs)
    chunks: List[Dict[str, Any]] = []
    for doc in processed:
        chunks.extend(chunk_document(doc))
    if not chunks:
        return 0

    ids = [c["metadata"]["chunk_id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    embeddings = embed_texts(texts)
    add_documents(collection, ids, texts, embeddings, metadatas)
    return len(chunks)


def _format_answer(retrieved_ids: List[str], collection: Any) -> str:
    """Create a plain-text answer string with numbered source citations ``[n]``."""
    docs = collection.get(ids=retrieved_ids)
    texts = docs.get("documents", [])
    metas = docs.get("metadatas", [])
    source_to_num: Dict[str, int] = {}
    citation_counter = 1
    answer_parts = []
    for txt, meta in zip(texts, metas):
        source = (meta or {}).get("source_path", "unknown")
        if source not in source_to_num:
            source_to_num[source] = citation_counter
            citation_counter += 1
        citation = f"[{source_to_num[source]}]"
        answer_parts.append(f"{txt.strip()} {citation}")
    return "\n\n".join(answer_parts)


def retrieve_evidence(
    query: str,
    top_k: int = 5,
    alpha: float = 0.5,
    corpus_dir: Path | str = "data/documents",
    auto_build_if_empty: bool = True,
) -> Dict[str, Any]:
    """Retrieve grounded evidence passages and normalized citations from ChromaDB."""
    collection = init_collection()
    if auto_build_if_empty and collection.count() == 0:
        build_index(corpus_dir=corpus_dir)
        collection = init_collection()

    if collection.count() == 0:
        return {
            "query": query,
            "retrieved_chunks": [],
            "citations": [],
            "answer_text": "No relevant evidence found.",
        }

    retriever = HybridRetriever(collection)
    details = retriever.retrieve_with_details(query, top_k=top_k, alpha=alpha)
    if not details:
        return {
            "query": query,
            "retrieved_chunks": [],
            "citations": [],
            "answer_text": "No relevant evidence found.",
        }

    # Build deduplicated verifiable citations
    source_to_num: Dict[str, int] = {}
    citations: List[Dict[str, Any]] = []
    formatted_parts: List[str] = []

    for item in details:
        meta = item.get("metadata") or {}
        source_path = meta.get("source_path", "unknown")
        if source_path not in source_to_num:
            cit_num = len(source_to_num) + 1
            source_to_num[source_path] = cit_num
            citations.append({
                "citation_id": f"[{cit_num}]",
                "title": meta.get("title", Path(str(source_path)).name),
                "organization": meta.get("organization", "Unknown"),
                "publication_date": meta.get("publication_date", ""),
                "source_path": str(source_path),
                "chunk_id": item["chunk_id"],
            })
        else:
            cit_num = source_to_num[source_path]
        item["citation_id"] = f"[{cit_num}]"
        formatted_parts.append(f"{item['text'].strip()} [{cit_num}]")

    return {
        "query": query,
        "retrieved_chunks": details,
        "citations": citations,
        "answer_text": "\n\n".join(formatted_parts),
    }


def answer_query(query: str, top_k: int = 5, use_reranker: bool = False) -> str:
    """Retrieve top-k chunks for *query* and return a plain-text answer."""
    collection = init_collection()
    retriever = HybridRetriever(collection)
    retrieved_ids = retriever.retrieve(query, top_k=top_k)
    if not retrieved_ids:
        return "No relevant evidence found."
    return _format_answer(retrieved_ids, collection)
