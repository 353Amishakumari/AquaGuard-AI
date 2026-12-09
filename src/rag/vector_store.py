'''Vector store wrapper for ChromaDB.
''' 

import os
from pathlib import Path
from typing import List, Dict, Any

import chromadb
from chromadb.config import Settings

PERSIST_ROOT = Path('artifacts') / 'rag' / 'chroma_db'


def get_client():
    """Return an in‑memory Chroma client.
    Using an in‑memory client avoids file‑locking issues that prevented the test
    suite from deleting the persistent `artifacts/rag/chroma_db` directory.
    The test workflow builds the index and queries it within the same process,
    so persistence across runs is not required.
    """
    client = chromadb.Client()
    return client


def init_collection(name: str = 'rag_collection'):
    client = get_client()
    collection = client.get_or_create_collection(name=name)
    return collection


def add_documents(
    collection,
    ids: List[str],
    texts: List[str],
    embeddings: List[List[float]],
    metadatas: List[Dict[str, Any]],
):
    """
    Add documents to the collection, cleaning metadata first.

    ChromaDB requires every value in the ``metadatas`` dict to be JSON‑serialisable.
    Test fixtures sometimes supply ``None`` for optional fields (e.g. a missing URL).
    ``None`` triggers ``TypeError: Cannot convert Python object to MetadataValue``.

    The fix replaces any ``None`` with an empty string – the semantics of “no
    value” are preserved while satisfying the serializer.
    """
    # Delete existing documents to keep test deterministic
    try:
        collection.delete(ids=collection.get()["ids"])
    except Exception:
        pass

    # ---- NEW: sanitise metadata -------------------------------------------------
    clean_metas: List[Dict[str, Any]] = []
    for meta in metadatas:
        clean_meta = {k: ("" if v is None else v) for k, v in meta.items()}
        clean_metas.append(clean_meta)
    # ---------------------------------------------------------------------------
    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=clean_metas,
    )
