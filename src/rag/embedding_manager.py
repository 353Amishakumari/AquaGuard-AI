"""Embedding manager using Sentence-Transformer with offline/cloud fallback."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, List

import numpy as np

_model: Any = None


def _use_lightweight_embeddings() -> bool:
    """Use zero-download deterministic embeddings when requested or on Streamlit Cloud."""
    if os.environ.get("AQUAGUARD_OFFLINE_EMBEDDINGS", "0") == "1":
        return True
    if Path("/mount/src").exists() and os.environ.get("AQUAGUARD_USE_HF_EMBEDDINGS", "0") != "1":
        return True
    return False


def _dummy_embeddings(texts: List[str]) -> List[List[float]]:
    """Generate deterministic 384-dim embeddings from SHA-256 hash.
    This fallback runs entirely offline and matches the dimensionality of
    ``all-MiniLM-L6-v2``, ensuring ChromaDB works without network access.
    """
    dim = 384
    embeddings: List[List[float]] = []
    for txt in texts:
        digest = hashlib.sha256(txt.encode("utf-8")).digest()
        repeat = (dim * 4) // len(digest) + 1
        raw = (digest * repeat)[: dim * 4]
        vec = np.frombuffer(raw, dtype=np.float32).tolist()
        embeddings.append(vec)
    return embeddings


class _DummyModel:
    def encode(self, texts: List[str], show_progress_bar: bool = False) -> np.ndarray:
        return np.asarray(_dummy_embeddings(texts), dtype=np.float32)


def get_model() -> Any:
    global _model
    if _model is None:
        if _use_lightweight_embeddings():
            _model = _DummyModel()
            return _model
        try:
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            _model = _DummyModel()
    return _model


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Return a list of embedding vectors for *texts*."""
    model = get_model()
    try:
        encoded = model.encode(texts, show_progress_bar=False)
        return encoded.tolist() if hasattr(encoded, "tolist") else list(encoded)
    except Exception:
        return _dummy_embeddings(texts)

