"""Semantic chunker: split long texts into token-limited chunks for retrieval."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences using NLTK when available, else regex fallback."""
    cleaned = text.strip()
    if not cleaned:
        return []
    try:
        import nltk

        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            try:
                nltk.download("punkt", quiet=True)
            except Exception:
                pass
        return nltk.sent_tokenize(cleaned)
    except Exception:
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]


def chunk_document(doc: Dict[str, Any], max_tokens: int = 300) -> List[Dict[str, Any]]:
    """Split *doc* text into chunks of roughly *max_tokens* words.
    Returns a list of dicts with ``text`` and ``metadata`` (including ``chunk_id``).
    """
    text = doc.get("text", "")
    sentences = _split_sentences(text)
    chunks = []
    current_chunk = []
    token_count = 0
    for sent in sentences:
        words = sent.split()
        if token_count + len(words) > max_tokens and current_chunk:
            chunks.append(' '.join(current_chunk))
            current_chunk = []
            token_count = 0
        current_chunk.append(sent)
        token_count += len(words)
    if current_chunk:
        chunks.append(' '.join(current_chunk))

    chunked = []
    for idx, chunk_txt in enumerate(chunks):
        meta = dict(doc.get('metadata', {}))
        # unique identifier for the chunk
        source_path = meta.get('source_path', 'unknown')
        chunk_id = f"{Path(source_path).name}#c{idx}"
        meta.update({
            'chunk_id': chunk_id,
            'chunk_index': idx,
        })
        chunked.append({'text': chunk_txt, 'metadata': meta})
    return chunked
