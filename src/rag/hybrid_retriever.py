"""Hybrid retriever combining dense ChromaDB similarity with lexical BM25-style scoring."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List

from .embedding_manager import embed_texts

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


class HybridRetriever:
    """Combines ChromaDB vector similarity with Okapi-BM25 lexical relevance."""

    def __init__(self, collection: Any) -> None:
        self.collection = collection

    def retrieve_with_details(
        self,
        query: str,
        top_k: int = 5,
        alpha: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k chunks with texts, metadata, and fused scores.

        Returns an empty list cleanly if the collection has no documents or
        ``query`` is blank.
        """
        if not query or not query.strip():
            return []

        stored = self.collection.get(include=["documents", "metadatas"])
        all_ids: List[str] = stored.get("ids") or []
        all_docs: List[str] = stored.get("documents") or []
        all_metas: List[Dict[str, Any]] = stored.get("metadatas") or []

        n_docs = len(all_ids)
        if n_docs == 0:
            return []

        k = min(max(1, top_k), n_docs)

        # 1. Dense vector similarity via ChromaDB
        query_emb = embed_texts([query])[0]
        dense_res = self.collection.query(
            query_embeddings=[query_emb],
            n_results=n_docs,
            include=["distances"],
        )
        dense_ids = dense_res.get("ids", [[]])[0]
        dense_dists = dense_res.get("distances", [[]])[0]
        dense_scores_raw = {
            cid: 1.0 / (1.0 + max(0.0, float(dist)))
            for cid, dist in zip(dense_ids, dense_dists)
        }

        # 2. BM25 lexical scoring over stored chunks
        q_tokens = _tokenize(query)
        tokenized_docs = [_tokenize(txt) for txt in all_docs]
        avg_dl = sum(len(t) for t in tokenized_docs) / max(n_docs, 1)
        df: Counter[str] = Counter()
        for tokens in tokenized_docs:
            df.update(set(tokens))

        k1, b = 1.5, 0.75
        bm25_scores: Dict[str, float] = {}
        for cid, tokens in zip(all_ids, tokenized_docs):
            tf = Counter(tokens)
            dl = len(tokens) or 1
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                n_qi = df[term]
                idf = math.log((n_docs - n_qi + 0.5) / (n_qi + 0.5) + 1.0)
                freq = tf[term]
                denom = freq + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
                score += idf * ((freq * (k1 + 1.0)) / max(denom, 1e-9))
            bm25_scores[cid] = score

        max_bm25 = max(bm25_scores.values()) if bm25_scores else 0.0
        max_dense = max(dense_scores_raw.values()) if dense_scores_raw else 1.0

        alpha_c = min(max(float(alpha), 0.0), 1.0)
        ranked: List[Dict[str, Any]] = []
        for cid, txt, meta in zip(all_ids, all_docs, all_metas):
            d_norm = dense_scores_raw.get(cid, 0.0) / max(max_dense, 1e-9)
            l_norm = (bm25_scores.get(cid, 0.0) / max_bm25) if max_bm25 > 0 else 0.0
            fused = alpha_c * d_norm + (1.0 - alpha_c) * l_norm
            ranked.append({
                "chunk_id": cid,
                "text": txt,
                "metadata": meta or {},
                "score": round(float(fused), 4),
                "dense_score": round(float(d_norm), 4),
                "lexical_score": round(float(l_norm), 4),
            })

        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked[:k]

    def retrieve(self, query: str, top_k: int = 5, alpha: float = 0.5) -> List[str]:
        """Return the top-k ranked chunk IDs for *query*."""
        return [item["chunk_id"] for item in self.retrieve_with_details(query, top_k=top_k, alpha=alpha)]
