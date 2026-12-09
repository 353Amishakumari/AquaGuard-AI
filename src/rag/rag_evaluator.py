'''rag_evaluator.py

Utility functions for evaluating Retrieval‑Augmented Generation (RAG) queries.

The test suite expects an `evaluate_query` function that takes the list of
retrieved document IDs (ordered by relevance) and a set of relevant document IDs
for the query.  It returns a dictionary of evaluation metrics.  The metrics used
by the tests are:
- ``"P@5"`` – Precision at rank 5 (fraction of the top‑5 retrieved documents that are relevant).
- ``"R@5"`` – Recall at rank 5 (fraction of all relevant documents that appear in the top‑5).
- ``"MRR"`` – Mean Reciprocal Rank (reciprocal of the rank of the first relevant
  document, or 0 if none are found).

Only these three metrics are required for the current tests, but the function is
implemented in a generic way so that additional metrics can be added later.
''' 

from __future__ import annotations

from typing import Dict, List, Set


def _precision_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """Return precision at *k*.

    Precision is the proportion of the top‑k retrieved documents that are
    relevant.  If *k* is larger than the length of ``retrieved`` the denominator
    is ``k`` (as per the standard definition used in information‑retrieval
    literature).
    """
    if k <= 0:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / k


def _recall_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """Return recall at *k*.

    Recall is the proportion of all relevant documents that appear in the top‑k
    results.  When there are no relevant documents the recall is defined as ``0.0``
    to avoid division‑by‑zero.
    """
    if not relevant:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(relevant)


def _mean_reciprocal_rank(retrieved: List[str], relevant: Set[str]) -> float:
    """Compute the Mean Reciprocal Rank (MRR).

    The reciprocal rank is ``1 / rank`` of the first relevant document in the
    retrieved list.  If no relevant document is found the score is ``0.0``.
    """
    for idx, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / idx
    return 0.0


def evaluate_query(retrieved_ids: List[str], relevant_ids: Set[str]) -> Dict[str, float]:
    """Evaluate a single query.

    Parameters
    ----------
    retrieved_ids:
        Ordered list of document identifiers returned by the retriever.
    relevant_ids:
        Set of identifiers that are ground‑truth relevant for the query.

    Returns
    -------
    dict
        Mapping metric names to their float values.  Currently includes:
        ``"P@5"``, ``"R@5"`` and ``"MRR"``.
    """
    k = 5
    metrics: Dict[str, float] = {
        "P@5": _precision_at_k(retrieved_ids, relevant_ids, k),
        "R@5": _recall_at_k(retrieved_ids, relevant_ids, k),
        "MRR": _mean_reciprocal_rank(retrieved_ids, relevant_ids),
    }
    return metrics

# The module's public API is deliberately small – only ``evaluate_query`` is
# required by the test suite, but helper functions are kept private (prefixed
# with an underscore) to aid readability and potential future extensions.
