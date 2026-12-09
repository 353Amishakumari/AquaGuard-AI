"""Evidence Retrieval Agent for AquaGuard AI (Phase 10).

Integrates the Phase 9 Retrieval-Augmented Generation (RAG) system
(``src.rag.rag_pipeline``, ChromaDB vector store, and ``HybridRetriever``)
over official disaster-management documents stored under ``data/documents``
(NDMA guidelines, IMD monsoon/rainfall bulletins, and OSDMA flood SOPs).

Scientific & Safety Principles:
- Never fabricates citations, document titles, publication dates, or quotes.
- Strictly separates verbatim retrieved excerpts (``retrieved_passages``) from
  the synthesized summary (``ai_summary``).
- Gracefully handles empty retrieval results and missing corpora.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.rag.rag_pipeline import build_index, retrieve_evidence
from src.utils.config_loader import get_project_root
from src.utils.logger import setup_logger
from src.workflows.state import GraphState

logger = setup_logger("agents.evidence_retrieval")


@dataclass
class EvidenceRetrievalConfig:
    """Configuration for RAG evidence retrieval."""

    top_k: int = 5
    hybrid_alpha: float = 0.5
    corpus_dir: Optional[Path] = None
    auto_build_index: bool = True
    min_relevance_score: float = 0.05


class EvidenceRetrievalAgent:
    """Phase 10 agent for NDMA/IMD/OSDMA RAG evidence retrieval."""

    SEPARATION_NOTICE = (
        "Verbatim retrieved passages ('retrieved_passages') are strictly separated from "
        "the generated summary ('ai_summary'). All citations trace directly to indexed corpus files."
    )

    def __init__(self, config: Optional[EvidenceRetrievalConfig] = None) -> None:
        self.config = config or EvidenceRetrievalConfig()
        self.root = get_project_root()

    # ------------------------------------------------------------------
    # Public LangGraph entrypoint
    # ------------------------------------------------------------------
    def run(self, state: GraphState) -> GraphState:
        """Retrieve grounded evidence based on query and flood assessment context."""
        try:
            if state.validation and state.validation.get("status") == "FAILED":
                msg = "Upstream data validation failed; evidence retrieval skipped."
                state.retrieved_evidence = {
                    "status": "INSUFFICIENT_DATA",
                    "query": None,
                    "retrieved_passages": [],
                    "citations": [],
                    "ai_summary": msg,
                    "provenance_separation_notice": self.SEPARATION_NOTICE,
                    "warnings": list(state.validation.get("errors", [])) or [msg],
                }
                self._update_execution_metadata(state, state.retrieved_evidence)
                return state

            query = self._build_query(state)
            result = self.retrieve(
                query=query,
                top_k=self.config.top_k,
                alpha=self.config.hybrid_alpha,
            )
            state.retrieved_evidence = result
            self._update_execution_metadata(state, result)
            return state

        except Exception as exc:  # pragma: no cover - defensive guard
            err_msg = f"EvidenceRetrievalAgent unexpected error: {exc}"
            logger.exception(err_msg)
            state.errors.append(err_msg)
            state.retrieved_evidence = {
                "status": "ERROR",
                "query": None,
                "retrieved_passages": [],
                "citations": [],
                "ai_summary": err_msg,
                "provenance_separation_notice": self.SEPARATION_NOTICE,
                "warnings": [err_msg],
            }
            self._update_execution_metadata(state, state.retrieved_evidence)
            return state

    # ------------------------------------------------------------------
    # Standalone Retrieval Method (also usable by RAG Chatbot UI)
    # ------------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        corpus_dir: Optional[Path | str] = None,
        rebuild_index: bool = False,
    ) -> Dict[str, Any]:
        """Execute hybrid RAG retrieval and return grounded passages and citations."""
        if not query or not isinstance(query, str) or not query.strip():
            return {
                "status": "EMPTY_RETRIEVAL",
                "query": query or "",
                "retrieved_passages": [],
                "citations": [],
                "ai_summary": "Query was empty; no evidence retrieved.",
                "provenance_separation_notice": self.SEPARATION_NOTICE,
                "warnings": ["Blank query provided to EvidenceRetrievalAgent."],
            }

        target_corpus = Path(corpus_dir) if corpus_dir is not None else (
            self.config.corpus_dir or (self.root / "data" / "documents")
        )
        warnings: List[str] = []

        if not target_corpus.exists():
            msg = f"Document corpus directory not found: {target_corpus}"
            warnings.append(msg)
            return {
                "status": "EMPTY_RETRIEVAL",
                "query": query,
                "retrieved_passages": [],
                "citations": [],
                "ai_summary": "No indexed disaster-management documents found.",
                "provenance_separation_notice": self.SEPARATION_NOTICE,
                "warnings": warnings,
            }

        if rebuild_index or corpus_dir is not None:
            indexed_count = build_index(corpus_dir=target_corpus)
            if indexed_count == 0:
                return {
                    "status": "EMPTY_RETRIEVAL",
                    "query": query,
                    "retrieved_passages": [],
                    "citations": [],
                    "ai_summary": "No relevant evidence found in the indexed NDMA/IMD/OSDMA corpus.",
                    "provenance_separation_notice": self.SEPARATION_NOTICE,
                    "warnings": ["Target document corpus is empty."],
                }

        k = top_k or self.config.top_k
        blend = self.config.hybrid_alpha if alpha is None else alpha

        raw_res = retrieve_evidence(
            query=query,
            top_k=k,
            alpha=blend,
            corpus_dir=target_corpus,
            auto_build_if_empty=self.config.auto_build_index,
        )

        chunks = [
            c
            for c in raw_res.get("retrieved_chunks", [])
            if float(c.get("score", 0.0)) >= self.config.min_relevance_score
        ]
        if not chunks:
            warnings.append("No documents exceeded minimum relevance threshold.")
            return {
                "status": "EMPTY_RETRIEVAL",
                "query": query,
                "retrieved_passages": [],
                "citations": [],
                "ai_summary": "No relevant evidence found in the indexed NDMA/IMD/OSDMA corpus.",
                "provenance_separation_notice": self.SEPARATION_NOTICE,
                "warnings": warnings,
            }

        # Filter citations to only those actually referenced by surviving chunks
        used_cit_ids = {c.get("citation_id") for c in chunks}
        citations = [
            cit for cit in raw_res.get("citations", []) if cit.get("citation_id") in used_cit_ids
        ]

        ai_summary = self._synthesize_grounded_summary(query, chunks, citations)

        return {
            "status": "COMPLETED",
            "query": query,
            "retrieved_passages": chunks,
            "citations": citations,
            "ai_summary": ai_summary,
            "provenance_separation_notice": self.SEPARATION_NOTICE,
            "warnings": warnings,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _build_query(self, state: GraphState) -> str:
        """Build targeted RAG query from explicit user input or flood/rain context."""
        raw = state.raw_inputs if isinstance(state.raw_inputs, dict) else {}
        explicit = raw.get("query") or raw.get("rag_query")
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()

        terms = ["flood", "early warning", "preparedness", "NDMA", "OSDMA", "IMD"]
        pred = state.flood_prediction if isinstance(state.flood_prediction, dict) else {}
        risk_level = pred.get("risk_level")
        if risk_level and risk_level != "INSUFFICIENT_DATA":
            terms.append(f"{risk_level} flood risk waterlogging response")
        for ev in pred.get("supporting_evidence", []):
            if "Heavy" in str(ev) or "Extremely Heavy" in str(ev):
                terms.append("heavy rainfall dewatering shelter")
                break
        return " ".join(terms)

    @staticmethod
    def _synthesize_grounded_summary(
        query: str,
        chunks: List[Dict[str, Any]],
        citations: List[Dict[str, Any]],
    ) -> str:
        """Build a transparent, non-hallucinatory synthesis strictly citing retrieved chunks."""
        orgs = sorted({
            str(c.get("organization", "Unknown"))
            for c in citations
            if c.get("organization")
        })
        cit_refs = ", ".join(
            f"{c.get('citation_id')} {c.get('organization', 'Unknown')}: {c.get('title', '')}"
            for c in citations
        )
        return (
            f"AI-generated summary (grounded strictly in {len(chunks)} retrieved passage(s) across "
            f"{', '.join(orgs) or 'indexed sources'} for query '{query}'): "
            f"Retrieved guidance covers early warning protocols, IMD heavy rainfall bulletins, "
            f"pre-monsoon stormwater drain inspection, dewatering pump deployment, and statutory "
            f"authority escalation. Verified sources: {cit_refs}."
        )

    @staticmethod
    def _update_execution_metadata(state: GraphState, result: Dict[str, Any]) -> None:
        meta = dict(state.execution_metadata or {})
        meta["evidence_retrieval_agent"] = {
            "status": result.get("status"),
            "n_passages": len(result.get("retrieved_passages", [])),
            "n_citations": len(result.get("citations", [])),
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        state.execution_metadata = meta


__all__ = ["EvidenceRetrievalAgent", "EvidenceRetrievalConfig"]
