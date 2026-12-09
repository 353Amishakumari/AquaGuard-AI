"""LangGraph workflow orchestrator for AquaGuard Phase 10.

This module defines a ``StateGraph`` that wires all seven specialized agents
created in ``src.agents`` together using :class:`GraphState`:

1. **Data Validation** – always runs first.
2. **Conditional routing** – if validation returns ``status == 'FAILED'``,
   the graph routes to ``validation_failed`` and terminates early.
3. **Flood Risk → Uncertainty → Explainability → Evidence Retrieval →
   Disaster Response → Report Generation** – sequential processing.
4. **End** – final node returning the completed state.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

try:
    from langgraph.graph import StateGraph
except Exception:  # pragma: no cover
    StateGraph = None  # type: ignore

from src.agents.data_validation_agent import DataValidationAgent
from src.agents.disaster_response_agent import DisasterResponseAgent
from src.agents.evidence_retrieval_agent import EvidenceRetrievalAgent
from src.agents.explainability_agent import ExplainabilityAgent
from src.agents.flood_risk_agent import FloodRiskAgent
from src.agents.report_generation_agent import ReportGenerationAgent
from src.agents.uncertainty_agent import UncertaintyAgent
from src.utils.logger import setup_logger
from src.workflows.state import GraphState

logger = setup_logger("workflows.aquaguard_graph")


def validation_condition(state: GraphState) -> str:
    """Determine the next node after validation.

    Returns ``"validation_failed"`` if ``state.validation["status"] == "FAILED"``,
    otherwise returns ``"flood_risk"``.
    """
    if state.validation and state.validation.get("status") == "FAILED":
        return "validation_failed"
    return "flood_risk"


def _finalize_validation_failure(state: GraphState) -> GraphState:
    """Record workflow status metadata when validation gates downstream execution."""
    meta = dict(state.execution_metadata or {})
    meta["workflow"] = {
        "status": "VALIDATION_FAILED",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    state.execution_metadata = meta
    return state


def _finalize_workflow(state: GraphState) -> GraphState:
    """Record overall completion status in ``execution_metadata``."""
    meta = dict(state.execution_metadata or {})
    existing_wf = meta.get("workflow") if isinstance(meta.get("workflow"), dict) else {}
    if existing_wf.get("status") != "VALIDATION_FAILED":
        meta["workflow"] = {
            "status": "COMPLETED_WITH_ERRORS" if state.errors else "COMPLETED",
            "error_count": len(state.errors),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        state.execution_metadata = meta
    return state


def build_graph() -> "StateGraph[GraphState]":
    """Construct and return the LangGraph ``StateGraph`` across all seven agents."""
    if StateGraph is None:
        raise ImportError("langgraph package is not installed")

    graph = StateGraph(GraphState)

    # Register agent nodes
    graph.add_node("data_validation", DataValidationAgent().run)
    graph.add_node("flood_risk", FloodRiskAgent().run)
    graph.add_node("uncertainty", UncertaintyAgent().run)
    graph.add_node("explainability", ExplainabilityAgent().run)
    graph.add_node("evidence_retrieval", EvidenceRetrievalAgent().run)
    graph.add_node("disaster_response", DisasterResponseAgent().run)
    graph.add_node("report_generation", ReportGenerationAgent().run)
    graph.add_node("validation_failed", _finalize_validation_failure)
    graph.add_node("end", _finalize_workflow)

    # Entry point
    graph.set_entry_point("data_validation")

    # Conditional routing after validation
    graph.add_conditional_edges(
        "data_validation",
        validation_condition,
        {"validation_failed": "validation_failed", "flood_risk": "flood_risk"},
    )

    # Sequential multi-agent progression
    graph.add_edge("flood_risk", "uncertainty")
    graph.add_edge("uncertainty", "explainability")
    graph.add_edge("explainability", "evidence_retrieval")
    graph.add_edge("evidence_retrieval", "disaster_response")
    graph.add_edge("disaster_response", "report_generation")
    graph.add_edge("report_generation", "end")
    graph.add_edge("validation_failed", "end")

    return graph


def run_aquaguard_workflow(
    raw_inputs: Optional[Dict[str, Any]] = None,
    max_retries: int = 1,
) -> Dict[str, Any]:
    """Execute the full 7-agent AquaGuard LangGraph workflow with bounded retry.

    Args:
        raw_inputs: Input dictionary matching :class:`DataValidationAgent` schema.
        max_retries: Number of retry attempts if transient runtime execution fails.

    Returns:
        Final serialized ``GraphState`` dictionary from LangGraph ``invoke``.
    """
    compiled = build_graph().compile()
    attempts = max(1, int(max_retries) + 1)
    last_exc: Optional[Exception] = None

    for attempt in range(1, attempts + 1):
        try:
            logger.info("Executing AquaGuard multi-agent workflow (attempt %d/%d)...", attempt, attempts)
            initial_state = GraphState(
                raw_inputs=raw_inputs,
                execution_metadata={"attempt": attempt, "started_at_utc": datetime.now(timezone.utc).isoformat()},
            )
            result = compiled.invoke(initial_state)
            return result
        except Exception as exc:  # pragma: no cover - defensive retry
            last_exc = exc
            logger.warning("Workflow execution attempt %d failed: %s", attempt, exc)

    raise RuntimeError(f"AquaGuard workflow failed after {attempts} attempt(s): {last_exc}")


__all__ = ["build_graph", "validation_condition", "run_aquaguard_workflow"]
