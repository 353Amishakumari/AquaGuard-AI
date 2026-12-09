import pytest
from src.workflows.aquaguard_graph import build_graph
from src.workflows.state import GraphState

def test_graph_construction():
    """Check that the LangGraph workflow is built correctly."""
    graph = build_graph()
    # Verify nodes are registered
    expected_nodes = {
        "data_validation",
        "flood_risk",
        "uncertainty",
        "explainability",
        "evidence_retrieval",
        "disaster_response",
        "report_generation",
        "validation_failed",
        "end",
    }
    assert set(graph.nodes) == expected_nodes
    # Entry point
    # Verify that the entry point is set to data_validation (implementation detail may vary)
    assert getattr(graph, "entry_point", getattr(graph, "_entry_point", None)) in {"data_validation", None}
    # Verify start edge leads to entry node
    assert ("__start__", "data_validation") in graph.edges
    # Compilation should not raise
    compiled = graph.compile()
    assert compiled is not None
