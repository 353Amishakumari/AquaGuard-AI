import pytest
from src.workflows.aquaguard_graph import build_graph
from src.workflows.state import GraphState
from src.agents.data_validation_agent import DataValidationAgent

def test_validation_failure(monkeypatch):
    """Ensure workflow routes to ``validation_failed`` when validation status is FAILED.

    The downstream agents should not populate their fields.
    """
    # Replace the validation agent to force failure.
    def fail_run(self, state: GraphState):
        state.validation = {"status": "FAILED"}
        return state
    monkeypatch.setattr(DataValidationAgent, "run", fail_run)

    graph = build_graph()
    compiled = graph.compile()
    # Invoke the compiled graph with a fresh state.
    result = compiled.invoke(GraphState())

    # ``result`` is a dict representing the final GraphState.
    validation = result.get("validation")
    # Validation status should be FAILED.
    assert validation is not None
    assert validation.get("status") == "FAILED"
    # No downstream data should be set.
    assert result.get("flood_prediction") is None
    assert result.get("uncertainty") is None
    assert result.get("explanations") is None
    assert result.get("retrieved_evidence") is None
    assert result.get("response_recommendations") is None
    assert result.get("generated_report") is None
    # Errors list should remain empty (validation failure is not an error).
    assert result.get("errors", []) == []
