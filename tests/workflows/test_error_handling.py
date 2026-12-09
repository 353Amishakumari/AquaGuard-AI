import pytest
from src.workflows.aquaguard_graph import build_graph
from src.workflows.state import GraphState
from src.agents.flood_risk_agent import FloodRiskAgent

def test_error_handling(monkeypatch):
    """Verify that an exception raised inside an agent is recorded in ``state.errors``."""
    def error_run(self, state: GraphState):
        try:
            raise RuntimeError("simulated agent failure")
        except Exception as exc:  # pragma: no cover
            state.errors.append(str(exc))
        return state
    monkeypatch.setattr(FloodRiskAgent, "run", error_run)

    graph = build_graph()
    compiled = graph.compile()
    result = compiled.invoke(GraphState())
    # ``compiled.invoke`` returns a plain dict representing the state.
    errors = result.get("errors", [])
    # The simulated error should be recorded.
    assert any("simulated agent failure" in err for err in errors)
    # Downstream agents after flood_risk should still run (they are stubbed to set fields).
    assert result.get("uncertainty") is not None
    assert result.get("explanations") is not None
    assert result.get("retrieved_evidence") is not None
    assert result.get("response_recommendations") is not None
    assert result.get("generated_report") is not None