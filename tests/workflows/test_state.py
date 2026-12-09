import pytest
from src.workflows.state import GraphState

def test_graph_state_defaults():
    state = GraphState()
    assert state.raw_inputs is None
    assert state.validation is None
    assert state.errors == []
    # Ensure model can be serialized to dict without errors
    d = state.model_dump()
    assert isinstance(d, dict)
