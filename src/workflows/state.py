"""Workflow state model for Phase 10.

Defines a typed container that is passed between all agents in the LangGraph
workflow. All fields are optional and default to ``None`` (or empty list for
``errors``) so that agents can populate only what they need.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class GraphState(BaseModel):
    """Typed state shared across the LangGraph workflow.

    The fields correspond to the outputs of the seven agents. Types are deliberately
    generic (``Dict[str, Any]``) because the concrete schema will be defined later
    when the real implementations are added.
    """

    raw_inputs: Optional[Dict[str, Any]] = Field(default=None, description="Original inputs, e.g. uploaded files or query parameters.")
    validation: Optional[Dict[str, Any]] = Field(default=None, description="Result of data validation, including status flags.")
    flood_prediction: Optional[Dict[str, Any]] = Field(default=None, description="Flood risk model output.")
    uncertainty: Optional[Dict[str, Any]] = Field(default=None, description="Predictive uncertainty metrics.")
    explanations: Optional[Dict[str, Any]] = Field(default=None, description="Explainability information for the prediction.")
    retrieved_evidence: Optional[Dict[str, Any]] = Field(default=None, description="Evidence retrieved from the Phase 9 RAG system.")
    response_recommendations: Optional[Dict[str, Any]] = Field(default=None, description="Actionable disaster‑response recommendations.")
    generated_report: Optional[Dict[str, Any]] = Field(default=None, description="Final report data structure.")
    errors: List[str] = Field(default_factory=list, description="Accumulated error messages from any agent.")
    execution_metadata: Optional[Dict[str, Any]] = Field(default=None, description="Timing, version, or other meta information.")
