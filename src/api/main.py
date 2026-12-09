"""FastAPI service for AquaGuard AI health checks and multi-agent flood assessment."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agents.evidence_retrieval_agent import EvidenceRetrievalAgent
from src.workflows.aquaguard_graph import run_aquaguard_workflow

app = FastAPI(
    title="AquaGuard AI API",
    description=(
        "Uncertainty-Aware Multimodal Flood Intelligence & Disaster Response API. "
        "Outputs represent decision-support analyses, not statutory emergency warnings."
    ),
    version="1.0.0",
)


class AssessmentRequest(BaseModel):
    """Input payload for running the 7-agent AquaGuard workflow."""

    raw_inputs: Optional[Dict[str, Any]] = Field(default=None)


class RAGQueryRequest(BaseModel):
    """Input payload for NDMA/IMD/OSDMA evidence retrieval."""

    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=15)


@app.get("/health")
def health_check() -> Dict[str, str]:
    """Liveness and readiness check endpoint."""
    return {"status": "healthy", "service": "aquaguard-ai"}


@app.post("/assess")
def run_assessment(req: AssessmentRequest) -> Dict[str, Any]:
    """Run the 7-agent LangGraph workflow on supplied flood inputs."""
    if req.raw_inputs is None:
        raise HTTPException(status_code=400, detail="raw_inputs payload is required.")
    result = run_aquaguard_workflow(raw_inputs=req.raw_inputs)
    return {
        "validation": result.get("validation"),
        "flood_prediction": result.get("flood_prediction"),
        "uncertainty": result.get("uncertainty"),
        "explanations": result.get("explanations"),
        "retrieved_evidence": result.get("retrieved_evidence"),
        "response_recommendations": result.get("response_recommendations"),
        "generated_report": result.get("generated_report"),
        "execution_metadata": result.get("execution_metadata"),
        "errors": result.get("errors", []),
    }


@app.post("/rag/query")
def query_evidence(req: RAGQueryRequest) -> Dict[str, Any]:
    """Query the Phase 9 NDMA/IMD/OSDMA RAG index."""
    return EvidenceRetrievalAgent().retrieve(query=req.query, top_k=req.top_k)
