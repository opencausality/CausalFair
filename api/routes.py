"""REST API routes for CausalFair."""

from __future__ import annotations

import logging
from typing import Any

import networkx as nx
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from causalfair.audit.engine import FairnessAuditEngine
from causalfair.config import get_settings
from causalfair.data.schema import AuditReport, ProtectedAttribute
from causalfair.exceptions import AuditError

logger = logging.getLogger("causalfair.api")

router = APIRouter()


class AuditRequest(BaseModel):
    """Request body for /audit."""

    records: list[dict[str, Any]]
    protected_attributes: list[ProtectedAttribute]
    decision_variable: str
    dag_edges: list[list[str]]


class HealthResponse(BaseModel):
    status: str
    significance_level: float
    effect_threshold: float


@router.post("/audit", response_model=AuditReport, summary="Run causal fairness audit")
def audit(request: AuditRequest) -> AuditReport:
    """Run a full causal fairness audit on the supplied dataset.

    ``dag_edges`` is a list of ``[source, target]`` pairs defining the causal DAG.
    ``records`` is the dataset in list-of-dicts format.
    """
    if not request.records:
        raise HTTPException(status_code=422, detail="records cannot be empty")

    df = pd.DataFrame(request.records)

    graph = nx.DiGraph()
    for edge in request.dag_edges:
        if len(edge) != 2:
            raise HTTPException(status_code=422, detail=f"Each edge must have exactly 2 nodes, got: {edge}")
        graph.add_edge(edge[0], edge[1])

    engine = FairnessAuditEngine()
    try:
        report = engine.audit(df, request.protected_attributes, request.decision_variable, graph)
    except AuditError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return report


@router.get("/health", response_model=HealthResponse, summary="Health check")
def health() -> HealthResponse:
    """Return service health and current configuration."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        significance_level=settings.significance_level,
        effect_threshold=settings.effect_threshold,
    )
