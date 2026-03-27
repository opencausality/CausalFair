"""Tests for the FairnessAuditEngine."""

from __future__ import annotations

import networkx as nx
import pandas as pd
import pytest

from causalfair.audit.engine import FairnessAuditEngine
from causalfair.data.schema import AuditReport, ProtectedAttribute
from causalfair.exceptions import AuditError


class TestFairnessAuditEngine:
    def test_audit_returns_report(
        self,
        hiring_df: pd.DataFrame,
        hiring_graph: nx.DiGraph,
        protected_attr_gender: ProtectedAttribute,
    ) -> None:
        """audit() returns an AuditReport."""
        engine = FairnessAuditEngine()
        report = engine.audit(hiring_df, [protected_attr_gender], "hired", hiring_graph)
        assert isinstance(report, AuditReport)

    def test_report_has_paths(
        self,
        hiring_df: pd.DataFrame,
        hiring_graph: nx.DiGraph,
        protected_attr_gender: ProtectedAttribute,
    ) -> None:
        """Audit discovers at least 2 paths (direct + indirect)."""
        engine = FairnessAuditEngine()
        report = engine.audit(hiring_df, [protected_attr_gender], "hired", hiring_graph)
        assert len(report.all_paths) >= 2

    def test_verdict_is_valid(
        self,
        hiring_df: pd.DataFrame,
        hiring_graph: nx.DiGraph,
        protected_attr_gender: ProtectedAttribute,
    ) -> None:
        """Verdict is one of FAIR, UNFAIR, PARTIAL."""
        engine = FairnessAuditEngine()
        report = engine.audit(hiring_df, [protected_attr_gender], "hired", hiring_graph)
        assert report.overall_verdict in ("FAIR", "UNFAIR", "PARTIAL")

    def test_missing_decision_column_raises_audit_error(
        self,
        hiring_df: pd.DataFrame,
        hiring_graph: nx.DiGraph,
        protected_attr_gender: ProtectedAttribute,
    ) -> None:
        """AuditError raised when decision column is absent from dataset."""
        engine = FairnessAuditEngine()
        with pytest.raises(AuditError, match="not found"):
            engine.audit(hiring_df, [protected_attr_gender], "NONEXISTENT_COLUMN", hiring_graph)

    def test_missing_protected_attr_column_raises_audit_error(
        self,
        hiring_df: pd.DataFrame,
        hiring_graph: nx.DiGraph,
    ) -> None:
        """AuditError raised when a protected attribute column is absent."""
        bad_attr = ProtectedAttribute(name="NONEXISTENT_ATTR", legitimate_mediators=[])
        engine = FairnessAuditEngine()
        with pytest.raises(AuditError, match="not found"):
            engine.audit(hiring_df, [bad_attr], "hired", hiring_graph)

    def test_protected_attributes_listed_in_report(
        self,
        hiring_df: pd.DataFrame,
        hiring_graph: nx.DiGraph,
        protected_attr_gender: ProtectedAttribute,
    ) -> None:
        """Report lists the audited protected attributes."""
        engine = FairnessAuditEngine()
        report = engine.audit(hiring_df, [protected_attr_gender], "hired", hiring_graph)
        assert "gender" in report.protected_attributes

    def test_report_has_statistical_metrics(
        self,
        hiring_df: pd.DataFrame,
        hiring_graph: nx.DiGraph,
        protected_attr_gender: ProtectedAttribute,
    ) -> None:
        """Audit report includes statistical fairness metrics."""
        engine = FairnessAuditEngine()
        report = engine.audit(hiring_df, [protected_attr_gender], "hired", hiring_graph)
        assert report.statistical_metrics is not None
        assert hasattr(report.statistical_metrics, "demographic_parity_difference")
