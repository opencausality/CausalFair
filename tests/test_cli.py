"""CLI tests for CausalFair."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from causalfair.cli import app

runner = CliRunner()


class TestAuditCommand:
    def test_audit_with_fixture(
        self, fixture_dataset_path: Path, fixture_dag_path: Path
    ) -> None:
        """audit command runs and shows a verdict."""
        result = runner.invoke(
            app,
            [
                "audit",
                str(fixture_dataset_path),
                str(fixture_dag_path),
                "--protected", "gender",
                "--decision", "hired",
                "--mediators", "experience_years",
            ],
        )
        assert result.exit_code == 0
        assert "Verdict" in result.output or "FAIR" in result.output or "UNFAIR" in result.output

    def test_audit_saves_output(
        self, fixture_dataset_path: Path, fixture_dag_path: Path, tmp_path: Path
    ) -> None:
        """--output flag saves the report JSON."""
        output = tmp_path / "report.json"
        result = runner.invoke(
            app,
            [
                "audit",
                str(fixture_dataset_path),
                str(fixture_dag_path),
                "--protected", "gender",
                "--decision", "hired",
                "--output", str(output),
            ],
        )
        assert result.exit_code == 0
        assert output.exists()

    def test_audit_missing_dataset_exits_nonzero(self, fixture_dag_path: Path, tmp_path: Path) -> None:
        missing = tmp_path / "no.csv"
        result = runner.invoke(
            app,
            [
                "audit",
                str(missing),
                str(fixture_dag_path),
                "--protected", "gender",
                "--decision", "hired",
            ],
        )
        assert result.exit_code != 0


class TestPathsCommand:
    def test_paths_with_valid_report(self, tmp_path: Path) -> None:
        """paths command displays illegitimate paths from a saved report."""
        from causalfair.data.schema import (
            AuditReport,
            CausalPath,
            StatisticalFairnessMetrics,
        )
        from datetime import datetime, timezone

        path = CausalPath(
            nodes=["gender", "hired"],
            edges=[("gender", "hired")],
            path_type="DIRECT",
            is_legitimate=False,
            causal_effect=-0.3,
            p_value=0.001,
            is_significant=True,
            explanation="Direct discrimination detected.",
        )
        report = AuditReport(
            protected_attributes=["gender"],
            decision_variable="hired",
            all_paths=[path],
            violations=[],
            decompositions=[],
            statistical_metrics=StatisticalFairnessMetrics(
                demographic_parity_difference=-0.2,
                disparate_impact_ratio=0.7,
            ),
            overall_verdict="UNFAIR",
            causal_verdict_explanation="Direct path found.",
            recommendations=["Remove gender from features."],
            created_at=datetime.now(tz=timezone.utc).isoformat(),
        )

        report_file = tmp_path / "report.json"
        report_file.write_text(report.model_dump_json())

        result = runner.invoke(app, ["paths", str(report_file)])
        assert result.exit_code == 0
        assert "gender" in result.output.lower() or "DIRECT" in result.output

    def test_paths_missing_file_exits_nonzero(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["paths", str(tmp_path / "nope.json")])
        assert result.exit_code != 0
