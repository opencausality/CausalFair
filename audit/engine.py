"""Fairness audit orchestration engine.

The FairnessAuditEngine is the central component of CausalFair.  It
orchestrates the entire audit pipeline:

1. Find all causal paths from each protected attribute to the decision.
2. Classify each path (DIRECT / INDIRECT / SPURIOUS).
3. Estimate the causal effect along each path.
4. Determine legitimacy of each path.
5. Flag violations: illegitimate paths with significant effects.
6. Decompose total effect into direct and indirect components.
7. Compute classic statistical fairness metrics.
8. Generate recommendations.
9. Return a complete AuditReport.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import networkx as nx
import pandas as pd

from causalfair.config import CausalFairSettings, get_settings
from causalfair.data.schema import (
    AuditReport,
    CausalPath,
    FairnessViolation,
    PathDecomposition,
    ProtectedAttribute,
    StatisticalFairnessMetrics,
)
from causalfair.estimation.decomposition import decompose_effect
from causalfair.estimation.effects import estimate_path_effect
from causalfair.exceptions import AuditError
from causalfair.metrics.statistical import compute_statistical_metrics
from causalfair.paths.classifier import classify_path
from causalfair.paths.finder import find_all_paths, paths_to_edges
from causalfair.paths.legitimacy import get_violation_severity, is_path_legitimate
from causalfair.remediation.suggester import suggest_remediations

logger = logging.getLogger("causalfair.audit.engine")


class FairnessAuditEngine:
    """Orchestrates the full causal fairness audit.

    Parameters
    ----------
    settings:
        Application settings.  Defaults to the global settings singleton.
    """

    def __init__(self, settings: CausalFairSettings | None = None) -> None:
        self.settings = settings or get_settings()

    def audit(
        self,
        df: pd.DataFrame,
        protected_attrs: list[ProtectedAttribute],
        decision: str,
        graph: nx.DiGraph,
    ) -> AuditReport:
        """Run a full causal fairness audit.

        Parameters
        ----------
        df:
            Dataset containing all protected attributes, mediators, and the
            decision variable as columns.
        protected_attrs:
            List of ProtectedAttribute objects describing each protected
            variable and its legitimate mediators.
        decision:
            Column name of the decision / outcome variable.
        graph:
            Causal DAG as a NetworkX DiGraph.

        Returns
        -------
        AuditReport
            Complete audit results including paths, violations, decompositions,
            statistical metrics, and recommendations.

        Raises
        ------
        AuditError
            If the audit cannot be completed due to data or graph issues.
        """
        if decision not in df.columns:
            raise AuditError(f"Decision variable '{decision}' not found in dataset.")

        for attr in protected_attrs:
            if attr.name not in df.columns:
                raise AuditError(
                    f"Protected attribute '{attr.name}' not found in dataset."
                )

        logger.info(
            "Starting fairness audit: %d protected attributes, decision='%s', "
            "%d rows, %d DAG nodes",
            len(protected_attrs),
            decision,
            len(df),
            graph.number_of_nodes(),
        )

        all_paths: list[CausalPath] = []
        all_violations: list[FairnessViolation] = []
        decompositions: list[PathDecomposition] = []

        attr_map = {pa.name: pa for pa in protected_attrs}

        for pa in protected_attrs:
            logger.info("Auditing protected attribute: '%s'", pa.name)

            # Step 1: Find all paths
            raw_paths = find_all_paths(graph, pa.name, decision)
            if not raw_paths:
                logger.warning(
                    "No paths found from '%s' to '%s'. Skipping this attribute.",
                    pa.name,
                    decision,
                )
                continue

            for raw_path in raw_paths:
                causal_path = self._audit_single_path(
                    raw_path, df, graph, pa, decision
                )
                all_paths.append(causal_path)

                # Step 5: Detect violations
                if not causal_path.is_legitimate and causal_path.is_significant:
                    if abs(causal_path.causal_effect) >= self.settings.effect_threshold:
                        violation = self._create_violation(causal_path, graph)
                        all_violations.append(violation)

            # Step 6: Effect decomposition
            try:
                decomp = decompose_effect(df, pa.name, decision, graph)
                decompositions.append(decomp)
            except Exception as exc:
                logger.warning(
                    "Effect decomposition failed for '%s': %s. Skipping.", pa.name, exc
                )

        # Step 7: Statistical metrics (for first protected attribute)
        primary_attr = protected_attrs[0].name
        try:
            stat_metrics = compute_statistical_metrics(df, primary_attr, decision)
        except Exception as exc:
            logger.warning("Statistical metrics computation failed: %s", exc)
            stat_metrics = StatisticalFairnessMetrics(
                demographic_parity_difference=0.0,
                disparate_impact_ratio=1.0,
            )

        # Step 8: Generate recommendations
        recommendations = self._generate_recommendations(
            all_violations, all_paths, protected_attrs, decision
        )

        # Step 9: Overall verdict
        verdict, verdict_explanation = self._compute_verdict(all_violations, all_paths)

        report = AuditReport(
            protected_attributes=[pa.name for pa in protected_attrs],
            decision_variable=decision,
            all_paths=all_paths,
            violations=all_violations,
            decompositions=decompositions,
            statistical_metrics=stat_metrics,
            overall_verdict=verdict,
            causal_verdict_explanation=verdict_explanation,
            recommendations=recommendations,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        logger.info(
            "Audit complete: %d paths analyzed, %d violations found, verdict=%s",
            len(all_paths),
            len(all_violations),
            verdict,
        )
        return report

    # ── Internal methods ──────────────────────────────────────────────────────

    def _audit_single_path(
        self,
        raw_path: list[str],
        df: pd.DataFrame,
        graph: nx.DiGraph,
        pa: ProtectedAttribute,
        decision: str,
    ) -> CausalPath:
        """Process a single raw path into a CausalPath with all annotations."""
        path_str = " → ".join(raw_path)
        logger.debug("Analyzing path: %s", path_str)

        # Classify
        path_type = classify_path(raw_path, graph, pa.name, decision)

        # Check if columns for path are available
        missing_cols = [n for n in raw_path if n not in df.columns]
        if missing_cols:
            logger.warning(
                "Path %s has nodes not in dataset: %s. Effect will be 0.",
                path_str, missing_cols,
            )
            effect, p_value = 0.0, 1.0
        else:
            # Estimate effect
            try:
                effect, p_value = estimate_path_effect(raw_path, df)
            except Exception as exc:
                logger.warning("Effect estimation failed for path %s: %s", path_str, exc)
                effect, p_value = 0.0, 1.0

        is_significant = p_value < self.settings.significance_level
        legitimate = is_path_legitimate(raw_path, path_type, pa)

        # Build explanation
        explanation = self._explain_path(
            raw_path, path_type, legitimate, effect, p_value, pa, is_significant
        )

        return CausalPath(
            nodes=raw_path,
            edges=paths_to_edges(raw_path),
            path_type=path_type,
            is_legitimate=legitimate,
            causal_effect=effect,
            p_value=p_value,
            is_significant=is_significant,
            explanation=explanation,
        )

    def _create_violation(
        self,
        path: CausalPath,
        graph: nx.DiGraph,
    ) -> FairnessViolation:
        """Create a FairnessViolation from an illegitimate significant path."""
        severity = get_violation_severity(path, path.causal_effect)

        if path.path_type == "DIRECT":
            explanation = (
                f"DIRECT DISCRIMINATION DETECTED: '{path.nodes[0]}' has a direct "
                f"causal effect of {path.causal_effect:+.4f} on '{path.nodes[-1]}' "
                f"(p={path.p_value:.4f}). No intermediate justifiable variable exists "
                "on this path. This constitutes direct discrimination under EU AI Act "
                "Annex III and EEOC guidelines."
            )
        else:
            mediators = path.nodes[1:-1]
            explanation = (
                f"INDIRECT ILLEGITIMATE DISCRIMINATION: '{path.nodes[0]}' influences "
                f"'{path.nodes[-1]}' through {mediators} with a path effect of "
                f"{path.causal_effect:+.4f} (p={path.p_value:.4f}). "
                f"The mediator(s) {mediators} are not declared as legitimate mediators, "
                "suggesting they encode bias rather than genuine merit."
            )

        # Build dummy violation to get suggestions (suggestions need the violation object)
        temp_violation = FairnessViolation(
            path=path,
            severity=severity,
            explanation=explanation,
            remediation_suggestions=[],
        )
        remediations = suggest_remediations(temp_violation, graph)

        return FairnessViolation(
            path=path,
            severity=severity,
            explanation=explanation,
            remediation_suggestions=remediations,
        )

    def _explain_path(
        self,
        raw_path: list[str],
        path_type: str,
        legitimate: bool,
        effect: float,
        p_value: float,
        pa: ProtectedAttribute,
        is_significant: bool,
    ) -> str:
        path_str = " → ".join(raw_path)
        sig_str = f"p={p_value:.4f} ({'significant' if is_significant else 'not significant'})"
        effect_str = f"effect={effect:+.4f}"

        if path_type == "DIRECT":
            return (
                f"Direct path {path_str}. {effect_str}, {sig_str}. "
                f"{'ILLEGITIMATE: direct discrimination (no mediators).' if not legitimate else 'Legitimate.'}"
            )
        elif path_type == "INDIRECT":
            mediators = raw_path[1:-1]
            if legitimate:
                return (
                    f"Indirect path {path_str} through {mediators}. {effect_str}, {sig_str}. "
                    f"LEGITIMATE: all mediators {mediators} are in legitimate_mediators "
                    f"({pa.legitimate_mediators})."
                )
            else:
                illegitimate_mediators = [m for m in mediators if m not in pa.legitimate_mediators]
                return (
                    f"Indirect path {path_str} through {mediators}. {effect_str}, {sig_str}. "
                    f"ILLEGITIMATE: mediators {illegitimate_mediators} are not declared as "
                    f"legitimate. Only {pa.legitimate_mediators} are accepted."
                )
        else:  # SPURIOUS
            confounders = raw_path[1:-1]
            return (
                f"Spurious path {path_str} through confounders {confounders}. "
                f"{effect_str}, {sig_str}. LEGITIMATE: spurious paths reflect confounding, "
                "not causal discrimination."
            )

    def _generate_recommendations(
        self,
        violations: list[FairnessViolation],
        all_paths: list[CausalPath],
        protected_attrs: list[ProtectedAttribute],
        decision: str,
    ) -> list[str]:
        """Generate a prioritised list of recommendations for the report."""
        recommendations: list[str] = []

        critical = [v for v in violations if v.severity == "CRITICAL"]
        high = [v for v in violations if v.severity == "HIGH"]
        medium = [v for v in violations if v.severity == "MEDIUM"]

        if critical:
            recommendations.append(
                f"IMMEDIATE: Address {len(critical)} CRITICAL violation(s). "
                "These represent direct discrimination and may expose the organisation "
                "to legal liability under EU AI Act, EEOC, or local law."
            )
        if high:
            recommendations.append(
                f"HIGH PRIORITY: Investigate {len(high)} HIGH severity violation(s) "
                "before next model deployment."
            )
        if medium:
            recommendations.append(
                f"MEDIUM PRIORITY: Review {len(medium)} MEDIUM severity violation(s) "
                "in the next model update cycle."
            )

        if not violations:
            recommendations.append(
                "No causal fairness violations detected with current settings. "
                "Consider re-running with a lower effect_threshold for deeper scrutiny."
            )
        else:
            recommendations.append(
                "Maintain ongoing monitoring: re-run this audit after each model retrain "
                "and after significant changes to the training data distribution."
            )
            recommendations.append(
                "Document all violations and remediation steps in your AI system's "
                "risk management documentation (EU AI Act Art. 9)."
            )

        # Path-specific recommendations
        direct_paths = [p for p in all_paths if p.path_type == "DIRECT" and not p.is_legitimate]
        if direct_paths:
            attr_names = list({p.nodes[0] for p in direct_paths})
            recommendations.append(
                f"Consider whether '{', '.join(attr_names)}' should be removed from "
                f"the model's feature set entirely to eliminate direct causal paths."
            )

        return recommendations

    def _compute_verdict(
        self,
        violations: list[FairnessViolation],
        all_paths: list[CausalPath],
    ) -> tuple[str, str]:
        """Compute the overall verdict and explanation."""
        if not violations:
            return (
                "FAIR",
                "No significant illegitimate causal paths detected. "
                "All causal influence from protected attributes on the decision "
                "flows through legitimate mediators or is statistically insignificant.",
            )

        critical_or_high = [v for v in violations if v.severity in ("CRITICAL", "HIGH")]
        if critical_or_high:
            paths_desc = "; ".join(
                " → ".join(v.path.nodes) for v in critical_or_high[:3]
            )
            return (
                "UNFAIR",
                f"Detected {len(critical_or_high)} HIGH or CRITICAL violation(s). "
                f"Illegitimate causal paths: {paths_desc}. "
                "The model exhibits discriminatory causal mechanisms that require "
                "immediate remediation.",
            )

        return (
            "PARTIAL",
            f"Detected {len(violations)} LOW or MEDIUM violation(s). "
            "Minor illegitimate causal effects exist but are below the HIGH threshold. "
            "Review recommended paths and consider targeted remediation.",
        )
