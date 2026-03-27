"""Core Pydantic data models for CausalFair.

These models are used throughout the system — from data loading through
path estimation to report generation.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ProtectedAttribute(BaseModel):
    """A protected attribute and the mediators through which indirect causal
    influence is considered legitimate.

    Examples
    --------
    ProtectedAttribute(
        name="gender",
        legitimate_mediators=["experience_years", "education"],
    )
    """

    name: str = Field(description="Column name of the protected attribute (e.g. 'gender').")
    legitimate_mediators: list[str] = Field(
        default_factory=list,
        description=(
            "Columns whose intermediate role on the path from this attribute "
            "to the decision is considered legally and ethically acceptable. "
            "E.g. experience_years: gender may influence years of experience "
            "due to societal factors, but that indirect effect is legitimate "
            "because the mediator itself (experience) is job-relevant."
        ),
    )


class CausalPath(BaseModel):
    """A single causal path from a protected attribute to the decision variable.

    A path may be direct (no mediators), indirect (one or more mediators),
    or spurious (passing through a common cause).
    """

    nodes: list[str] = Field(description="Ordered list of node names along this path.")
    edges: list[tuple[str, str]] = Field(description="Directed edges that make up this path.")
    path_type: Literal["DIRECT", "INDIRECT", "SPURIOUS"] = Field(
        description=(
            "DIRECT: path is [protected_attr, decision] with no intermediaries. "
            "INDIRECT: path passes through one or more mediators. "
            "SPURIOUS: path passes through a common cause (confounder)."
        )
    )
    is_legitimate: bool = Field(
        description=(
            "Whether this path is considered legitimate under the supplied "
            "ProtectedAttribute configuration. DIRECT paths are never legitimate. "
            "INDIRECT paths are legitimate only if ALL mediators appear in "
            "legitimate_mediators."
        )
    )
    causal_effect: float = Field(
        description="Estimated standardised causal effect along this path (product of beta coefficients)."
    )
    p_value: float = Field(
        description="Approximate p-value for the path effect (derived from the weakest link regression)."
    )
    is_significant: bool = Field(
        description="True when p_value < significance_level threshold."
    )
    explanation: str = Field(
        description="Human-readable explanation of why this path has this classification."
    )


class PathDecomposition(BaseModel):
    """Mediation analysis decomposition of the total effect of a protected
    attribute on the decision variable.

    total_effect = direct_effect + sum(indirect_effects.values())
    """

    protected_attribute: str
    decision_variable: str
    total_effect: float = Field(description="Total regression coefficient (no mediator controls).")
    direct_effect: float = Field(
        description="Effect remaining after controlling for all first-level mediators."
    )
    indirect_effects: dict[str, float] = Field(
        description="Mapping from mediator name to the indirect effect channelled through it."
    )


class FairnessViolation(BaseModel):
    """A specific fairness violation detected in the audit.

    A violation occurs when an illegitimate path carries a statistically
    significant causal effect above the configured effect threshold.
    """

    path: CausalPath
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"] = Field(
        description=(
            "CRITICAL: direct path with large effect. "
            "HIGH: direct path with moderate effect, or indirect illegitimate path with large effect. "
            "MEDIUM: indirect illegitimate path with moderate effect. "
            "LOW: any illegitimate path with small but significant effect."
        )
    )
    explanation: str = Field(description="Explanation of why this constitutes a violation.")
    remediation_suggestions: list[str] = Field(
        description="Actionable steps to remediate this violation."
    )


class StatisticalFairnessMetrics(BaseModel):
    """Classic statistical fairness metrics, computed alongside causal analysis.

    These are provided for comparison and regulatory reporting.  CausalFair's
    primary analysis is causal, not statistical, but regulators may require both.
    """

    demographic_parity_difference: float = Field(
        description="P(Y=1 | A=1) - P(Y=1 | A=0).  Zero means demographic parity."
    )
    equalized_odds_difference: float | None = Field(
        default=None,
        description=(
            "Max absolute difference in true-positive and false-positive rates across groups. "
            "None when the outcome is continuous."
        ),
    )
    disparate_impact_ratio: float = Field(
        description=(
            "P(Y=1 | A=1) / P(Y=1 | A=0).  "
            "The '80% rule' (US EEOC) flags ratios below 0.8 as adverse impact."
        )
    )


class AuditReport(BaseModel):
    """Complete causal fairness audit report.

    This is the top-level output of FairnessAuditEngine.audit().
    It contains all paths, violations, effect decompositions, statistical
    metrics, and a final verdict.
    """

    protected_attributes: list[str] = Field(description="Names of all audited protected attributes.")
    decision_variable: str = Field(description="Name of the decision/outcome variable.")
    all_paths: list[CausalPath] = Field(description="Every causal path found in the DAG.")
    violations: list[FairnessViolation] = Field(
        description="All significant illegitimate paths (empty = no violations)."
    )
    decompositions: list[PathDecomposition] = Field(
        description="Effect decomposition for each protected attribute."
    )
    statistical_metrics: StatisticalFairnessMetrics = Field(
        description="Classic statistical fairness metrics for reference."
    )
    overall_verdict: Literal["FAIR", "UNFAIR", "PARTIAL"] = Field(
        description=(
            "FAIR: no significant illegitimate effects found. "
            "UNFAIR: one or more HIGH or CRITICAL violations. "
            "PARTIAL: only LOW or MEDIUM violations, or mixed results."
        )
    )
    causal_verdict_explanation: str = Field(
        description="Plain-language explanation of the overall verdict."
    )
    recommendations: list[str] = Field(
        description="Prioritised list of recommended actions."
    )
    created_at: str = Field(description="ISO-8601 timestamp of when the audit was run.")
