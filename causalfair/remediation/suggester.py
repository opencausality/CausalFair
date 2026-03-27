"""Remediation suggestion generation.

For each fairness violation, this module generates concrete, actionable
remediation suggestions tailored to the path type and severity.

The suggestions are designed to be:
1. Technically actionable (data-level, model-level, or process-level)
2. Legally framed (EU AI Act, EEOC alignment)
3. Prioritised by feasibility and impact
"""

from __future__ import annotations

import logging

import networkx as nx

from causalfair.data.schema import FairnessViolation

logger = logging.getLogger("causalfair.remediation.suggester")


def suggest_remediations(
    violation: FairnessViolation,
    graph: nx.DiGraph,
) -> list[str]:
    """Generate specific remediation suggestions for a fairness violation.

    Suggestions are tailored to:
    - Path type (DIRECT vs INDIRECT)
    - Severity level (CRITICAL, HIGH, MEDIUM, LOW)
    - Graph structure (available mediators, upstream variables)

    Parameters
    ----------
    violation:
        The fairness violation to address.
    graph:
        The causal DAG (used to identify structural context).

    Returns
    -------
    list[str]
        Ordered list of remediation suggestions (most impactful first).
    """
    path = violation.path
    path_type = path.path_type
    severity = violation.severity
    nodes = path.nodes
    protected_attr = nodes[0]
    decision = nodes[-1]

    suggestions: list[str] = []

    if path_type == "DIRECT":
        suggestions.extend(_direct_path_remediations(protected_attr, decision, severity))
    elif path_type == "INDIRECT":
        mediators = nodes[1:-1]
        suggestions.extend(_indirect_path_remediations(protected_attr, decision, mediators, severity, graph))
    else:  # SPURIOUS
        suggestions.extend(_spurious_path_remediations(protected_attr, decision, nodes))

    # Universal suggestions for HIGH/CRITICAL
    if severity in ("CRITICAL", "HIGH"):
        suggestions.extend(_high_severity_universal(protected_attr, decision, severity))

    # Deduplication while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for s in suggestions:
        if s not in seen:
            seen.add(s)
            unique.append(s)

    logger.debug(
        "Generated %d remediation suggestions for path %s (severity=%s)",
        len(unique),
        " → ".join(nodes),
        severity,
    )
    return unique


# ── Path-type-specific suggestions ────────────────────────────────────────────


def _direct_path_remediations(
    protected_attr: str,
    decision: str,
    severity: str,
) -> list[str]:
    return [
        f"Remove '{protected_attr}' as a direct input feature to the '{decision}' model. "
        "A direct causal path from a protected attribute to a decision variable "
        "constitutes direct discrimination under EU AI Act Annex III and EEOC guidelines.",
        f"Audit your training pipeline to ensure '{protected_attr}' (and any proxies for it) "
        f"are not used as direct predictors of '{decision}'.",
        f"Consider applying a fairness constraint (e.g. demographic parity penalty) "
        f"in the '{decision}' model training objective as an interim measure while "
        "the root cause is investigated.",
        f"Document this finding in your AI system's technical documentation as required "
        "by EU AI Act Art. 11 and Annex IV.",
        f"Apply input pre-processing: use an adversarial debiasing approach to remove "
        f"information about '{protected_attr}' from features before training.",
    ]


def _indirect_path_remediations(
    protected_attr: str,
    decision: str,
    mediators: list[str],
    severity: str,
    graph: nx.DiGraph,
) -> list[str]:
    mediator_str = " → ".join(mediators)
    suggestions = [
        f"The path '{protected_attr} → {mediator_str} → {decision}' represents an "
        f"illegitimate indirect effect. Consider whether '{mediators[0]}' is truly "
        "job-relevant or task-relevant before including it in the model.",
        f"If '{mediators[0]}' is retained as a feature, apply reweighting or "
        "causal regularisation to remove the component of its variation that is "
        f"caused by '{protected_attr}'.",
        f"Use residualisation: replace '{mediators[0]}' with the residuals from "
        f"regressing '{mediators[0]}' on '{protected_attr}'. This removes the "
        "discriminatory component while preserving the legitimate signal.",
    ]
    if len(mediators) > 1:
        suggestions.append(
            f"For multi-step indirect paths ({mediator_str}), consider removing the "
            "earliest illegitimate mediator from the model feature set to break "
            "the entire downstream chain."
        )
    suggestions.append(
        f"Conduct a proportionality assessment: if '{mediators[0]}' is deemed "
        "job-relevant, document the legal basis under EU AI Act Art. 9(7) and "
        "ensure the use is proportionate to the legitimate aim pursued."
    )
    return suggestions


def _spurious_path_remediations(
    protected_attr: str,
    decision: str,
    nodes: list[str],
) -> list[str]:
    confounders = nodes[1:-1]
    return [
        f"The spurious path through {confounders} reflects confounding (a common cause), "
        "not direct discrimination. However, monitor for proxy discrimination if any "
        "confounder is correlated with protected group membership.",
        f"Adjust for confounders {confounders} in your model to ensure the estimated "
        f"effect of '{protected_attr}' is not confounded by these variables.",
        "Document this confounding structure in your bias risk assessment (EU AI Act Art. 9).",
    ]


def _high_severity_universal(
    protected_attr: str,
    decision: str,
    severity: str,
) -> list[str]:
    prefix = "IMMEDIATE ACTION REQUIRED: " if severity == "CRITICAL" else ""
    return [
        f"{prefix}Conduct a formal disparate impact analysis under applicable law "
        f"(EU AI Act, EEOC, or local equivalent) for the '{protected_attr}' → '{decision}' effect.",
        f"{prefix}Establish a human review mechanism for '{decision}' decisions "
        "that disproportionately affect the protected group, as required under "
        "EU AI Act Annex III for high-risk AI systems.",
        "Engage a qualified fairness auditor to validate these findings before "
        "the model is deployed or updated in production.",
        "Log and monitor '{protected_attr}' group disparities in '{decision}' outcomes "
        "on an ongoing basis (EU AI Act Art. 9 – continuous risk monitoring).",
    ]
