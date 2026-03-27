"""Mediation analysis: decomposing total causal effects.

Implements the standard Baron-Kenny / product-of-coefficients mediation
framework to decompose the total effect of a protected attribute on the
decision variable into:

  total_effect = direct_effect + sum(indirect_effects_through_each_mediator)

The direct effect is estimated by regressing the decision on the protected
attribute while controlling for ALL first-degree mediators simultaneously.

Each indirect effect through mediator M is estimated as:
  indirect_M = beta(protected_attr → M) * beta(M → decision | protected_attr)

This is the "product of coefficients" estimator, widely used in mediation
analysis (Preacher & Hayes, 2008).

All regressions use standardised variables for comparability.
"""

from __future__ import annotations

import logging

import networkx as nx
import numpy as np
import pandas as pd

from causalfair.data.schema import PathDecomposition
from causalfair.estimation.effects import _ols_beta_and_p, _MIN_STD

logger = logging.getLogger("causalfair.estimation.decomposition")


def decompose_effect(
    df: pd.DataFrame,
    protected_attr: str,
    decision: str,
    graph: nx.DiGraph,
) -> PathDecomposition:
    """Decompose the total effect of *protected_attr* on *decision*.

    Uses the mediation analysis approach:
    1. Total effect: regress decision on protected_attr (no controls).
    2. Direct effect: regress decision on protected_attr controlling for all
       first-degree mediators (direct successors of protected_attr that are
       also ancestors of decision).
    3. Indirect effects: for each mediator M, compute
       beta(protected_attr → M) * beta(M → decision | protected_attr).

    All coefficients use standardised variables.

    Parameters
    ----------
    df:
        Dataset containing all relevant columns.
    protected_attr:
        Column name of the protected attribute.
    decision:
        Column name of the decision variable.
    graph:
        The causal DAG.

    Returns
    -------
    PathDecomposition
        Decomposition of total, direct, and per-mediator indirect effects.
    """
    # Identify first-level mediators: direct successors of protected_attr
    # that are also ancestors of decision (or equal to it, which they're not)
    raw_mediators = list(graph.successors(protected_attr))
    # Keep only those that are ancestors of decision or direct predecessors
    ancestors_of_decision = nx.ancestors(graph, decision) | {decision}
    mediators = [m for m in raw_mediators if m in ancestors_of_decision and m != decision]

    logger.debug(
        "Decomposing effect of '%s' on '%s'. First-level mediators: %s",
        protected_attr,
        decision,
        mediators,
    )

    # Select available columns
    all_cols = [protected_attr, decision] + mediators
    available = [c for c in all_cols if c in df.columns]
    data = df[available].dropna()

    def _standardise(arr: np.ndarray) -> np.ndarray:
        std = arr.std()
        if std < _MIN_STD:
            return np.zeros_like(arr)
        return (arr - arr.mean()) / std

    std_data: dict[str, np.ndarray] = {
        col: _standardise(data[col].values.astype(float)) for col in available
    }

    n = len(data)

    # ── Total effect ──────────────────────────────────────────────────────────
    X_total = np.column_stack([np.ones(n), std_data[protected_attr]])
    y = std_data[decision]
    total_beta, _ = _ols_beta_and_p(X_total, y, coef_index=-1)
    logger.debug("Total effect of '%s' on '%s': %.4f", protected_attr, decision, total_beta)

    # ── Direct effect (controlling for all mediators) ─────────────────────────
    if mediators:
        available_mediators = [m for m in mediators if m in std_data]
        ctrl_cols = [std_data[m] for m in available_mediators]
        X_direct = np.column_stack([np.ones(n), *ctrl_cols, std_data[protected_attr]])
        direct_beta, _ = _ols_beta_and_p(X_direct, y, coef_index=-1)
    else:
        direct_beta = total_beta
    logger.debug("Direct effect of '%s' on '%s': %.4f", protected_attr, decision, direct_beta)

    # ── Indirect effects per mediator (product of coefficients) ───────────────
    indirect_effects: dict[str, float] = {}
    for mediator in mediators:
        if mediator not in std_data:
            continue
        # beta_a: protected_attr → mediator
        X_a = np.column_stack([np.ones(n), std_data[protected_attr]])
        beta_a, _ = _ols_beta_and_p(X_a, std_data[mediator], coef_index=-1)
        # beta_b: mediator → decision, controlling for protected_attr
        X_b = np.column_stack([np.ones(n), std_data[protected_attr], std_data[mediator]])
        beta_b, _ = _ols_beta_and_p(X_b, y, coef_index=-1)

        indirect_m = beta_a * beta_b
        indirect_effects[mediator] = float(indirect_m)
        logger.debug(
            "  Indirect via '%s': beta_a=%.4f * beta_b=%.4f = %.4f",
            mediator, beta_a, beta_b, indirect_m,
        )

    return PathDecomposition(
        protected_attribute=protected_attr,
        decision_variable=decision,
        total_effect=float(total_beta),
        direct_effect=float(direct_beta),
        indirect_effects=indirect_effects,
    )
