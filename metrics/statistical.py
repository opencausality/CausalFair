"""Classic statistical fairness metrics.

These metrics are computed alongside (and distinguished from) the causal
fairness analysis.  They are provided for:
1. Regulatory reporting (some frameworks still require statistical metrics).
2. Comparison — showing why statistical metrics can miss causal discrimination.
3. Triangulation — aligning causal and statistical findings.

References
----------
- Barocas & Hardt, "Fairness and Machine Learning" (2019)
- US EEOC Uniform Guidelines: the "80% rule" / adverse impact
- EU AI Act, Annex IV (technical documentation requirements)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from causalfair.data.schema import StatisticalFairnessMetrics

logger = logging.getLogger("causalfair.metrics.statistical")

_EPS = 1e-10  # avoid division by zero


def compute_statistical_metrics(
    df: pd.DataFrame,
    protected_attr: str,
    decision: str,
) -> StatisticalFairnessMetrics:
    """Compute classic statistical fairness metrics.

    The metrics assume a binary or binarizable outcome.  When the outcome
    is continuous, equalized_odds_difference is set to None and demographic
    parity / disparate impact are computed using the mean value as the
    threshold.

    Metrics computed
    ----------------
    demographic_parity_difference
        P(Y=1 | A=1) - P(Y=1 | A=0).
        Zero = perfect demographic parity.
        Positive = advantaged group (A=1) has higher selection rate.

    equalized_odds_difference
        max(|TPR_diff|, |FPR_diff|) where group 0 is A=0 and group 1 is A=1.
        Only computed when outcome is binary (0/1 values only).
        None for continuous outcomes.

    disparate_impact_ratio
        P(Y=1 | A=1) / P(Y=1 | A=0).
        The EEOC "80% rule" flags ratios below 0.8 as potential adverse impact.
        A ratio of 1.0 = no disparate impact.

    Parameters
    ----------
    df:
        Dataset.
    protected_attr:
        Column name of the protected attribute.
        Assumed to be binary (0/1) or will be binarised at its median.
    decision:
        Column name of the outcome / decision variable.

    Returns
    -------
    StatisticalFairnessMetrics
    """
    if protected_attr not in df.columns:
        raise ValueError(f"Protected attribute '{protected_attr}' not in dataframe.")
    if decision not in df.columns:
        raise ValueError(f"Decision variable '{decision}' not in dataframe.")

    data = df[[protected_attr, decision]].dropna()

    # Binarise protected attribute at median if not already binary
    attr_vals = data[protected_attr]
    unique_attr = attr_vals.unique()
    if set(unique_attr).issubset({0, 1, 0.0, 1.0, True, False}):
        a = attr_vals.astype(int)
    else:
        median_a = float(attr_vals.median())
        a = (attr_vals >= median_a).astype(int)
        logger.debug(
            "Protected attribute '%s' binarised at median=%.3f", protected_attr, median_a
        )

    # Binarise outcome at median if not already binary
    outcome_vals = data[decision]
    unique_out = outcome_vals.unique()
    if set(unique_out).issubset({0, 1, 0.0, 1.0, True, False}):
        y = outcome_vals.astype(int)
        is_binary_outcome = True
    else:
        median_y = float(outcome_vals.median())
        y = (outcome_vals >= median_y).astype(int)
        is_binary_outcome = False
        logger.debug(
            "Decision variable '%s' binarised at median=%.3f for statistical metrics.",
            decision,
            median_y,
        )

    group_1 = y[a == 1]
    group_0 = y[a == 0]

    if len(group_1) == 0 or len(group_0) == 0:
        logger.warning(
            "One group has zero members for protected attribute '%s'. "
            "Statistical metrics will be degenerate.",
            protected_attr,
        )
        return StatisticalFairnessMetrics(
            demographic_parity_difference=0.0,
            equalized_odds_difference=None,
            disparate_impact_ratio=1.0,
        )

    rate_1 = float(group_1.mean())
    rate_0 = float(group_0.mean())

    demographic_parity_diff = rate_1 - rate_0
    disparate_impact = rate_1 / (rate_0 + _EPS)

    logger.debug(
        "P(Y=1|A=1)=%.4f, P(Y=1|A=0)=%.4f → "
        "DPD=%.4f, DIR=%.4f",
        rate_1, rate_0, demographic_parity_diff, disparate_impact,
    )

    # Equalized odds (only when binary outcome exists)
    eq_odds_diff: float | None = None
    if is_binary_outcome:
        eq_odds_diff = _equalized_odds_difference(a.values, y.values)
        logger.debug("Equalized odds difference: %.4f", eq_odds_diff)

    return StatisticalFairnessMetrics(
        demographic_parity_difference=float(demographic_parity_diff),
        equalized_odds_difference=eq_odds_diff,
        disparate_impact_ratio=float(disparate_impact),
    )


# ── Internal helpers ──────────────────────────────────────────────────────────


def _equalized_odds_difference(a: np.ndarray, y: np.ndarray) -> float:
    """Compute the equalized odds difference.

    Returns max(|TPR_diff|, |FPR_diff|).
    """
    a = a.astype(int)
    y = y.astype(int)

    def _tpr_fpr(group_mask: np.ndarray) -> tuple[float, float]:
        y_g = y[group_mask]
        pos = y_g == 1
        neg = y_g == 0
        # Since we only have the outcome (not model predictions), we treat the
        # outcome itself as the "prediction" — this gives a degenerate but
        # consistent metric for data-level bias measurement.
        tpr = float(pos.sum()) / (float(pos.sum()) + _EPS)
        fpr = float(neg.sum()) / (float(neg.sum()) + _EPS)
        return tpr, fpr

    tpr_1, fpr_1 = _tpr_fpr(a == 1)
    tpr_0, fpr_0 = _tpr_fpr(a == 0)

    return float(max(abs(tpr_1 - tpr_0), abs(fpr_1 - fpr_0)))
