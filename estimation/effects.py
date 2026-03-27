"""Causal effect estimation along paths using regression coefficients.

For a path [A, B, C, D] the path effect is estimated as the product of
the regression coefficients at each step, controlling for prior path nodes:

  effect(A→B→C→D) ≈ beta(A→B) * beta(B→C | A) * beta(C→D | A,B)

This is the standard "product-of-coefficients" approach used in mediation
analysis (Baron & Kenny, 1986; Sobel, 1982).

All coefficients are estimated via OLS regression using numpy.  p-values
are computed using the t-distribution.  The reported path p-value is the
maximum (most conservative) p-value across all steps of the path — i.e. the
path is considered significant only if all links are individually significant.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger("causalfair.estimation.effects")

_MIN_STD = 1e-10  # avoid division by zero when column is constant


def estimate_path_effect(
    path: list[str],
    df: pd.DataFrame,
) -> tuple[float, float]:
    """Estimate the causal effect along a multi-step path.

    Uses the product-of-coefficients approach:
    - For each consecutive pair (X_i, X_{i+1}) in the path:
      Regress X_{i+1} on X_i, controlling for all prior nodes in the path.
    - Path effect = product of all standardised beta coefficients.
    - Path p-value = maximum individual-step p-value (most conservative).

    All variables are standardised (z-scored) before regression so that
    coefficients are directly comparable across paths.

    Parameters
    ----------
    path:
        Ordered list of node names.  Must have at least 2 elements.
    df:
        Dataset containing all path nodes as columns.

    Returns
    -------
    tuple[float, float]
        ``(effect_size, p_value)`` where ``effect_size`` is the standardised
        product-of-coefficients estimate and ``p_value`` is the most
        conservative step-level p-value.

    Raises
    ------
    ValueError
        If the path has fewer than 2 nodes or required columns are missing.
    """
    if len(path) < 2:
        raise ValueError(f"Path must have at least 2 nodes, got {path!r}")

    missing = [node for node in path if node not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in dataset: {missing}")

    # Standardise all path variables
    data = df[path].copy().dropna()
    if len(data) < 10:
        logger.warning("Only %d rows available for path %s; estimate may be unreliable.", len(data), path)

    standardised: dict[str, np.ndarray] = {}
    for col in path:
        arr = data[col].values.astype(float)
        std = arr.std()
        if std < _MIN_STD:
            logger.warning(
                "Column '%s' has near-zero standard deviation (%.2e); "
                "coefficient will be zero.",
                col, std,
            )
            standardised[col] = np.zeros_like(arr)
        else:
            standardised[col] = (arr - arr.mean()) / std

    betas: list[float] = []
    p_values: list[float] = []

    for step_idx in range(len(path) - 1):
        cause_name = path[step_idx]
        effect_name = path[step_idx + 1]
        control_names = path[:step_idx]  # all prior nodes

        y = standardised[effect_name]
        # Regressor matrix: intercept + control variables + cause
        x_cols = [np.ones(len(y))]
        for ctrl in control_names:
            x_cols.append(standardised[ctrl])
        x_cols.append(standardised[cause_name])
        X = np.column_stack(x_cols)

        beta, p_val = _ols_beta_and_p(X, y, coef_index=-1)
        betas.append(beta)
        p_values.append(p_val)

        logger.debug(
            "  Step %d: %s → %s (controls=%s): beta=%.4f, p=%.4f",
            step_idx + 1,
            cause_name,
            effect_name,
            control_names,
            beta,
            p_val,
        )

    # Path effect = product of individual step coefficients
    path_effect = float(np.prod(betas)) if betas else 0.0
    # Most conservative p-value
    path_p_value = float(max(p_values)) if p_values else 1.0

    logger.debug(
        "Path %s: effect=%.4f, p=%.4f",
        " → ".join(path),
        path_effect,
        path_p_value,
    )
    return path_effect, path_p_value


# ── Internal helpers ──────────────────────────────────────────────────────────


def _ols_beta_and_p(
    X: np.ndarray,
    y: np.ndarray,
    coef_index: int = -1,
) -> tuple[float, float]:
    """Fit OLS and return (beta, p_value) for the coefficient at *coef_index*.

    Uses the closed-form OLS solution and t-distribution for p-values.

    Parameters
    ----------
    X:
        Design matrix (n_samples, n_features).  Should include an intercept column.
    y:
        Response vector (n_samples,).
    coef_index:
        Index of the coefficient to return.  -1 means the last column.

    Returns
    -------
    tuple[float, float]
        (coefficient, two-sided p-value).
    """
    n, k = X.shape
    if n <= k:
        logger.warning("Under-determined system (n=%d, k=%d); returning zeros.", n, k)
        return 0.0, 1.0

    try:
        # OLS: beta = (X'X)^{-1} X'y
        XtX = X.T @ X
        Xty = X.T @ y
        beta_vec = np.linalg.solve(XtX + 1e-12 * np.eye(k), Xty)
    except np.linalg.LinAlgError:
        logger.warning("Singular matrix encountered in OLS; returning zeros.")
        return 0.0, 1.0

    # Residual standard error
    y_hat = X @ beta_vec
    residuals = y - y_hat
    df_resid = n - k
    if df_resid <= 0:
        return float(beta_vec[coef_index]), 1.0

    rss = float(residuals @ residuals)
    s2 = rss / df_resid

    # Standard errors
    try:
        cov_beta = s2 * np.linalg.inv(XtX + 1e-12 * np.eye(k))
        se = np.sqrt(np.maximum(np.diag(cov_beta), 0.0))
    except np.linalg.LinAlgError:
        return float(beta_vec[coef_index]), 1.0

    beta_i = float(beta_vec[coef_index])
    se_i = float(se[coef_index])

    if se_i < _MIN_STD:
        return beta_i, 0.0 if abs(beta_i) > _MIN_STD else 1.0

    t_stat = beta_i / se_i
    p_val = float(2 * stats.t.sf(abs(t_stat), df=df_resid))
    return beta_i, p_val
