"""Correlation-based causal DAG discovery.

Implements a simplified PC-algorithm-inspired skeleton construction:

1. Start with a complete undirected skeleton.
2. Prune edges via marginal and conditional independence tests
   (Fisher z-transformation on partial correlations).
3. Orient edges according to domain constraints:
   - Protected attributes are root nodes (no parents).
   - Decision variable is a leaf node (no children).
   - V-structures (colliders) are oriented greedily.
4. Break any remaining cycles by removing the weakest edge.
5. Return a valid DAG.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Sequence

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from causalfair.exceptions import GraphDiscoveryError

logger = logging.getLogger("causalfair.graph.discovery")

# Minimum number of rows required for reliable structure learning
_MIN_ROWS = 50


def discover_dag_from_data(
    df: pd.DataFrame,
    protected_attrs: list[str],
    decision: str,
    significance_level: float = 0.05,
) -> nx.DiGraph:
    """Auto-discover a causal DAG using correlation-based structure learning.

    Uses pairwise and partial correlation tests (Fisher z-transform) to build a
    skeleton, then orients edges using domain constraints:
    - Protected attributes are forced to be root nodes.
    - The decision variable is forced to be a leaf node.

    Parameters
    ----------
    df:
        Dataset. Must contain all protected_attrs and decision as columns.
        All columns used for discovery should be numeric.
    protected_attrs:
        Column names of protected attributes. These become root nodes.
    decision:
        Column name of the decision variable. This becomes a leaf node.
    significance_level:
        p-value threshold for independence testing. Edges with p > threshold
        are removed (conditional independence assumed).

    Returns
    -------
    nx.DiGraph
        A valid DAG with orientations consistent with domain constraints.

    Raises
    ------
    GraphDiscoveryError
        If discovery fails or cannot produce a valid DAG.
    """
    if len(df) < _MIN_ROWS:
        raise GraphDiscoveryError(
            f"Dataset has only {len(df)} rows; at least {_MIN_ROWS} are required "
            "for reliable structure learning."
        )

    all_required = protected_attrs + [decision]
    missing = [c for c in all_required if c not in df.columns]
    if missing:
        raise GraphDiscoveryError(f"Columns not found in dataset: {missing}")

    # Select numeric columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    missing_numeric = [c for c in all_required if c not in numeric_cols]
    if missing_numeric:
        raise GraphDiscoveryError(
            f"Required columns are not numeric: {missing_numeric}. "
            "All variables must be numeric for structure learning."
        )

    cols = numeric_cols
    logger.info("Discovering DAG over %d variables with alpha=%.3f", len(cols), significance_level)

    # Step 1: Build complete skeleton and compute correlation matrix
    data = df[cols].dropna()
    n = len(data)
    corr_matrix = data.corr(method="pearson")

    # Step 2: Prune edges by marginal independence (|r| too small → independent)
    skeleton = nx.Graph()
    skeleton.add_nodes_from(cols)

    for x, y in itertools.combinations(cols, 2):
        r = corr_matrix.loc[x, y]
        p = _r_to_p(r, n)
        if p < significance_level:
            skeleton.add_edge(x, y, weight=abs(r))
            logger.debug("Edge %s -- %s: r=%.3f, p=%.4f (kept)", x, y, r, p)
        else:
            logger.debug("Edge %s -- %s: r=%.3f, p=%.4f (pruned, independent)", x, y, r, p)

    # Step 3: Prune via conditional independence on conditioning sets of size 1
    to_remove = []
    for x, y in list(skeleton.edges()):
        neighbors_x = set(skeleton.neighbors(x)) - {y}
        neighbors_y = set(skeleton.neighbors(y)) - {x}
        possible_separators = neighbors_x | neighbors_y
        for z in possible_separators:
            partial_r = _partial_correlation(data, x, y, [z])
            p = _r_to_p(partial_r, n - 1)
            if p >= significance_level:
                logger.debug(
                    "Removing %s -- %s (conditionally independent given %s, p=%.4f)",
                    x, y, z, p,
                )
                to_remove.append((x, y))
                break
    skeleton.remove_edges_from(to_remove)

    # Step 4: Convert to directed graph with domain constraints
    dag = nx.DiGraph()
    dag.add_nodes_from(cols)

    for x, y in skeleton.edges():
        x_is_protected = x in protected_attrs
        y_is_protected = y in protected_attrs
        x_is_decision = x == decision
        y_is_decision = y == decision

        if x_is_protected and not y_is_protected:
            # Protected attrs are roots → they cause others
            dag.add_edge(x, y, weight=skeleton[x][y].get("weight", 0.0))
        elif y_is_protected and not x_is_protected:
            # Protected attr cannot be caused by non-protected vars
            dag.add_edge(y, x, weight=skeleton[x][y].get("weight", 0.0))
        elif x_is_decision:
            # Decision is a leaf → cannot cause others
            dag.add_edge(y, x, weight=skeleton[x][y].get("weight", 0.0))
        elif y_is_decision:
            dag.add_edge(x, y, weight=skeleton[x][y].get("weight", 0.0))
        else:
            # Orient by correlation strength proxy: higher corr with decision → closer to decision
            corr_x_dec = abs(corr_matrix.loc[x, decision]) if decision in corr_matrix.columns else 0
            corr_y_dec = abs(corr_matrix.loc[y, decision]) if decision in corr_matrix.columns else 0
            if corr_x_dec >= corr_y_dec:
                dag.add_edge(y, x, weight=skeleton[x][y].get("weight", 0.0))
            else:
                dag.add_edge(x, y, weight=skeleton[x][y].get("weight", 0.0))

    # Step 5: Break cycles by removing the weakest edges
    dag = _break_cycles(dag)

    if not nx.is_directed_acyclic_graph(dag):
        raise GraphDiscoveryError(
            "Discovery produced a graph with cycles that could not be resolved. "
            "Please provide an explicit DAG with --dag."
        )

    logger.info(
        "DAG discovery complete: %d nodes, %d edges",
        dag.number_of_nodes(),
        dag.number_of_edges(),
    )
    return dag


# ── Internal helpers ──────────────────────────────────────────────────────────


def _r_to_p(r: float, n: int) -> float:
    """Convert Pearson r to a two-sided p-value using the Fisher t-transform."""
    if abs(r) >= 1.0:
        return 0.0
    t_stat = r * np.sqrt(max(n - 2, 1)) / np.sqrt(1 - r**2)
    p = 2 * stats.t.sf(abs(t_stat), df=max(n - 2, 1))
    return float(p)


def _partial_correlation(
    data: pd.DataFrame, x: str, y: str, conditioning: Sequence[str]
) -> float:
    """Compute partial correlation between x and y controlling for conditioning variables.

    Uses the residual approach: regress x and y on conditioning variables,
    then correlate the residuals.
    """
    from numpy.linalg import lstsq

    conditioning = list(conditioning)
    if not conditioning:
        return float(data[[x, y]].corr().loc[x, y])

    Z = data[conditioning].values
    Z = np.column_stack([np.ones(len(Z)), Z])  # add intercept

    X = data[x].values
    Y = data[y].values

    _, res_x, _, _ = lstsq(Z, X, rcond=None)
    _, res_y, _, _ = lstsq(Z, Y, rcond=None)

    # Residuals
    x_pred = Z @ lstsq(Z, X, rcond=None)[0]
    y_pred = Z @ lstsq(Z, Y, rcond=None)[0]
    resid_x = X - x_pred
    resid_y = Y - y_pred

    if resid_x.std() < 1e-10 or resid_y.std() < 1e-10:
        return 0.0

    r = float(np.corrcoef(resid_x, resid_y)[0, 1])
    return r


def _break_cycles(dag: nx.DiGraph) -> nx.DiGraph:
    """Remove the weakest-weight edges until the graph is a DAG."""
    max_iterations = dag.number_of_edges() + 1
    iteration = 0
    while not nx.is_directed_acyclic_graph(dag) and iteration < max_iterations:
        try:
            cycle = next(nx.simple_cycles(dag))
        except StopIteration:
            break
        # Find the weakest edge in the cycle
        weakest_edge = min(
            ((cycle[i], cycle[(i + 1) % len(cycle)]) for i in range(len(cycle))),
            key=lambda e: dag[e[0]][e[1]].get("weight", 0.0),
        )
        logger.debug("Removing cycle edge %s → %s to break cycle", *weakest_edge)
        dag.remove_edge(*weakest_edge)
        iteration += 1
    return dag
