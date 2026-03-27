"""Path discovery in a causal DAG.

Finds all directed simple paths from a protected attribute to the decision
variable using NetworkX.
"""

from __future__ import annotations

import logging

import networkx as nx

logger = logging.getLogger("causalfair.paths.finder")


def find_all_paths(
    graph: nx.DiGraph,
    protected_attr: str,
    decision: str,
) -> list[list[str]]:
    """Find all directed simple paths from *protected_attr* to *decision*.

    Parameters
    ----------
    graph:
        The causal DAG.
    protected_attr:
        Source node (protected attribute).
    decision:
        Target node (decision variable).

    Returns
    -------
    list[list[str]]
        Each inner list is an ordered sequence of node names representing one path.
        Returns an empty list if no paths exist.

    Raises
    ------
    nx.NodeNotFound
        If either node is not in the graph.
    """
    if protected_attr not in graph.nodes:
        logger.warning(
            "Protected attribute '%s' not found in graph nodes: %s",
            protected_attr,
            list(graph.nodes()),
        )
        return []

    if decision not in graph.nodes:
        logger.warning(
            "Decision variable '%s' not found in graph nodes: %s",
            decision,
            list(graph.nodes()),
        )
        return []

    paths = list(nx.all_simple_paths(graph, source=protected_attr, target=decision))
    logger.debug(
        "Found %d path(s) from '%s' to '%s'",
        len(paths),
        protected_attr,
        decision,
    )
    for i, path in enumerate(paths):
        logger.debug("  Path %d: %s", i + 1, " → ".join(path))
    return paths


def paths_to_edges(path: list[str]) -> list[tuple[str, str]]:
    """Convert an ordered list of node names to a list of directed edges.

    Parameters
    ----------
    path:
        Ordered list of node names, e.g. ``["gender", "experience_years", "hired"]``.

    Returns
    -------
    list[tuple[str, str]]
        Directed edges, e.g. ``[("gender", "experience_years"), ("experience_years", "hired")]``.

    Examples
    --------
    >>> paths_to_edges(["A", "B", "C"])
    [("A", "B"), ("B", "C")]
    """
    if len(path) < 2:
        return []
    return [(path[i], path[i + 1]) for i in range(len(path) - 1)]
