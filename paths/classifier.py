"""Path type classification.

Classifies each path from a protected attribute to a decision variable as:
- DIRECT: no intermediate nodes
- INDIRECT: one or more mediators between source and target
- SPURIOUS: the path passes through a common cause (node with multiple parents
  in the graph, i.e. a collider or confounder on the path)
"""

from __future__ import annotations

import logging
from typing import Literal

import networkx as nx

logger = logging.getLogger("causalfair.paths.classifier")


def classify_path(
    path: list[str],
    graph: nx.DiGraph,
    protected_attr: str,
    decision: str,
) -> Literal["DIRECT", "INDIRECT", "SPURIOUS"]:
    """Classify a directed path in a causal DAG.

    Rules
    -----
    DIRECT
        Path has exactly two nodes: [protected_attr, decision].
        The protected attribute directly influences the decision with no
        intermediate variables.

    INDIRECT
        Path has at least three nodes.  Each intermediate node (mediator) lies
        on the directed causal chain from protected_attr to decision.

    SPURIOUS
        Path has at least three nodes AND at least one intermediate node has
        more than one parent in the overall DAG (i.e. is influenced by an
        additional common cause), indicating the path partly reflects
        confounding rather than pure mediation.

    Parameters
    ----------
    path:
        Ordered list of node names from protected_attr to decision.
    graph:
        The full causal DAG (used to check node in-degrees).
    protected_attr:
        Source node.
    decision:
        Target node.

    Returns
    -------
    Literal["DIRECT", "INDIRECT", "SPURIOUS"]
    """
    if len(path) < 2:
        logger.debug("Path has fewer than 2 nodes; classifying as DIRECT by default.")
        return "DIRECT"

    if len(path) == 2:
        # Exactly [protected_attr, decision]
        logger.debug("Path %s classified as DIRECT (no mediators).", " → ".join(path))
        return "DIRECT"

    # Path has mediators
    intermediate_nodes = path[1:-1]

    # Check if any intermediate node has additional parents outside this path
    # (i.e. it is influenced by variables other than those on this path)
    for node in intermediate_nodes:
        parents = set(graph.predecessors(node))
        path_set = set(path)
        external_parents = parents - path_set
        if external_parents:
            logger.debug(
                "Path %s classified as SPURIOUS: node '%s' has external parents %s.",
                " → ".join(path),
                node,
                external_parents,
            )
            return "SPURIOUS"

    logger.debug("Path %s classified as INDIRECT.", " → ".join(path))
    return "INDIRECT"
