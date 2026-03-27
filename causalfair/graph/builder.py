"""DAG loading, saving, and validation utilities.

Provides helpers for working with NetworkX DiGraphs as causal DAGs,
including JSON serialization and structural validation.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import networkx as nx

from causalfair.exceptions import DataLoadError, GraphDiscoveryError

logger = logging.getLogger("causalfair.graph.builder")


def load_dag_from_json(path: Path) -> nx.DiGraph:
    """Load a causal DAG from a JSON file.

    Expected JSON format::

        {
            "nodes": ["gender", "experience_years", "hired"],
            "edges": [["gender", "experience_years"], ["experience_years", "hired"]]
        }

    The ``nodes`` key is optional.

    Parameters
    ----------
    path:
        Path to the JSON file.

    Returns
    -------
    nx.DiGraph
        The loaded DAG.

    Raises
    ------
    DataLoadError
        If the file is missing, malformed, or contains cycles.
    """
    from causalfair.data.loader import load_dag
    return load_dag(path)


def save_dag_to_json(graph: nx.DiGraph, path: Path) -> None:
    """Serialise a causal DAG to JSON.

    Parameters
    ----------
    graph:
        The DAG to serialise.
    path:
        Destination file path.
    """
    path = Path(path)
    spec = {
        "nodes": list(graph.nodes()),
        "edges": [[u, v] for u, v in graph.edges()],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2)
    logger.info("Saved DAG (%d nodes, %d edges) to %s", graph.number_of_nodes(), graph.number_of_edges(), path)


def validate_dag(
    graph: nx.DiGraph,
    protected_attrs: list[str],
    decision: str,
) -> None:
    """Validate a DAG for structural correctness and domain constraints.

    Checks:
    - The graph is acyclic.
    - All protected attributes are present as nodes.
    - The decision variable is present as a node.
    - There is at least one path from each protected attribute to the decision.

    Parameters
    ----------
    graph:
        The DAG to validate.
    protected_attrs:
        Column names of protected attributes.
    decision:
        Column name of the decision variable.

    Raises
    ------
    GraphDiscoveryError
        If any structural constraint is violated.
    """
    if not nx.is_directed_acyclic_graph(graph):
        cycles = list(nx.simple_cycles(graph))
        raise GraphDiscoveryError(
            f"Graph contains cycles: {cycles}. A causal DAG must be acyclic."
        )

    for attr in protected_attrs:
        if attr not in graph.nodes:
            raise GraphDiscoveryError(
                f"Protected attribute '{attr}' not found as a node in the DAG. "
                f"Available nodes: {list(graph.nodes())}"
            )

    if decision not in graph.nodes:
        raise GraphDiscoveryError(
            f"Decision variable '{decision}' not found as a node in the DAG. "
            f"Available nodes: {list(graph.nodes())}"
        )

    for attr in protected_attrs:
        paths = list(nx.all_simple_paths(graph, attr, decision))
        if not paths:
            logger.warning(
                "No path from protected attribute '%s' to decision '%s' in the DAG. "
                "This attribute will contribute no paths to the audit.",
                attr,
                decision,
            )

    logger.info(
        "DAG validation passed: %d nodes, %d edges",
        graph.number_of_nodes(),
        graph.number_of_edges(),
    )
