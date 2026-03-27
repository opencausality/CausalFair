"""Dataset and DAG loading utilities.

Provides consistent error handling and validation so that downstream code
can assume clean, typed inputs.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import networkx as nx
import pandas as pd

from causalfair.exceptions import DataLoadError

logger = logging.getLogger("causalfair.data.loader")


def load_dataset(path: Path) -> pd.DataFrame:
    """Load a CSV dataset and perform basic sanity checks.

    Parameters
    ----------
    path:
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded dataframe with whitespace stripped from column names.

    Raises
    ------
    DataLoadError
        If the file does not exist, is not readable, or cannot be parsed as CSV.
    """
    path = Path(path)
    if not path.exists():
        raise DataLoadError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise DataLoadError(f"Path is not a file: {path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise DataLoadError(f"Failed to parse CSV at {path}: {exc}") from exc

    if df.empty:
        raise DataLoadError(f"Dataset at {path} is empty.")

    # Normalise column names
    df.columns = [c.strip() for c in df.columns]

    logger.info("Loaded dataset: %d rows x %d columns from %s", len(df), len(df.columns), path)
    logger.debug("Columns: %s", list(df.columns))
    return df


def load_dag(path: Path) -> nx.DiGraph:
    """Load a causal DAG from a JSON specification file.

    Expected JSON format::

        {
            "nodes": ["gender", "experience_years", "hired"],
            "edges": [["gender", "experience_years"], ["experience_years", "hired"]]
        }

    The ``nodes`` key is optional — nodes are inferred from the edges if absent.

    Parameters
    ----------
    path:
        Path to the JSON file.

    Returns
    -------
    nx.DiGraph
        Directed graph representing the causal DAG.

    Raises
    ------
    DataLoadError
        If the file is missing, malformed, or contains cycles.
    """
    path = Path(path)
    if not path.exists():
        raise DataLoadError(f"DAG file not found: {path}")

    try:
        with path.open(encoding="utf-8") as fh:
            spec = json.load(fh)
    except json.JSONDecodeError as exc:
        raise DataLoadError(f"Failed to parse DAG JSON at {path}: {exc}") from exc

    if not isinstance(spec, dict):
        raise DataLoadError(f"DAG JSON must be a dict, got {type(spec).__name__}.")

    if "edges" not in spec:
        raise DataLoadError("DAG JSON must contain an 'edges' key.")

    graph = nx.DiGraph()

    nodes = spec.get("nodes", [])
    if not isinstance(nodes, list):
        raise DataLoadError("'nodes' in DAG JSON must be a list.")
    graph.add_nodes_from(nodes)

    edges = spec["edges"]
    if not isinstance(edges, list):
        raise DataLoadError("'edges' in DAG JSON must be a list of [source, target] pairs.")

    for i, edge in enumerate(edges):
        if not (isinstance(edge, (list, tuple)) and len(edge) == 2):
            raise DataLoadError(
                f"Edge at index {i} must be a [source, target] pair, got: {edge!r}"
            )
        src, tgt = str(edge[0]), str(edge[1])
        graph.add_edge(src, tgt)

    if not nx.is_directed_acyclic_graph(graph):
        cycles = list(nx.simple_cycles(graph))
        raise DataLoadError(
            f"Loaded DAG contains cycles: {cycles}. "
            "A causal DAG must be acyclic."
        )

    logger.info(
        "Loaded DAG: %d nodes, %d edges from %s",
        graph.number_of_nodes(),
        graph.number_of_edges(),
        path,
    )
    return graph


def validate_columns(df: pd.DataFrame, required: list[str]) -> None:
    """Assert that all required columns are present in the dataframe.

    Parameters
    ----------
    df:
        The dataframe to check.
    required:
        List of column names that must be present.

    Raises
    ------
    DataLoadError
        If any required column is missing.
    """
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise DataLoadError(
            f"Required column(s) not found in dataset: {missing}. "
            f"Available columns: {list(df.columns)}"
        )
    logger.debug("Column validation passed for: %s", required)
