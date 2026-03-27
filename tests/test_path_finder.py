"""Tests for the causal path finder."""

from __future__ import annotations

import networkx as nx
import pytest

from causalfair.paths.finder import find_all_paths, paths_to_edges


class TestFindAllPaths:
    def test_finds_direct_path(self, hiring_graph: nx.DiGraph) -> None:
        """Direct path from gender to hired is found."""
        paths = find_all_paths(hiring_graph, "gender", "hired")
        assert any(p == ["gender", "hired"] for p in paths)

    def test_finds_indirect_path(self, hiring_graph: nx.DiGraph) -> None:
        """Indirect path through experience_years is found."""
        paths = find_all_paths(hiring_graph, "gender", "hired")
        assert any(p == ["gender", "experience_years", "hired"] for p in paths)

    def test_no_path_returns_empty_list(self, hiring_graph: nx.DiGraph) -> None:
        """No path from hired back to gender (DAG is acyclic)."""
        paths = find_all_paths(hiring_graph, "hired", "gender")
        assert paths == []

    def test_missing_source_returns_empty_list(self) -> None:
        """Missing source node returns empty list (no exception)."""
        g = nx.DiGraph()
        g.add_edge("a", "b")
        paths = find_all_paths(g, "NONEXISTENT", "b")
        assert paths == []

    def test_missing_target_returns_empty_list(self) -> None:
        """Missing target node returns empty list (no exception)."""
        g = nx.DiGraph()
        g.add_edge("a", "b")
        paths = find_all_paths(g, "a", "NONEXISTENT")
        assert paths == []

    def test_single_edge_graph(self) -> None:
        """Graph with single edge returns that path."""
        g = nx.DiGraph()
        g.add_edge("x", "y")
        paths = find_all_paths(g, "x", "y")
        assert paths == [["x", "y"]]


class TestPathsToEdges:
    def test_two_node_path(self) -> None:
        edges = paths_to_edges(["A", "B"])
        assert edges == [("A", "B")]

    def test_three_node_path(self) -> None:
        edges = paths_to_edges(["A", "B", "C"])
        assert edges == [("A", "B"), ("B", "C")]

    def test_single_node_returns_empty(self) -> None:
        assert paths_to_edges(["A"]) == []

    def test_empty_returns_empty(self) -> None:
        assert paths_to_edges([]) == []
