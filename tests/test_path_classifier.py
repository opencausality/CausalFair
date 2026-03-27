"""Tests for the path classifier."""

from __future__ import annotations

import networkx as nx
import pytest

from causalfair.paths.classifier import classify_path
from causalfair.paths.legitimacy import is_path_legitimate
from causalfair.data.schema import ProtectedAttribute


def _simple_graph() -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_edge("gender", "experience_years")
    g.add_edge("gender", "hired")
    g.add_edge("experience_years", "hired")
    return g


class TestClassifyPath:
    def test_direct_path_classified_as_direct(self) -> None:
        g = _simple_graph()
        path_type = classify_path(["gender", "hired"], g, "gender", "hired")
        assert path_type == "DIRECT"

    def test_indirect_path_classified_as_indirect(self) -> None:
        g = _simple_graph()
        path_type = classify_path(["gender", "experience_years", "hired"], g, "gender", "hired")
        assert path_type == "INDIRECT"

    def test_two_node_path_is_always_direct(self) -> None:
        g = nx.DiGraph()
        g.add_edge("a", "b")
        path_type = classify_path(["a", "b"], g, "a", "b")
        assert path_type == "DIRECT"


class TestIsPathLegitimate:
    def test_direct_path_is_never_legitimate(self) -> None:
        pa = ProtectedAttribute(name="gender", legitimate_mediators=["experience_years"])
        assert not is_path_legitimate(["gender", "hired"], "DIRECT", pa)

    def test_indirect_path_with_legitimate_mediator_is_legitimate(self) -> None:
        pa = ProtectedAttribute(name="gender", legitimate_mediators=["experience_years"])
        assert is_path_legitimate(["gender", "experience_years", "hired"], "INDIRECT", pa)

    def test_indirect_path_with_illegitimate_mediator_is_not_legitimate(self) -> None:
        pa = ProtectedAttribute(name="gender", legitimate_mediators=[])
        assert not is_path_legitimate(["gender", "experience_years", "hired"], "INDIRECT", pa)

    def test_spurious_path_is_legitimate(self) -> None:
        pa = ProtectedAttribute(name="gender", legitimate_mediators=[])
        # SPURIOUS paths reflect confounding, not causal discrimination
        assert is_path_legitimate(["gender", "background", "hired"], "SPURIOUS", pa)
