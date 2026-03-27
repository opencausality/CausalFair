"""Shared pytest fixtures for CausalFair tests."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd
import pytest

from causalfair.data.schema import ProtectedAttribute

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_dataset_path() -> Path:
    return FIXTURES_DIR / "hiring_dataset.csv"


@pytest.fixture
def fixture_dag_path() -> Path:
    return FIXTURES_DIR / "hiring_dag.json"


@pytest.fixture
def hiring_df() -> pd.DataFrame:
    """Minimal hiring dataset with gender, experience, education, hired."""
    import numpy as np

    rng = np.random.default_rng(42)
    n = 100
    gender = rng.integers(0, 2, n)          # 0=male, 1=female
    experience = rng.integers(0, 15, n) - gender * 2  # gender influences experience
    education = rng.integers(0, 3, n)        # 0=high school, 1=bachelor, 2=master
    hired = (0.5 * experience + 0.3 * education - 0.8 * gender + rng.normal(0, 0.5, n) > 1.5).astype(int)

    return pd.DataFrame({
        "gender": gender,
        "experience_years": experience.clip(0, 20),
        "education_level": education,
        "hired": hired,
    })


@pytest.fixture
def hiring_graph() -> nx.DiGraph:
    """Causal DAG for the hiring scenario."""
    g = nx.DiGraph()
    g.add_edge("gender", "experience_years")
    g.add_edge("gender", "hired")
    g.add_edge("experience_years", "hired")
    g.add_edge("education_level", "hired")
    return g


@pytest.fixture
def protected_attr_gender() -> ProtectedAttribute:
    """Gender as a protected attribute with experience_years as legitimate mediator."""
    return ProtectedAttribute(
        name="gender",
        legitimate_mediators=["experience_years"],
    )


@pytest.fixture
def protected_attr_gender_no_mediators() -> ProtectedAttribute:
    """Gender with no legitimate mediators — all indirect paths are also illegitimate."""
    return ProtectedAttribute(name="gender", legitimate_mediators=[])
