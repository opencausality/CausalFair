"""Example: Causal fairness audit of a hiring decision model.

Demonstrates CausalFair's full pipeline:
1. Load a hiring dataset (with gender, experience, education, hired)
2. Define the causal DAG
3. Configure protected attributes and legitimate mediators
4. Run the causal fairness audit
5. Interpret the results

Run:
    python examples/hiring_fairness_audit.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import networkx as nx
import pandas as pd

from causalfair.audit.engine import FairnessAuditEngine
from causalfair.config import Settings, configure_logging
from causalfair.data.schema import ProtectedAttribute

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(message)s")
configure_logging()

DATASET = Path(__file__).parent.parent / "tests" / "fixtures" / "hiring_dataset.csv"
DAG_JSON = Path(__file__).parent.parent / "tests" / "fixtures" / "hiring_dag.json"


def main() -> None:
    """Run causal fairness audit on hiring data."""
    settings = Settings()

    # ── Load data ──────────────────────────────────────────────────────────────
    df = pd.read_csv(DATASET)
    print(f"Dataset: {len(df)} rows, {list(df.columns)}")
    print(f"  Hire rate overall: {df['hired'].mean():.1%}")
    print(f"  Hire rate male (gender=0): {df[df['gender']==0]['hired'].mean():.1%}")
    print(f"  Hire rate female (gender=1): {df[df['gender']==1]['hired'].mean():.1%}")

    # ── Build causal DAG ───────────────────────────────────────────────────────
    # The causal structure we hypothesize:
    #
    #   gender ──────────────────────────► hired
    #     │                                  ▲
    #     └─── experience_years ────────────┘
    #
    #   education_level ────────────────► hired
    #
    # gender → experience_years: societal factors cause women to have fewer
    #   years of experience on average (structural inequality)
    # gender → hired: we want to test if there is a DIRECT discriminatory effect

    graph = nx.DiGraph()
    graph.add_edge("gender", "experience_years")
    graph.add_edge("gender", "hired")
    graph.add_edge("experience_years", "hired")
    graph.add_edge("education_level", "hired")

    print(f"\nCausal DAG: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")

    # ── Configure protected attributes ─────────────────────────────────────────
    # experience_years is a LEGITIMATE mediator: gender can influence experience
    # due to societal factors, but experience is a valid, job-relevant criterion.
    protected_attrs = [
        ProtectedAttribute(
            name="gender",
            legitimate_mediators=["experience_years"],
        )
    ]

    print(f"\nProtected attributes:")
    for pa in protected_attrs:
        print(f"  {pa.name} (legitimate mediators: {pa.legitimate_mediators})")

    # ── Run audit ──────────────────────────────────────────────────────────────
    engine = FairnessAuditEngine(settings=settings)
    report = engine.audit(df, protected_attrs, "hired", graph)

    # ── Print results ──────────────────────────────────────────────────────────
    print("\n" + "═" * 70)
    print("CAUSAL FAIRNESS AUDIT RESULTS")
    print("═" * 70)

    verdict_symbols = {"FAIR": "✅", "UNFAIR": "❌", "PARTIAL": "⚠️"}
    print(f"\nOverall Verdict: {verdict_symbols.get(report.overall_verdict, '')} {report.overall_verdict}")
    print(f"\n{report.causal_verdict_explanation}")

    print(f"\nCausal Paths Analyzed: {len(report.all_paths)}")
    for path in report.all_paths:
        path_str = " → ".join(path.nodes)
        legit = "✅ Legitimate" if path.is_legitimate else "❌ Illegitimate"
        sig = "significant" if path.is_significant else "not significant"
        print(f"  [{path.path_type}] {path_str}")
        print(f"    Effect: {path.causal_effect:+.4f}, p={path.p_value:.4f} ({sig})")
        print(f"    {legit}")

    if report.violations:
        print(f"\nFairness Violations ({len(report.violations)}):")
        for v in report.violations:
            print(f"  [{v.severity}] {' → '.join(v.path.nodes)}")
            print(f"    {v.explanation[:200]}")
    else:
        print("\nNo fairness violations detected.")

    print(f"\nStatistical Metrics:")
    m = report.statistical_metrics
    print(f"  Demographic Parity Difference: {m.demographic_parity_difference:+.4f}")
    print(f"  Disparate Impact Ratio: {m.disparate_impact_ratio:.4f}")
    if m.disparate_impact_ratio < 0.8:
        print("  ⚠️  Below 0.8 — fails the EEOC 80% rule")

    if report.recommendations:
        print("\nRecommendations:")
        for i, rec in enumerate(report.recommendations, 1):
            print(f"  {i}. {rec}")

    # ── Save report ────────────────────────────────────────────────────────────
    output = Path("hiring_audit_report.json")
    output.write_text(report.model_dump_json(indent=2))
    print(f"\nFull report saved → {output}")


if __name__ == "__main__":
    main()
