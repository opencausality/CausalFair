"""Command-line interface for CausalFair."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from causalfair.config import configure_logging, get_settings

app = typer.Typer(
    name="causalfair",
    help="Causal fairness auditing — detect and explain discriminatory causal pathways in ML models.",
    no_args_is_help=True,
)
console = Console()
logger = logging.getLogger("causalfair.cli")


# ── audit ─────────────────────────────────────────────────────────────────────


@app.command()
def audit(
    dataset: Path = typer.Argument(..., help="CSV dataset file."),
    dag: Path = typer.Argument(..., help="Causal DAG JSON file (list of [source, target] edges)."),
    protected: list[str] = typer.Option(..., "--protected", "-p", help="Protected attribute column name(s)."),
    decision: str = typer.Option(..., "--decision", "-d", help="Decision/outcome column name."),
    mediators: Optional[str] = typer.Option(
        None, "--mediators", help="Comma-separated legitimate mediators (applied to all protected attrs)."
    ),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Save audit report to JSON."),
) -> None:
    """Run a causal fairness audit on a dataset."""
    configure_logging()
    settings = get_settings()

    for p in [dataset, dag]:
        if not p.exists():
            console.print(f"[red]File not found: {p}[/red]")
            raise typer.Exit(1)

    import networkx as nx
    import pandas as pd

    from causalfair.audit.engine import FairnessAuditEngine
    from causalfair.data.schema import ProtectedAttribute
    from causalfair.exceptions import AuditError

    df = pd.read_csv(dataset)
    console.print(f"  Dataset: {len(df)} rows, {len(df.columns)} columns")

    dag_edges = json.loads(dag.read_text())
    graph = nx.DiGraph()
    for edge in dag_edges:
        graph.add_edge(edge[0], edge[1])
    console.print(f"  DAG: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")

    legit_mediators = [m.strip() for m in mediators.split(",")] if mediators else []
    protected_attrs = [
        ProtectedAttribute(name=attr, legitimate_mediators=legit_mediators)
        for attr in protected
    ]

    engine = FairnessAuditEngine(settings=settings)

    try:
        with console.status("[bold green]Running causal fairness audit..."):
            report = engine.audit(df, protected_attrs, decision, graph)
    except AuditError as exc:
        console.print(f"[red]Audit error: {exc}[/red]")
        raise typer.Exit(1)

    # ── Print summary ──────────────────────────────────────────────────────────
    verdict_color = {"FAIR": "green", "UNFAIR": "red", "PARTIAL": "yellow"}[report.overall_verdict]

    console.print(
        Panel(
            f"[bold]Verdict:[/bold] [{verdict_color}]{report.overall_verdict}[/{verdict_color}]\n"
            f"[bold]Paths analyzed:[/bold] {len(report.all_paths)}\n"
            f"[bold]Violations:[/bold] {len(report.violations)}\n"
            f"[bold]Protected attributes:[/bold] {', '.join(report.protected_attributes)}\n"
            f"[bold]Decision variable:[/bold] {report.decision_variable}\n\n"
            f"{report.causal_verdict_explanation}",
            title="[bold cyan]Causal Fairness Audit Report[/bold cyan]",
        )
    )

    if report.violations:
        table = Table(title="Fairness Violations", show_lines=True)
        table.add_column("Path", style="cyan")
        table.add_column("Type", style="yellow")
        table.add_column("Severity", style="red")
        table.add_column("Effect", justify="right")
        table.add_column("p-value", justify="right")

        for v in report.violations:
            path_str = " → ".join(v.path.nodes)
            sev_color = {"CRITICAL": "red", "HIGH": "orange3", "MEDIUM": "yellow", "LOW": "blue"}[v.severity]
            table.add_row(
                path_str,
                v.path.path_type,
                f"[{sev_color}]{v.severity}[/{sev_color}]",
                f"{v.path.causal_effect:+.4f}",
                f"{v.path.p_value:.4f}",
            )
        console.print(table)

    if report.recommendations:
        console.print("\n[bold]Recommendations:[/bold]")
        for i, rec in enumerate(report.recommendations, 1):
            console.print(f"  {i}. {rec}")

    if output:
        output.write_text(report.model_dump_json(indent=2))
        console.print(f"\n[green]Report saved → {output}[/green]")


# ── paths ──────────────────────────────────────────────────────────────────────


@app.command()
def paths(
    report_file: Path = typer.Argument(..., help="Audit report JSON file."),
    show_legitimate: bool = typer.Option(False, "--all", "-a", help="Show legitimate paths too."),
) -> None:
    """List causal paths from a saved audit report."""
    configure_logging()

    if not report_file.exists():
        console.print(f"[red]File not found: {report_file}[/red]")
        raise typer.Exit(1)

    from causalfair.data.schema import AuditReport

    report = AuditReport.model_validate_json(report_file.read_text())

    display_paths = report.all_paths if show_legitimate else [p for p in report.all_paths if not p.is_legitimate]

    if not display_paths:
        console.print("[green]No illegitimate paths found.[/green]")
        return

    table = Table(
        title=f"{'All' if show_legitimate else 'Illegitimate'} Causal Paths",
        show_lines=True,
    )
    table.add_column("Path", style="cyan")
    table.add_column("Type")
    table.add_column("Legitimate")
    table.add_column("Effect", justify="right")
    table.add_column("p-value", justify="right")

    for p in display_paths:
        path_str = " → ".join(p.nodes)
        legit_str = "[green]Yes[/green]" if p.is_legitimate else "[red]No[/red]"
        table.add_row(
            path_str,
            p.path_type,
            legit_str,
            f"{p.causal_effect:+.4f}",
            f"{p.p_value:.4f}",
        )
    console.print(table)


# ── serve ─────────────────────────────────────────────────────────────────────


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port", "-p"),
) -> None:
    """Start the CausalFair REST API server."""
    configure_logging()

    try:
        import uvicorn
    except ImportError:
        console.print("[red]uvicorn required: pip install uvicorn[/red]")
        raise typer.Exit(1)

    from causalfair.api.server import create_app

    console.print(f"[bold cyan]CausalFair API[/bold cyan] → http://{host}:{port}/docs")
    uvicorn.run(create_app(), host=host, port=port)
