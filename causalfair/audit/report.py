"""Audit report rendering and persistence.

Provides:
- print_audit_report: rich-formatted console output
- save_audit_report: JSON persistence
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from causalfair.data.schema import AuditReport, FairnessViolation

logger = logging.getLogger("causalfair.audit.report")

console = Console()

# Severity → colour mapping
_SEVERITY_STYLE: dict[str, str] = {
    "CRITICAL": "bold red",
    "HIGH": "bold yellow",
    "MEDIUM": "yellow",
    "LOW": "dim yellow",
}

_VERDICT_STYLE: dict[str, str] = {
    "FAIR": "bold green",
    "UNFAIR": "bold red",
    "PARTIAL": "bold yellow",
}

_VERDICT_ICON: dict[str, str] = {
    "FAIR": "PASS",
    "UNFAIR": "FAIL",
    "PARTIAL": "WARN",
}


def print_audit_report(report: AuditReport) -> None:
    """Print a rich-formatted fairness audit report to stdout.

    Parameters
    ----------
    report:
        The completed AuditReport to display.
    """
    _print_header(report)
    _print_overall_verdict(report)
    _print_paths_table(report)
    _print_violations(report)
    _print_decompositions(report)
    _print_statistical_metrics(report)
    _print_recommendations(report)


def save_audit_report(report: AuditReport, path: Path) -> None:
    """Save an audit report to a JSON file.

    Parameters
    ----------
    report:
        The AuditReport to save.
    path:
        Destination file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(report.model_dump(), fh, indent=2, default=str)
    logger.info("Audit report saved to %s", path.resolve())
    console.print(f"\n[green]Report saved to[/] [bold]{path}[/]")


# ── Section printers ──────────────────────────────────────────────────────────


def _print_header(report: AuditReport) -> None:
    attrs_str = ", ".join(f"[bold]{a}[/]" for a in report.protected_attributes)
    console.print(
        Panel(
            f"[bold cyan]CausalFair Audit Report[/]\n\n"
            f"Protected attributes: {attrs_str}\n"
            f"Decision variable:    [bold]{report.decision_variable}[/]\n"
            f"Paths analysed:       [bold]{len(report.all_paths)}[/]\n"
            f"Violations found:     [bold]{len(report.violations)}[/]\n"
            f"Audit timestamp:      [dim]{report.created_at}[/]",
            title="CausalFair",
            border_style="cyan",
        )
    )


def _print_overall_verdict(report: AuditReport) -> None:
    style = _VERDICT_STYLE.get(report.overall_verdict, "white")
    icon = _VERDICT_ICON.get(report.overall_verdict, "?")
    console.print(
        Panel(
            f"[{style}]{icon}: {report.overall_verdict}[/]\n\n"
            f"{report.causal_verdict_explanation}",
            title="Overall Verdict",
            border_style=style.split()[-1],  # extract colour from style
        )
    )


def _print_paths_table(report: AuditReport) -> None:
    if not report.all_paths:
        console.print("[dim]No causal paths found.[/]")
        return

    table = Table(title="Causal Paths", border_style="blue", show_lines=True)
    table.add_column("Path", style="dim", no_wrap=False, min_width=25)
    table.add_column("Type", justify="center")
    table.add_column("Legitimate", justify="center")
    table.add_column("Effect", justify="right")
    table.add_column("p-value", justify="right")
    table.add_column("Significant", justify="center")

    for path in report.all_paths:
        path_str = " → ".join(path.nodes)
        type_style = {
            "DIRECT": "bold red",
            "INDIRECT": "blue",
            "SPURIOUS": "yellow",
        }.get(path.path_type, "white")
        legit_str = "[green]YES[/]" if path.is_legitimate else "[red]NO[/]"
        sig_str = "[bold red]YES[/]" if path.is_significant else "[dim]no[/]"
        effect_style = "red" if abs(path.causal_effect) > 0.1 else "yellow" if abs(path.causal_effect) > 0.05 else "dim"

        table.add_row(
            path_str,
            f"[{type_style}]{path.path_type}[/]",
            legit_str,
            f"[{effect_style}]{path.causal_effect:+.4f}[/]",
            f"{path.p_value:.4f}",
            sig_str,
        )

    console.print(table)


def _print_violations(report: AuditReport) -> None:
    if not report.violations:
        console.print("\n[bold green]No fairness violations detected.[/]\n")
        return

    console.print(f"\n[bold red]Fairness Violations ({len(report.violations)} found):[/]\n")

    for i, v in enumerate(report.violations, 1):
        style = _SEVERITY_STYLE.get(v.severity, "white")
        path_str = " → ".join(v.path.nodes)

        suggestions_text = "\n".join(f"  {j+1}. {s}" for j, s in enumerate(v.remediation_suggestions))

        console.print(
            Panel(
                f"[{style}]Severity: {v.severity}[/]\n"
                f"Path: [bold]{path_str}[/]\n"
                f"Type: {v.path.path_type}\n"
                f"Effect: {v.path.causal_effect:+.4f} (p={v.path.p_value:.4f})\n\n"
                f"[bold]Explanation:[/]\n{v.explanation}\n\n"
                f"[bold]Remediation Suggestions:[/]\n{suggestions_text}",
                title=f"Violation {i}: {v.severity}",
                border_style=style.split()[-1],
            )
        )


def _print_decompositions(report: AuditReport) -> None:
    if not report.decompositions:
        return

    console.print("\n[bold]Effect Decompositions:[/]\n")

    for decomp in report.decompositions:
        table = Table(
            title=f"Effect Decomposition: {decomp.protected_attribute} → {decomp.decision_variable}",
            border_style="cyan",
        )
        table.add_column("Component", style="bold")
        table.add_column("Effect Size", justify="right")
        table.add_column("Share of Total", justify="right")

        total = abs(decomp.total_effect) or 1e-10

        table.add_row(
            "Total effect",
            f"{decomp.total_effect:+.4f}",
            "100.0%",
        )
        table.add_row(
            "Direct effect",
            f"{decomp.direct_effect:+.4f}",
            f"{abs(decomp.direct_effect)/total*100:.1f}%",
        )
        for mediator, indirect_eff in decomp.indirect_effects.items():
            table.add_row(
                f"  Indirect via {mediator}",
                f"{indirect_eff:+.4f}",
                f"{abs(indirect_eff)/total*100:.1f}%",
            )
        console.print(table)


def _print_statistical_metrics(report: AuditReport) -> None:
    sm = report.statistical_metrics
    table = Table(title="Statistical Fairness Metrics (for reference)", border_style="dim")
    table.add_column("Metric", style="dim")
    table.add_column("Value", justify="right")
    table.add_column("Interpretation", style="dim")

    dpd = sm.demographic_parity_difference
    dpd_interp = "Near parity" if abs(dpd) < 0.05 else ("Moderate disparity" if abs(dpd) < 0.1 else "High disparity")
    table.add_row("Demographic parity diff.", f"{dpd:+.4f}", dpd_interp)

    dir_val = sm.disparate_impact_ratio
    dir_interp = "Passes 80% rule" if dir_val >= 0.8 else "Fails 80% rule (EEOC)"
    table.add_row("Disparate impact ratio", f"{dir_val:.4f}", dir_interp)

    if sm.equalized_odds_difference is not None:
        eod = sm.equalized_odds_difference
        eod_interp = "Near equal odds" if eod < 0.05 else "Unequal odds"
        table.add_row("Equalized odds diff.", f"{eod:.4f}", eod_interp)

    console.print(table)


def _print_recommendations(report: AuditReport) -> None:
    if not report.recommendations:
        return

    console.print("\n[bold]Recommendations:[/]\n")
    for i, rec in enumerate(report.recommendations, 1):
        style = "bold red" if rec.startswith("IMMEDIATE") else ("bold yellow" if rec.startswith("HIGH") else "")
        prefix = f"[{style}]{i}.[/]" if style else f"{i}."
        console.print(f"  {prefix} {rec}")
    console.print()
