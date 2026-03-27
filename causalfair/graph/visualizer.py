"""Interactive and static causal DAG visualisation.

Uses pyvis for interactive HTML graphs and matplotlib for static images.

Color scheme:
- Protected attributes: red (#e74c3c)
- Decision node: green (#27ae60)
- Mediator nodes: blue (#2980b9)
- Legitimate path edges: blue dashed
- Illegitimate path edges: red solid
- Spurious path edges: orange
- Neutral edges: grey
"""

from __future__ import annotations

import logging
from pathlib import Path

import networkx as nx

logger = logging.getLogger("causalfair.graph.visualizer")

# ── Color constants ────────────────────────────────────────────────────────────

COLOR_PROTECTED = "#e74c3c"    # red
COLOR_DECISION = "#27ae60"     # green
COLOR_MEDIATOR = "#2980b9"     # blue
COLOR_NEUTRAL = "#95a5a6"      # grey

EDGE_COLOR_LEGITIMATE = "#2980b9"    # blue
EDGE_COLOR_ILLEGITIMATE = "#e74c3c"  # red
EDGE_COLOR_SPURIOUS = "#e67e22"      # orange
EDGE_COLOR_NEUTRAL = "#7f8c8d"       # grey


def render_graph(
    graph: nx.DiGraph,
    output_path: Path,
    protected_attrs: list[str] | None = None,
    decision: str | None = None,
    legitimate_paths: list[list[str]] | None = None,
    illegitimate_paths: list[list[str]] | None = None,
    spurious_paths: list[list[str]] | None = None,
) -> Path:
    """Render the causal DAG as an interactive HTML file using pyvis.

    Parameters
    ----------
    graph:
        The causal DAG to visualise.
    output_path:
        Destination path for the HTML file.
    protected_attrs:
        Node names to colour as protected (red).
    decision:
        Node name to colour as decision (green).
    legitimate_paths:
        Paths to highlight with blue dashed edges.
    illegitimate_paths:
        Paths to highlight with red solid edges.
    spurious_paths:
        Paths to highlight with orange edges.

    Returns
    -------
    Path
        Absolute path to the generated HTML file.
    """
    try:
        from pyvis.network import Network
    except ImportError:
        logger.error("pyvis is not installed. Run: pip install pyvis")
        raise

    output_path = Path(output_path)
    protected_attrs = protected_attrs or []
    legitimate_paths = legitimate_paths or []
    illegitimate_paths = illegitimate_paths or []
    spurious_paths = spurious_paths or []

    # Build edge classification maps
    edge_colors: dict[tuple[str, str], str] = {}
    edge_dashes: dict[tuple[str, str], bool] = {}
    edge_widths: dict[tuple[str, str], float] = {}

    def _mark_path(path: list[str], color: str, dashed: bool, width: float) -> None:
        for i in range(len(path) - 1):
            edge = (path[i], path[i + 1])
            edge_colors[edge] = color
            edge_dashes[edge] = dashed
            edge_widths[edge] = width

    for path in spurious_paths:
        _mark_path(path, EDGE_COLOR_SPURIOUS, False, 2.0)
    for path in legitimate_paths:
        _mark_path(path, EDGE_COLOR_LEGITIMATE, True, 2.5)
    for path in illegitimate_paths:
        _mark_path(path, EDGE_COLOR_ILLEGITIMATE, False, 3.0)

    net = Network(
        height="700px",
        width="100%",
        bgcolor="#1a1a2e",
        font_color="#ecf0f1",
        directed=True,
    )
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=120)

    # Add nodes
    for node in graph.nodes():
        if node in protected_attrs:
            color = COLOR_PROTECTED
            label = f"[PROTECTED]\n{node}"
            shape = "diamond"
            size = 30
        elif node == decision:
            color = COLOR_DECISION
            label = f"[DECISION]\n{node}"
            shape = "star"
            size = 35
        else:
            color = COLOR_MEDIATOR
            label = node
            shape = "dot"
            size = 22

        net.add_node(
            node,
            label=label,
            color=color,
            shape=shape,
            size=size,
            font={"size": 13, "color": "#ecf0f1"},
            title=_node_tooltip(node, graph, protected_attrs, decision),
        )

    # Add edges
    for src, tgt in graph.edges():
        edge_key = (src, tgt)
        color = edge_colors.get(edge_key, EDGE_COLOR_NEUTRAL)
        dashed = edge_dashes.get(edge_key, False)
        width = edge_widths.get(edge_key, 1.5)

        net.add_edge(
            src,
            tgt,
            color=color,
            width=width,
            dashes=dashed,
            arrows="to",
            title=f"{src} → {tgt}",
        )

    # Add legend as a separate HTML section via options
    output_path.parent.mkdir(parents=True, exist_ok=True)
    net.save_graph(str(output_path))

    # Inject legend into the saved HTML
    _inject_legend(output_path)

    logger.info("Interactive DAG visualization saved to %s", output_path.resolve())
    return output_path.resolve()


def render_static(
    graph: nx.DiGraph,
    output_path: Path,
    protected_attrs: list[str] | None = None,
    decision: str | None = None,
) -> Path:
    """Render the DAG as a static PNG using matplotlib.

    Parameters
    ----------
    graph:
        The causal DAG to visualise.
    output_path:
        Destination path for the PNG file.
    protected_attrs:
        Node names to colour red.
    decision:
        Node name to colour green.

    Returns
    -------
    Path
        Absolute path to the generated PNG file.
    """
    import matplotlib.pyplot as plt

    protected_attrs = protected_attrs or []
    output_path = Path(output_path)

    try:
        pos = nx.nx_agraph.graphviz_layout(graph, prog="dot")
    except Exception:
        pos = nx.spring_layout(graph, seed=42, k=2.5)

    node_colors = []
    for node in graph.nodes():
        if node in protected_attrs:
            node_colors.append(COLOR_PROTECTED)
        elif node == decision:
            node_colors.append(COLOR_DECISION)
        else:
            node_colors.append(COLOR_MEDIATOR)

    fig, ax = plt.subplots(figsize=(14, 9), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    nx.draw_networkx(
        graph,
        pos=pos,
        ax=ax,
        node_color=node_colors,
        node_size=1800,
        font_size=9,
        font_color="#ecf0f1",
        edge_color=EDGE_COLOR_NEUTRAL,
        arrows=True,
        arrowsize=18,
        width=1.8,
    )

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLOR_PROTECTED, label="Protected attribute"),
        Patch(facecolor=COLOR_DECISION, label="Decision variable"),
        Patch(facecolor=COLOR_MEDIATOR, label="Mediator / other"),
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper left",
        facecolor="#2c3e50",
        labelcolor="#ecf0f1",
        framealpha=0.9,
    )

    ax.set_title("CausalFair — Causal DAG", color="#ecf0f1", fontsize=14, pad=12)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    logger.info("Static DAG image saved to %s", output_path.resolve())
    return output_path.resolve()


# ── Internal helpers ──────────────────────────────────────────────────────────


def _node_tooltip(
    node: str, graph: nx.DiGraph, protected_attrs: list[str], decision: str | None
) -> str:
    role = "mediator"
    if node in protected_attrs:
        role = "protected attribute"
    elif node == decision:
        role = "decision variable"
    parents = list(graph.predecessors(node))
    children = list(graph.successors(node))
    return (
        f"<b>{node}</b><br>"
        f"Role: {role}<br>"
        f"Parents: {parents or 'none'}<br>"
        f"Children: {children or 'none'}"
    )


def _inject_legend(html_path: Path) -> None:
    """Inject a color-legend div into the generated pyvis HTML."""
    legend_html = """
<div style="
    position: fixed; bottom: 20px; left: 20px; z-index: 1000;
    background: rgba(26,26,46,0.92); border: 1px solid #444;
    border-radius: 8px; padding: 12px 16px; font-family: sans-serif;
    color: #ecf0f1; font-size: 12px; min-width: 200px;
">
  <b style="font-size:13px">CausalFair Legend</b><br><br>
  <span style="display:inline-block;width:14px;height:14px;background:#e74c3c;border-radius:50%;margin-right:6px;vertical-align:middle"></span>Protected attribute<br>
  <span style="display:inline-block;width:14px;height:14px;background:#27ae60;border-radius:50%;margin-right:6px;vertical-align:middle"></span>Decision variable<br>
  <span style="display:inline-block;width:14px;height:14px;background:#2980b9;border-radius:50%;margin-right:6px;vertical-align:middle"></span>Mediator / other<br>
  <br>
  <span style="display:inline-block;width:30px;height:3px;background:#e74c3c;margin-right:6px;vertical-align:middle"></span>Illegitimate path edge<br>
  <span style="display:inline-block;width:30px;height:3px;background:#2980b9;border-top:3px dashed #2980b9;background:none;margin-right:6px;vertical-align:middle"></span>Legitimate path edge<br>
  <span style="display:inline-block;width:30px;height:3px;background:#e67e22;margin-right:6px;vertical-align:middle"></span>Spurious path edge<br>
</div>
"""
    content = html_path.read_text(encoding="utf-8")
    content = content.replace("</body>", legend_html + "\n</body>")
    html_path.write_text(content, encoding="utf-8")
