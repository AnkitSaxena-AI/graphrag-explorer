"""Graph visualisation.

``graph_html`` produces a self-contained interactive pyvis network (embedded in
Streamlit). ``render_matplotlib`` produces a static PNG for the report/README.
Both colour nodes by community and can highlight a retrieved sub-graph.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Set

# A colour-blind-friendly-ish qualitative palette.
PALETTE = [
    "#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1",
    "#76b7b2", "#edc948", "#ff9da7", "#9c755f", "#bab0ac",
]
HIGHLIGHT = "#e3342f"
SEED = "#111827"


def _node_size(mentions: int, highlight: bool) -> float:
    base = 12 + 6 * math.log1p(max(mentions, 1))
    return base + (10 if highlight else 0)


def _net_to_html(net) -> str:
    try:
        html = net.generate_html(notebook=False)
        if html:
            return html
    except Exception:
        pass
    import tempfile
    import os
    path = os.path.join(tempfile.mkdtemp(), "graph.html")
    net.save_graph(path)
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def graph_html(kg, nodes: Optional[Iterable[str]] = None,
               seeds: Optional[Iterable[str]] = None,
               edges=None, height: str = "620px", physics: bool = True) -> str:
    """Render an interactive pyvis graph.

    If ``nodes`` is given, only that sub-graph is drawn. ``seeds`` are emphasised.
    """
    from pyvis.network import Network

    sub: Optional[Set[str]] = set(nodes) if nodes is not None else None
    seed_set: Set[str] = set(seeds or [])

    net = Network(height=height, width="100%", directed=True, notebook=False,
                  cdn_resources="in_line", bgcolor="#ffffff", font_color="#222222")
    if physics:
        net.barnes_hut(gravity=-12000, spring_length=130, spring_strength=0.02)
    net.toggle_physics(physics)

    for key, d in kg.g.nodes(data=True):
        if sub is not None and key not in sub:
            continue
        is_seed = key in seed_set
        community = d.get("community", 0)
        color = HIGHLIGHT if is_seed else PALETTE[community % len(PALETTE)]
        title = f"{d.get('type','Concept')}"
        if d.get("description"):
            title += f" — {d['description']}"
        net.add_node(key, label=d.get("display", key), title=title,
                     color={"background": color, "border": SEED if is_seed else "#555"},
                     size=_node_size(d.get("mentions", 1), is_seed),
                     borderWidth=3 if is_seed else 1)

    drawn = {n for n in kg.g.nodes() if sub is None or n in sub}
    for s, t, d in kg.g.edges(data=True):
        if s not in drawn or t not in drawn:
            continue
        net.add_edge(s, t, label=d.get("relation", ""), title=d.get("relation", ""),
                     color="#9aa0a6", arrowStrikethrough=False)
    net.set_options('{"edges":{"font":{"size":9,"align":"middle"},'
                    '"smooth":{"type":"continuous"}},'
                    '"nodes":{"font":{"size":14}},'
                    '"interaction":{"hover":true,"tooltipDelay":120}}')
    return _net_to_html(net)


def render_matplotlib(kg, path: str, title: str = "Knowledge Graph",
                      highlight: Optional[Iterable[str]] = None,
                      nodes: Optional[Iterable[str]] = None,
                      figsize=(14, 10), seed: int = 7) -> str:
    """Static PNG via networkx + matplotlib (for the report/README)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    sub = set(nodes) if nodes is not None else set(kg.g.nodes())
    hl = set(highlight or [])
    ug = nx.Graph()
    ug.add_nodes_from(n for n in kg.g.nodes() if n in sub)
    for s, t in kg.g.edges():
        if s in sub and t in sub and s != t:
            ug.add_edge(s, t)

    pos = nx.spring_layout(ug, seed=seed, k=0.6, iterations=120)
    fig, ax = plt.subplots(figsize=figsize)
    node_colors, node_sizes = [], []
    for n in ug.nodes():
        d = kg.g.nodes[n]
        if n in hl:
            node_colors.append(HIGHLIGHT)
        else:
            node_colors.append(PALETTE[d.get("community", 0) % len(PALETTE)])
        node_sizes.append(300 + 220 * math.log1p(d.get("mentions", 1)))
    nx.draw_networkx_edges(ug, pos, ax=ax, edge_color="#cccccc", width=1.0)
    nx.draw_networkx_nodes(ug, pos, ax=ax, node_color=node_colors,
                           node_size=node_sizes, edgecolors="#444444", linewidths=0.6)
    labels = {n: kg.g.nodes[n]["display"] for n in ug.nodes()}
    nx.draw_networkx_labels(ug, pos, labels, ax=ax, font_size=8)
    ax.set_title(title, fontsize=15)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
