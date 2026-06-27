"""Build the shipped demo graph cache and render the documentation figures.

Runs the *real* pipeline (chunk -> extract -> build graph -> communities) over
the bundled corpus, but with the offline ``StubLLM`` from ``demo_kb`` instead of
a live model, so it needs no key and no network. Output:

    graph_cache/graph.json        # prebuilt graph the app loads instantly
    assets/knowledge_graph.png    # full graph figure (README / report)
    assets/subgraph_example.png   # a retrieved multi-hop sub-graph

Usage:  python scripts/build_demo_cache.py
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from graphrag.config import Settings          # noqa: E402
from graphrag.pipeline import GraphRAG          # noqa: E402
from graphrag import viz                        # noqa: E402
from demo_kb import StubLLM                      # noqa: E402


def main() -> None:
    os.chdir(ROOT)
    settings = Settings.from_env()
    settings.detect_communities = True

    print("Building knowledge graph from corpus with the offline StubLLM ...")
    rag = GraphRAG(settings, llm=StubLLM()).build()
    cache_path = rag.save(settings.cache_path)
    stats = rag.stats()
    print(f"  cache  -> {cache_path}")
    print(f"  stats  -> {stats}")

    os.makedirs("assets", exist_ok=True)
    full_png = os.path.join("assets", "knowledge_graph.png")
    viz.render_matplotlib(
        rag.kg, full_png,
        title="GraphRAG Knowledge Graph  ·  Space · Biotech · AI",
    )
    print(f"  figure -> {full_png}")

    demo_q = "Trace a path from deep learning to the Mars rover Perseverance."
    r = rag.retrieve(demo_q)
    sub_png = os.path.join("assets", "subgraph_example.png")
    viz.render_matplotlib(
        rag.kg, sub_png, nodes=r.nodes, highlight=r.seeds,
        title=f"Retrieved sub-graph for: {demo_q}", figsize=(13, 9),
    )
    print(f"  figure -> {sub_png}  (nodes={len(r.nodes)}, seeds={len(r.seeds)})")
    print("Done.")


if __name__ == "__main__":
    main()
