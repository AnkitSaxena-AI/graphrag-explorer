"""Hybrid graph retrieval.

Given a question we (1) seed entities by vector similarity over entity
descriptions *and* by direct name match, (2) traverse the graph up to N hops
and find the shortest paths that connect the seeds (this is what answers
multi-hop questions), (3) gather and rank the source passages, and (4)
assemble a cited context block plus the sub-graph to visualise.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

import numpy as np

from .graph_build import KnowledgeGraph

_TOKEN = re.compile(r"[a-z0-9]+")
_MAX_SUBGRAPH_NODES = 35


@dataclass
class Source:
    cite: str          # "S1"
    chunk_id: str
    doc_id: str
    title: str
    text: str


@dataclass
class RetrievalResult:
    query: str
    seeds: List[str] = field(default_factory=list)
    nodes: List[str] = field(default_factory=list)
    edges: List[Tuple[str, str, dict]] = field(default_factory=list)
    paths: List[List[str]] = field(default_factory=list)
    sources: List[Source] = field(default_factory=list)
    context: str = ""

    def display_paths(self, kg: "KnowledgeGraph") -> List[str]:
        return [" -> ".join(kg.display(k) for k in p) for p in self.paths]


class Retriever:
    def __init__(self, kg: KnowledgeGraph, embedder, settings):
        self.kg = kg
        self.embedder = embedder
        self.settings = settings

        self.keys: List[str] = list(kg.g.nodes())
        entity_texts = [kg.entity_text(k) for k in self.keys]
        self.chunk_ids: List[str] = list(kg.chunks.keys())
        chunk_texts = [kg.chunks[c].text for c in self.chunk_ids]

        # Fit the embedder on everything it will need to compare (matters for tfidf).
        embedder.fit(entity_texts + chunk_texts)
        self.entity_matrix = (embedder.encode(entity_texts) if entity_texts
                              else np.zeros((0, 1), dtype=np.float32))
        self.chunk_matrix = (embedder.encode(chunk_texts) if chunk_texts
                             else np.zeros((0, 1), dtype=np.float32))

    # ------------------------------------------------------------------
    def _seed(self, query: str) -> List[str]:
        q = self.embedder.encode([query])[0]
        sims = self.entity_matrix @ q if len(self.entity_matrix) else np.zeros(0)

        q_lower = query.lower()
        q_tokens = set(_TOKEN.findall(q_lower))
        scores: Dict[str, float] = {}
        for i, key in enumerate(self.keys):
            disp = self.kg.node(key)["display"].lower()
            score = float(sims[i]) if i < len(sims) else 0.0
            if disp and disp in q_lower:
                score += 3.0                       # full name appears in the query
            else:
                toks = [t for t in _TOKEN.findall(disp) if len(t) >= 4]
                if toks and any(t in q_tokens for t in toks):
                    score += 1.2                   # distinctive token overlap
            scores[key] = score

        ranked = sorted(scores, key=scores.get, reverse=True)
        seeds = [k for k in ranked if scores[k] > 0][: max(self.settings.seed_entities, 2)]
        return seeds or ranked[: self.settings.seed_entities]

    def _connecting_paths(self, seeds: List[str]) -> List[List[str]]:
        """Shortest paths between the strongest seeds -- the multi-hop chains.

        Restricted to the top seeds and sorted shortest-first so the cleanest
        connection is surfaced before any incidental long path.
        """
        top = seeds[:5]
        seen, paths = set(), []
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                p = self.kg.shortest_path(top[i], top[j])
                if 2 <= len(p) <= self.settings.max_hops * 2 + 2:
                    key = tuple(p)
                    if key not in seen:
                        seen.add(key)
                        paths.append(p)
        paths.sort(key=len)
        return paths

    def _select_nodes(self, seeds: List[str], query_vec: np.ndarray) -> List[str]:
        reached = self.kg.khop_nodes(seeds, self.settings.max_hops)
        path_nodes = {n for p in self._connecting_paths(seeds) for n in p}
        must = set(seeds) | path_nodes
        if len(reached) <= _MAX_SUBGRAPH_NODES:
            chosen = reached
        else:
            rest = list(reached - must)
            idx = {k: i for i, k in enumerate(self.keys)}
            rest.sort(key=lambda k: float(self.entity_matrix[idx[k]] @ query_vec)
                      if k in idx else 0.0, reverse=True)
            chosen = must | set(rest[: max(0, _MAX_SUBGRAPH_NODES - len(must))])
        ordered = list(seeds) + [k for k in chosen if k not in set(seeds)]
        return ordered

    def _gather_sources(self, query: str, nodes: List[str],
                        edges: List[Tuple[str, str, dict]]) -> List[Source]:
        wanted: Set[str] = set()
        for k in nodes:
            wanted |= set(self.kg.node(k).get("chunks", []))
        for _, _, d in edges:
            wanted |= set(d.get("chunks", []))
        if not wanted:
            return []
        q = self.embedder.encode([query])[0]
        idx = {c: i for i, c in enumerate(self.chunk_ids)}
        scored = []
        for cid in wanted:
            i = idx.get(cid)
            sim = float(self.chunk_matrix[i] @ q) if i is not None else 0.0
            scored.append((sim, cid))
        scored.sort(reverse=True)
        sources = []
        for n, (_, cid) in enumerate(scored[: self.settings.max_context_chunks], 1):
            ch = self.kg.get_chunk(cid)
            if ch:
                sources.append(Source(cite=f"S{n}", chunk_id=cid, doc_id=ch.doc_id,
                                      title=ch.title, text=ch.text))
        return sources

    def _assemble_context(self, nodes: List[str], edges, sources: List[Source],
                          paths: List[List[str]]) -> str:
        lines: List[str] = []
        summaries = getattr(self.kg, "community_summaries", {}) or {}
        if summaries:
            present = {self.kg.node(k).get("community", 0) for k in nodes
                       if self.kg.g.has_node(k)}
            chosen = [summaries[c] for c in present if c in summaries]
            if chosen:
                lines.append("## Theme summaries")
                for s in chosen[:4]:
                    lines.append(f"- {s}")
                lines.append("")
        lines.append("## Entities")
        for k in nodes[:_MAX_SUBGRAPH_NODES]:
            d = self.kg.node(k)
            desc = d.get("description", "")
            lines.append(f"- {d['display']} ({d.get('type','Concept')})"
                         + (f": {desc}" if desc else ""))
        lines.append("")
        lines.append("## Relationships")
        for s, t, d in edges[: self.settings.max_relations]:
            lines.append(f"- {self.kg.display(s)} --[{d.get('relation','related to')}]--> "
                         f"{self.kg.display(t)}")
        if paths:
            lines.append("")
            lines.append("## Connecting paths (multi-hop)")
            for p in paths[:6]:
                lines.append("- " + " -> ".join(self.kg.display(k) for k in p))
        lines.append("")
        lines.append("## Source passages")
        for s in sources:
            snippet = " ".join(s.text.split())
            lines.append(f"[{s.cite}] ({s.title}) {snippet}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def retrieve(self, query: str) -> RetrievalResult:
        if self.kg.g.number_of_nodes() == 0:
            return RetrievalResult(query=query, context="(empty graph)")
        seeds = self._seed(query)
        q_vec = self.embedder.encode([query])[0]
        nodes = self._select_nodes(seeds, q_vec)
        node_set = set(nodes)
        edges = self.kg.edges_among(node_set)
        paths = self._connecting_paths(seeds)
        sources = self._gather_sources(query, nodes, edges)
        context = self._assemble_context(nodes, edges, sources, paths)
        return RetrievalResult(query=query, seeds=seeds, nodes=nodes, edges=edges,
                               paths=paths, sources=sources, context=context)
