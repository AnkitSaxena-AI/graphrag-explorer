"""The knowledge graph: build, merge, detect communities, cache and traverse.

Wraps a ``networkx.MultiDiGraph``. Entities are merged by a normalised key so
"Doudna" and "Jennifer Doudna" do not become two nodes. Every node and edge
remembers which source chunks it came from, which is what makes grounded
citations possible at answer time.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx

from .chunking import Chunk, normalize_name, display_name


class KnowledgeGraph:
    def __init__(self):
        self.g = nx.MultiDiGraph()
        self.chunks: Dict[str, Chunk] = {}
        self.community_summaries: Dict[int, str] = {}
        self._ug: Optional[nx.Graph] = None

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def add_entity(self, name: str, type_: str = "Concept", description: str = "",
                   chunk_id: Optional[str] = None) -> str:
        key = normalize_name(name)
        if not key:
            return ""
        if self.g.has_node(key):
            node = self.g.nodes[key]
            node["mentions"] += 1
            disp = display_name(name)
            if len(disp) > len(node["display"]):
                node["display"] = disp
            if description and len(description) > len(node.get("description", "")):
                node["description"] = description
            if type_ and type_ != "Concept" and node.get("type") in ("", "Concept"):
                node["type"] = type_
        else:
            self.g.add_node(key, display=display_name(name), type=type_ or "Concept",
                            description=description, mentions=1, chunks=set(),
                            community=0)
            node = self.g.nodes[key]
        if chunk_id:
            node["chunks"].add(chunk_id)
        self._ug = None
        return key

    def add_relation(self, source: str, relation: str, target: str,
                     description: str = "", chunk_id: Optional[str] = None) -> None:
        s = self.add_entity(source)
        t = self.add_entity(target)
        if not (s and t and relation):
            return
        rel = re.sub(r"\s+", " ", relation).strip().lower()
        if self.g.has_edge(s, t, key=rel):
            data = self.g.edges[s, t, rel]
            if description and len(description) > len(data.get("description", "")):
                data["description"] = description
        else:
            self.g.add_edge(s, t, key=rel, relation=rel, description=description,
                            chunks=set())
            data = self.g.edges[s, t, rel]
        if chunk_id:
            data["chunks"].add(chunk_id)
        self._ug = None

    @classmethod
    def from_extractions(cls, extractions, chunks: List[Chunk], settings) -> "KnowledgeGraph":
        kg = cls()
        for ch in chunks:
            kg.chunks[ch.chunk_id] = ch
        for ext in extractions:
            cid = getattr(ext, "chunk_id", None)
            for e in ext.entities:
                kg.add_entity(e.name, e.type, e.description, cid)
            for r in ext.relations:
                kg.add_relation(r.source, r.relation, r.target, r.description, cid)
        kg.finalize(chunks, settings)
        return kg

    def finalize(self, chunks: List[Chunk], settings) -> "KnowledgeGraph":
        for ch in chunks:
            self.chunks.setdefault(ch.chunk_id, ch)
        self.link_sources_by_mention(chunks)
        if getattr(settings, "detect_communities", True):
            self.detect_communities()
        self._ug = None
        return self

    # ------------------------------------------------------------------
    # Source linking (enables citations even for triples without provenance)
    # ------------------------------------------------------------------
    def link_sources_by_mention(self, chunks: List[Chunk]) -> None:
        lowered = [(c.chunk_id, c.text.lower()) for c in chunks]
        for key, data in self.g.nodes(data=True):
            disp = data["display"].lower()
            if len(disp) < 3:
                continue
            for cid, text in lowered:
                if disp in text:
                    data["chunks"].add(cid)
        for s, t, data in self.g.edges(data=True):
            sd = self.g.nodes[s]["display"].lower()
            td = self.g.nodes[t]["display"].lower()
            for cid, text in lowered:
                if sd in text and td in text:
                    data["chunks"].add(cid)

    # ------------------------------------------------------------------
    # Community detection
    # ------------------------------------------------------------------
    def detect_communities(self) -> int:
        ug = self.undirected()
        if ug.number_of_nodes() == 0:
            return 0
        comms = None
        try:
            from networkx.algorithms.community import louvain_communities
            comms = louvain_communities(ug, seed=42)
        except Exception:
            try:
                from networkx.algorithms.community import greedy_modularity_communities
                comms = list(greedy_modularity_communities(ug))
            except Exception:
                comms = [set(ug.nodes())]
        for i, com in enumerate(comms):
            for n in com:
                if self.g.has_node(n):
                    self.g.nodes[n]["community"] = i
        return len(comms)

    # ------------------------------------------------------------------
    # Traversal helpers
    # ------------------------------------------------------------------
    def undirected(self) -> nx.Graph:
        if self._ug is None:
            ug = nx.Graph()
            ug.add_nodes_from(self.g.nodes())
            for s, t in self.g.edges():
                if s != t:
                    ug.add_edge(s, t)
            self._ug = ug
        return self._ug

    def neighbors(self, key: str) -> List[str]:
        ug = self.undirected()
        return list(ug.neighbors(key)) if ug.has_node(key) else []

    def khop_nodes(self, seeds: Iterable[str], hops: int) -> Set[str]:
        ug = self.undirected()
        frontier = {s for s in seeds if ug.has_node(s)}
        seen = set(frontier)
        for _ in range(max(0, hops)):
            nxt = set()
            for n in frontier:
                nxt.update(ug.neighbors(n))
            nxt -= seen
            seen |= nxt
            frontier = nxt
            if not frontier:
                break
        return seen

    def shortest_path(self, a: str, b: str) -> List[str]:
        ug = self.undirected()
        if not (ug.has_node(a) and ug.has_node(b)):
            return []
        try:
            return nx.shortest_path(ug, a, b)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

    def edges_among(self, keys: Set[str]) -> List[Tuple[str, str, dict]]:
        out = []
        for s, t, data in self.g.edges(data=True):
            if s in keys and t in keys:
                out.append((s, t, data))
        return out

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    def node(self, key: str) -> dict:
        return self.g.nodes[key]

    def display(self, key: str) -> str:
        return self.g.nodes[key]["display"] if self.g.has_node(key) else key

    def entity_text(self, key: str) -> str:
        d = self.g.nodes[key]
        return f"{d['display']} ({d['type']}): {d.get('description', '')}".strip()

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        return self.chunks.get(chunk_id)

    def stats(self) -> dict:
        docs = {c.doc_id for c in self.chunks.values()}
        comms = {d.get("community", 0) for _, d in self.g.nodes(data=True)}
        return {
            "entities": self.g.number_of_nodes(),
            "relations": self.g.number_of_edges(),
            "documents": len(docs),
            "chunks": len(self.chunks),
            "communities": len(comms) if self.g.number_of_nodes() else 0,
        }

    # ------------------------------------------------------------------
    # Caching (JSON, backend-independent -- embeddings are recomputed on load)
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        nodes = []
        for key, d in self.g.nodes(data=True):
            nodes.append({
                "key": key, "display": d["display"], "type": d.get("type", "Concept"),
                "description": d.get("description", ""), "mentions": d.get("mentions", 1),
                "community": d.get("community", 0), "chunks": sorted(d.get("chunks", [])),
            })
        edges = []
        for s, t, d in self.g.edges(data=True):
            edges.append({
                "source": s, "target": t, "relation": d.get("relation", ""),
                "description": d.get("description", ""),
                "chunks": sorted(d.get("chunks", [])),
            })
        chunks = [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": c.title,
                   "index": c.index, "text": c.text} for c in self.chunks.values()]
        return {"nodes": nodes, "edges": edges, "chunks": chunks,
                "community_summaries": {str(k): v for k, v in self.community_summaries.items()},
                "stats": self.stats()}

    @classmethod
    def from_dict(cls, data: dict) -> "KnowledgeGraph":
        kg = cls()
        for c in data.get("chunks", []):
            kg.chunks[c["chunk_id"]] = Chunk(
                chunk_id=c["chunk_id"], doc_id=c["doc_id"], title=c["title"],
                index=c.get("index", 0), text=c["text"])
        for n in data.get("nodes", []):
            kg.g.add_node(n["key"], display=n["display"], type=n.get("type", "Concept"),
                          description=n.get("description", ""), mentions=n.get("mentions", 1),
                          community=n.get("community", 0), chunks=set(n.get("chunks", [])))
        for e in data.get("edges", []):
            rel = e.get("relation", "")
            kg.g.add_edge(e["source"], e["target"], key=rel, relation=rel,
                          description=e.get("description", ""), chunks=set(e.get("chunks", [])))
        kg.community_summaries = {int(k): v for k, v in
                                  data.get("community_summaries", {}).items()}
        return kg

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "KnowledgeGraph":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))
