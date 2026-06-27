"""Offline test suite for the GraphRAG Knowledge Explorer.

Proves the whole pipeline -- chunk -> extract -> build graph -> hybrid
multi-hop retrieval -> cited answer -> visualisation -- works with **no API
key and no network**, by stubbing the LLM (the same offline-stub technique used
for the agent loop). The embedder is the pure-numpy hashing backend, so these
tests need neither langchain nor sentence-transformers nor a model download.

Run:  pytest -q
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from graphrag.config import Settings
from graphrag.chunking import chunk_documents, load_corpus, normalize_name
from graphrag.extraction import safe_json_parse, parse_extraction
from graphrag.embeddings import HashingEmbedder, TfidfEmbedder
from graphrag.graph_build import KnowledgeGraph
from graphrag.pipeline import GraphRAG
from graphrag.qa import answer
from graphrag import viz


# --------------------------------------------------------------------------
# A deterministic stub LLM + a tiny two-document corpus that forms a known
# multi-hop chain:  Ada -> LabX -> RoboCar -> VisionNet -> DeepNet ->
# GeneSolver -> Protein  (spanning two documents through the shared VisionNet).
# --------------------------------------------------------------------------
ENTS_A = [("Ada", "Person", "founder of LabX"),
          ("LabX", "Organization", "a research lab"),
          ("RoboCar", "Technology", "an autonomous rover"),
          ("VisionNet", "Model", "a computer-vision model")]
RELS_A = [("Ada", "founded", "LabX"), ("LabX", "built", "RoboCar"),
          ("RoboCar", "uses", "VisionNet")]
ENTS_B = [("VisionNet", "Model", "a computer-vision model"),
          ("DeepNet", "Concept", "deep learning"),
          ("GeneSolver", "Model", "predicts protein structures"),
          ("Protein", "Molecule", "a folded protein")]
RELS_B = [("VisionNet", "is a form of", "DeepNet"),
          ("DeepNet", "powers", "GeneSolver"),
          ("GeneSolver", "predicts", "Protein")]

DOC_A = ("Ada founded LabX. LabX built RoboCar. "
         "RoboCar uses VisionNet for navigation.")
DOC_B = ("VisionNet is a form of DeepNet. DeepNet powers GeneSolver. "
         "GeneSolver predicts Protein structures.")


def _json(ents, rels):
    return json.dumps({
        "entities": [{"name": n, "type": t, "description": d} for n, t, d in ents],
        "relationships": [{"source": s, "relation": r, "target": o,
                           "description": ""} for s, r, o in rels]})


class StubLLM:
    """Returns canned triples for extraction prompts (broken JSON first, then
    valid, to prove tolerant parsing) and a short answer for answer prompts."""

    name = "stub-llm"
    is_generative = True

    def __init__(self):
        self.calls = 0

    def complete(self, prompt, system=None):
        if "# Question" in prompt:
            return "The entities are connected as shown. [S1]\nReasoning path: stub."
        # extraction
        if "RoboCar" in prompt and "GeneSolver" not in prompt:
            payload = _json(ENTS_A, RELS_A)
        elif "GeneSolver" in prompt:
            payload = _json(ENTS_B, RELS_B)
        else:
            payload = _json([], [])
        # First extraction call returns the JSON wrapped in a code fence with a
        # trailing comma, exercising the tolerant parser.
        self.calls += 1
        if self.calls == 1:
            return "```json\n" + payload[:-1] + ",}\n```"  # malformed-ish fence
        return payload


@pytest.fixture
def tiny_corpus(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "01_a.txt").write_text(DOC_A, encoding="utf-8")
    (d / "02_b.txt").write_text(DOC_B, encoding="utf-8")
    return str(d)


@pytest.fixture
def rag(tiny_corpus):
    settings = Settings(embeddings="hashing", max_hops=4, seed_entities=6)
    return GraphRAG(settings, llm=StubLLM()).build(corpus_dir=tiny_corpus)


# --------------------------------------------------------------------------
# 1. JSON parsing is tolerant
# --------------------------------------------------------------------------
def test_safe_json_parse_handles_fences_and_trailing_commas():
    assert safe_json_parse('```json\n{"a": 1,}\n```') == {"a": 1}
    got = safe_json_parse('blah blah {"entities": [], "relationships": []} tail')
    assert got == {"entities": [], "relationships": []}
    assert safe_json_parse("not json at all") is None


def test_parse_extraction_validates_and_drops_garbage():
    data = {"entities": [{"name": "X", "type": "Concept", "description": "d"},
                         {"name": ""}],  # dropped
            "relationships": [{"source": "X", "relation": "rel", "target": "Y"},
                              {"source": "X"}]}  # dropped (no target/relation)
    ext = parse_extraction("c0", data)
    assert [e.name for e in ext.entities] == ["X"]
    assert len(ext.relations) == 1 and ext.relations[0].target == "Y"


# --------------------------------------------------------------------------
# 2. Chunking + entity merge / normalisation
# --------------------------------------------------------------------------
def test_chunking_and_corpus_loading(tiny_corpus):
    docs = load_corpus(tiny_corpus)
    assert len(docs) == 2
    chunks = chunk_documents(docs, size=900, overlap=100)
    assert len(chunks) >= 2
    assert all(c.text for c in chunks)


def test_entity_normalisation_merges_variants():
    assert normalize_name("The LabX") == normalize_name("labx ") == "labx"
    kg = KnowledgeGraph()
    kg.add_entity("The LabX", "Organization", "lab")
    kg.add_entity("labx ", "Organization", "lab")
    assert kg.g.number_of_nodes() == 1
    assert kg.node("labx")["mentions"] == 2


# --------------------------------------------------------------------------
# 3. Embedders
# --------------------------------------------------------------------------
def test_hashing_embedder_deterministic_and_normalised():
    e = HashingEmbedder(dim=64)
    v = e.encode(["hello world", "hello world", "totally different text"])
    assert v.shape == (2 + 1, 64)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(v[0], v[1], atol=1e-6)          # identical text
    assert float(v[0] @ v[2]) < 0.999                          # different text
    # determinism across instances / processes (md5-based, not salted)
    np.testing.assert_allclose(HashingEmbedder(64).encode(["hello"])[0],
                               e.encode(["hello"])[0], atol=1e-6)


def test_tfidf_embedder_fit_encode():
    e = TfidfEmbedder().fit(["alpha beta gamma", "beta gamma delta"])
    v = e.encode(["alpha beta gamma"])
    assert v.shape[0] == 1
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


# --------------------------------------------------------------------------
# 4. Graph build from stubbed extractions
# --------------------------------------------------------------------------
def test_graph_built_with_expected_entities_and_edges(rag):
    stats = rag.stats()
    # 7 distinct entities across the two docs (VisionNet shared/merged)
    assert stats["entities"] == 7
    assert stats["relations"] == 6
    assert stats["documents"] == 2
    assert rag.kg.g.has_node(normalize_name("VisionNet"))
    # VisionNet is the bridge: it must touch both RoboCar and DeepNet
    nbrs = set(rag.kg.neighbors(normalize_name("VisionNet")))
    assert {normalize_name("RoboCar"), normalize_name("DeepNet")} <= nbrs


# --------------------------------------------------------------------------
# 5. Hybrid multi-hop retrieval is the heart of GraphRAG
# --------------------------------------------------------------------------
def test_multihop_retrieval_connects_across_documents(rag):
    result = rag.retrieve("How is Ada connected to a Protein?")
    nodes = set(result.nodes)
    # The whole chain should be pulled into the retrieved sub-graph...
    for name in ["Ada", "LabX", "RoboCar", "VisionNet", "DeepNet",
                 "GeneSolver", "Protein"]:
        assert normalize_name(name) in nodes, f"missing {name}"
    # ...and an explicit connecting path should be found between the seeds.
    chains = [p for p in result.paths
              if normalize_name("Ada") in p and normalize_name("Protein") in p]
    assert chains, "no Ada->Protein path found"
    longest = max(result.paths, key=len)
    assert len(longest) >= 6                       # a genuine multi-hop chain
    # citations + relationships present in the assembled context
    assert "[S1]" in result.context
    assert "VisionNet" in result.context
    assert result.sources, "no source passages cited"


# --------------------------------------------------------------------------
# 6. Answering: generative (stub) and extractive fallback
# --------------------------------------------------------------------------
def test_generative_answer_uses_llm(rag):
    ans = rag.query("How is Ada connected to a Protein?")
    assert ans.is_fallback is False
    assert ans.provider == "stub-llm"
    assert ans.text.strip()
    assert ans.sources


def test_extractive_fallback_without_key(tiny_corpus):
    # Build with the stub, then drop the LLM -> answers must still work.
    settings = Settings(embeddings="hashing", max_hops=4)
    rag = GraphRAG(settings, llm=StubLLM()).build(corpus_dir=tiny_corpus)
    rag.llm = None
    ans = rag.query("How is Ada connected to a Protein?")
    assert ans.is_fallback is True
    assert ans.provider == "extractive-fallback"
    assert "Ada" in ans.text or "LabX" in ans.text
    assert ans.sources


# --------------------------------------------------------------------------
# 7. Cache round-trip
# --------------------------------------------------------------------------
def test_cache_save_load_roundtrip(rag, tmp_path):
    path = str(tmp_path / "g.json")
    rag.save(path)
    reloaded = GraphRAG(Settings(embeddings="hashing")).load(path)
    assert reloaded.stats()["entities"] == rag.stats()["entities"]
    assert reloaded.stats()["relations"] == rag.stats()["relations"]
    # retrieval still works after a reload
    r = reloaded.retrieve("Ada and Protein")
    assert r.nodes


# --------------------------------------------------------------------------
# 8. Visualisation produces standalone HTML + a PNG
# --------------------------------------------------------------------------
def test_pyvis_and_matplotlib_render(rag, tmp_path):
    result = rag.retrieve("How is Ada connected to a Protein?")
    html = viz.graph_html(rag.kg, nodes=result.nodes, seeds=result.seeds)
    assert "<html" in html.lower() and "script" in html.lower()
    png = viz.render_matplotlib(rag.kg, str(tmp_path / "g.png"))
    assert os.path.getsize(png) > 0


# --------------------------------------------------------------------------
# 9. The shipped demo cache (if present) is valid and genuinely multi-hop
# --------------------------------------------------------------------------
def test_shipped_cache_is_multihop():
    cache = os.path.join(ROOT, "graph_cache", "graph.json")
    if not os.path.exists(cache):
        pytest.skip("demo cache not built yet")
    rag = GraphRAG(Settings(embeddings="hashing")).load(cache)
    s = rag.stats()
    assert s["entities"] > 50 and s["relations"] > 50
    # deep learning and Perseverance are in different domains but must connect
    path = rag.kg.shortest_path(normalize_name("deep learning"),
                                normalize_name("Perseverance"))
    assert len(path) >= 3, "expected a cross-domain path deep learning->Perseverance"
