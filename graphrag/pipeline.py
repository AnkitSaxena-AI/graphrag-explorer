"""High-level orchestrator that ties the whole GraphRAG pipeline together.

Typical use::

    rag = GraphRAG(Settings(), llm=get_llm(settings, key)).build()
    rag.save()                      # cache the extracted graph
    ans = rag.query("How is AlphaFold connected to DeepMind?")

or, with no key, load the shipped cache and answer extractively::

    rag = GraphRAG(Settings()).load()
    ans = rag.query("...")
"""
from __future__ import annotations

from typing import Callable, List, Optional

from .config import Settings
from .chunking import load_corpus, chunk_documents
from .embeddings import get_embedder
from .extraction import extract_corpus
from .graph_build import KnowledgeGraph
from .prompts import COMMUNITY_SUMMARY_TEMPLATE
from .qa import Answer, answer
from .retrieval import Retriever


class GraphRAG:
    def __init__(self, settings: Optional[Settings] = None, llm=None, embedder=None):
        self.settings = settings or Settings()
        self.llm = llm
        self.embedder = embedder or get_embedder(self.settings)
        self.kg: Optional[KnowledgeGraph] = None
        self.retriever: Optional[Retriever] = None

    # ------------------------------------------------------------------
    def build(self, corpus_dir: Optional[str] = None,
              progress: Optional[Callable] = None) -> "GraphRAG":
        """Extract a fresh knowledge graph from the corpus using the LLM."""
        if self.llm is None or not getattr(self.llm, "is_generative", False):
            raise RuntimeError(
                "build() needs a generative LLM (configure an API key), or call "
                "load() to use the prebuilt graph cache.")
        docs = load_corpus(corpus_dir or self.settings.corpus_dir)
        chunks = chunk_documents(docs, self.settings.chunk_size,
                                 self.settings.chunk_overlap)
        extractions = extract_corpus(self.llm, chunks, self.settings, progress)
        self.kg = KnowledgeGraph.from_extractions(extractions, chunks, self.settings)
        if self.settings.summarize_communities:
            self.summarize_communities()
        self._index()
        return self

    def load(self, cache_path: Optional[str] = None) -> "GraphRAG":
        """Load a prebuilt graph cache (no LLM/key required)."""
        self.kg = KnowledgeGraph.load(cache_path or self.settings.cache_path)
        self._index()
        return self

    def save(self, cache_path: Optional[str] = None) -> str:
        if self.kg is None:
            raise RuntimeError("Nothing to save; build() or load() first.")
        path = cache_path or self.settings.cache_path
        self.kg.save(path)
        return path

    def _index(self) -> None:
        self.retriever = Retriever(self.kg, self.embedder, self.settings)

    # ------------------------------------------------------------------
    def query(self, question: str) -> Answer:
        if self.retriever is None:
            raise RuntimeError("Call build() or load() before query().")
        result = self.retriever.retrieve(question)
        return answer(self.llm, question, result, self.settings, self.kg)

    def retrieve(self, question: str):
        if self.retriever is None:
            raise RuntimeError("Call build() or load() before retrieve().")
        return self.retriever.retrieve(question)

    def stats(self) -> dict:
        return self.kg.stats() if self.kg else {}

    # ------------------------------------------------------------------
    def summarize_communities(self) -> None:
        """Optional GraphRAG 'global' step: one LLM summary per community."""
        if self.llm is None or not getattr(self.llm, "is_generative", False):
            return
        by_comm = {}
        for key, d in self.kg.g.nodes(data=True):
            by_comm.setdefault(d.get("community", 0), []).append(key)
        for cid, keys in by_comm.items():
            ents = "\n".join(f"- {self.kg.entity_text(k)}" for k in keys[:30])
            rels = []
            kset = set(keys)
            for s, t, dd in self.kg.edges_among(kset)[:40]:
                rels.append(f"- {self.kg.display(s)} {dd.get('relation','')} "
                            f"{self.kg.display(t)}")
            prompt = COMMUNITY_SUMMARY_TEMPLATE.format(
                entities=ents, relationships="\n".join(rels))
            try:
                self.kg.community_summaries[cid] = self.llm.complete(prompt).strip()
            except Exception:
                continue


SAMPLE_QUESTIONS: List[str] = [
    "Which AI lab developed a system that predicts protein structures, and who led it?",
    "How are the company that builds Crew Dragon and the International Space Station connected?",
    "What gene-editing tool won a Nobel Prize, and how does it relate to DNA?",
    "Trace a path from deep learning to the Mars rover Perseverance.",
    "What do AlphaFold and the mRNA COVID-19 vaccines have in common?",
    "Who revealed the structure of DNA and what evidence did they rely on?",
]
