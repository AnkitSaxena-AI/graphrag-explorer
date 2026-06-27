"""GraphRAG Knowledge Explorer -- a graph-based retrieval-augmented generation
pipeline: documents -> LLM-extracted (entity, relation, entity) triples ->
NetworkX knowledge graph -> hybrid (vector + graph traversal) retrieval ->
cited, multi-hop answers with an interactive sub-graph view.
"""
from .config import Settings
from .pipeline import GraphRAG, SAMPLE_QUESTIONS
from .graph_build import KnowledgeGraph
from .embeddings import get_embedder
from .llm import get_llm, GroqLLM, GeminiLLM, ExtractiveFallbackLLM, LLM
from .retrieval import Retriever, RetrievalResult
from .qa import answer, Answer

__version__ = "1.0.0"

__all__ = [
    "Settings", "GraphRAG", "SAMPLE_QUESTIONS", "KnowledgeGraph", "get_embedder",
    "get_llm", "GroqLLM", "GeminiLLM", "ExtractiveFallbackLLM", "LLM",
    "Retriever", "RetrievalResult", "answer", "Answer", "__version__",
]
