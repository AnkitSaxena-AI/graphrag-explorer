"""Answer synthesis from retrieved graph context.

With a generative LLM we prompt it to answer *only* from the assembled context
and to cite [S#] passages. Without a key we still return a useful, grounded
answer assembled extractively from the relationships and source passages, so
the app never hard-fails on a missing secret.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .prompts import ANSWER_SYSTEM, ANSWER_TEMPLATE
from .retrieval import RetrievalResult, Source


@dataclass
class Answer:
    question: str
    text: str
    sources: List[Source] = field(default_factory=list)
    retrieval: Optional[RetrievalResult] = None
    provider: str = "extractive-fallback"
    is_fallback: bool = True


def _extractive_answer(question: str, r: RetrievalResult, kg) -> str:
    parts: List[str] = [
        "_No LLM key configured, so this answer is assembled directly from the "
        "knowledge graph (entities, relationships and cited passages)._\n"
    ]
    if r.paths:
        parts.append("**How the entities connect:**")
        for line in r.display_paths(kg)[:5]:
            parts.append(f"- {line}")
        parts.append("")
    if r.edges:
        parts.append("**Key relationships:**")
        for s, t, d in r.edges[:8]:
            cite = ""
            chunks = list(d.get("chunks", []))
            if chunks:
                hit = next((x for x in r.sources if x.chunk_id in chunks), None)
                if hit:
                    cite = f" [{hit.cite}]"
            parts.append(f"- {kg.display(s)} {d.get('relation','—')} "
                         f"{kg.display(t)}{cite}")
        parts.append("")
    if r.sources:
        parts.append("**Sources:** " + ", ".join(f"[{s.cite}] {s.title}"
                                                  for s in r.sources))
    return "\n".join(parts)


def answer(llm, question: str, retrieval: RetrievalResult, settings, kg) -> Answer:
    if llm is not None and getattr(llm, "is_generative", False):
        prompt = ANSWER_TEMPLATE.format(question=question, context=retrieval.context)
        text = llm.complete(prompt, system=ANSWER_SYSTEM)
        return Answer(question=question, text=text.strip(), sources=retrieval.sources,
                      retrieval=retrieval, provider=getattr(llm, "name", "llm"),
                      is_fallback=False)
    text = _extractive_answer(question, retrieval, kg)
    return Answer(question=question, text=text, sources=retrieval.sources,
                  retrieval=retrieval, provider="extractive-fallback", is_fallback=True)
