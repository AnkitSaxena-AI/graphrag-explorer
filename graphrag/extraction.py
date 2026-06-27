"""Turn chunks into graph fragments by prompting the LLM for JSON triples."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .chunking import Chunk
from .prompts import EXTRACTION_SYSTEM, EXTRACTION_TEMPLATE


@dataclass
class Entity:
    name: str
    type: str = "Concept"
    description: str = ""


@dataclass
class Relation:
    source: str
    relation: str
    target: str
    description: str = ""


@dataclass
class ChunkExtraction:
    chunk_id: str
    entities: List[Entity] = field(default_factory=list)
    relations: List[Relation] = field(default_factory=list)


# --------------------------------------------------------------------------
# Tolerant JSON parsing -- LLMs wrap JSON in prose / code fences / trailing commas
# --------------------------------------------------------------------------
def safe_json_parse(text: str) -> Optional[dict]:
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[A-Za-z0-9]*\n?", "", t)
        t = re.sub(r"\n?```$", "", t).strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    start = t.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(t)):
        if t[i] == "{":
            depth += 1
        elif t[i] == "}":
            depth -= 1
            if depth == 0:
                candidate = t[start:i + 1]
                for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
                    try:
                        return json.loads(attempt)
                    except Exception:
                        continue
                return None
    return None


def _clean(s: object) -> str:
    return re.sub(r"\s+", " ", str(s)).strip() if s is not None else ""


def parse_extraction(chunk_id: str, data: Optional[dict]) -> ChunkExtraction:
    """Validate and coerce a parsed JSON object into a ChunkExtraction."""
    ext = ChunkExtraction(chunk_id=chunk_id)
    if not isinstance(data, dict):
        return ext
    for e in data.get("entities", []) or []:
        if not isinstance(e, dict):
            continue
        name = _clean(e.get("name"))
        if not name:
            continue
        ext.entities.append(
            Entity(name=name, type=_clean(e.get("type")) or "Concept",
                   description=_clean(e.get("description")))
        )
    for r in data.get("relationships", []) or data.get("relations", []) or []:
        if not isinstance(r, dict):
            continue
        src = _clean(r.get("source") or r.get("from"))
        tgt = _clean(r.get("target") or r.get("to"))
        rel = _clean(r.get("relation") or r.get("type") or r.get("label"))
        if not (src and tgt and rel):
            continue
        ext.relations.append(
            Relation(source=src, relation=rel, target=tgt,
                     description=_clean(r.get("description")))
        )
    return ext


def extract_from_chunk(llm, chunk: Chunk, settings) -> ChunkExtraction:
    prompt = EXTRACTION_TEMPLATE.format(title=chunk.title, text=chunk.text)
    raw = llm.complete(prompt, system=EXTRACTION_SYSTEM)
    return parse_extraction(chunk.chunk_id, safe_json_parse(raw))


def extract_corpus(llm, chunks: List[Chunk], settings,
                   progress: Optional[Callable[[int, int, Chunk], None]] = None
                   ) -> List[ChunkExtraction]:
    """Run extraction over every chunk, reporting progress if a callback is given."""
    out: List[ChunkExtraction] = []
    total = len(chunks)
    for i, chunk in enumerate(chunks):
        if progress:
            progress(i, total, chunk)
        out.append(extract_from_chunk(llm, chunk, settings))
    return out
