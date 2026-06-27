"""Corpus loading, text chunking and name normalisation helpers."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import List


@dataclass
class Document:
    doc_id: str
    title: str
    text: str


@dataclass
class Chunk:
    chunk_id: str          # e.g. "03_mars_exploration::2"
    doc_id: str
    title: str
    index: int
    text: str

    def short(self, n: int = 220) -> str:
        t = " ".join(self.text.split())
        return t if len(t) <= n else t[:n].rstrip() + "..."


# --------------------------------------------------------------------------
# Corpus loading
# --------------------------------------------------------------------------
def load_corpus(corpus_dir: str) -> List[Document]:
    """Load every .txt file in a directory as a Document, sorted by name."""
    docs: List[Document] = []
    if not os.path.isdir(corpus_dir):
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")
    for name in sorted(os.listdir(corpus_dir)):
        if not name.lower().endswith(".txt"):
            continue
        path = os.path.join(corpus_dir, name)
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read().strip()
        if not text:
            continue
        doc_id = os.path.splitext(name)[0]
        title = _title_from_text(text, doc_id)
        docs.append(Document(doc_id=doc_id, title=title, text=text))
    return docs


def _title_from_text(text: str, fallback: str) -> str:
    first = text.splitlines()[0].strip()
    if 0 < len(first) <= 90:
        return first
    return fallback.replace("_", " ").title()


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------
def chunk_documents(docs: List[Document], size: int, overlap: int) -> List[Chunk]:
    chunks: List[Chunk] = []
    for doc in docs:
        for i, body in enumerate(_split_text(doc.text, size, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::{i}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    index=i,
                    text=body,
                )
            )
    return chunks


def _split_text(text: str, size: int, overlap: int) -> List[str]:
    """Split on paragraph boundaries, packing paragraphs up to ``size`` chars.

    Falls back to a hard character window for paragraphs longer than ``size``.
    A small ``overlap`` tail from the previous chunk is prepended to preserve
    context across boundaries.
    """
    size = max(size, 200)
    overlap = max(0, min(overlap, size // 2))
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    chunks: List[str] = []
    current = ""
    for para in paras:
        if len(para) > size:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(_window(para, size, overlap))
            continue
        if current and len(current) + len(para) + 1 > size:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap else ""
            current = (tail + "\n" + para).strip()
        else:
            current = (current + "\n" + para).strip() if current else para
    if current.strip():
        chunks.append(current.strip())
    return chunks


def _window(text: str, size: int, overlap: int) -> List[str]:
    step = max(1, size - overlap)
    out = []
    for start in range(0, len(text), step):
        piece = text[start:start + size].strip()
        if piece:
            out.append(piece)
        if start + size >= len(text):
            break
    return out


# --------------------------------------------------------------------------
# Entity-name normalisation (used when merging extracted entities)
# --------------------------------------------------------------------------
_WS = re.compile(r"\s+")
_ARTICLES = re.compile(r"^(the|a|an)\s+", re.IGNORECASE)


def normalize_name(name: str) -> str:
    """Canonical key for an entity name: lower-cased, de-articled, squashed."""
    if not name:
        return ""
    s = _WS.sub(" ", str(name)).strip()
    s = _ARTICLES.sub("", s)
    s = s.rstrip(".,;:")
    return s.lower()


def display_name(name: str) -> str:
    return _WS.sub(" ", str(name)).strip().rstrip(".,;:")
