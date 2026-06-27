"""Pluggable text-embedding backends.

Three backends, one interface (``fit`` then ``encode`` -> L2-normalised
vectors so cosine similarity is a dot product):

* ``tfidf``                 -- scikit-learn, lightweight, the deploy default.
* ``sentence-transformers`` -- best semantic quality, downloads MiniLM (local).
* ``hashing``               -- pure numpy, no deps, deterministic; used by the
                               offline tests so they need no network or model.
"""
from __future__ import annotations

import hashlib
import re
from typing import List, Sequence

import numpy as np

_TOKEN = re.compile(r"[A-Za-z0-9]+")


def _l2_normalise(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class Embedder:
    """Base interface."""

    name = "embedder"
    dim = 0

    def fit(self, texts: Sequence[str]) -> "Embedder":
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError


class HashingEmbedder(Embedder):
    """Deterministic hashing bag-of-words. No training, no dependencies."""

    def __init__(self, dim: int = 256):
        self.name = "hashing"
        self.dim = dim

    @staticmethod
    def _hash(token: str) -> int:
        return int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in _TOKEN.findall((text or "").lower()):
                h = self._hash(tok)
                idx = h % self.dim
                sign = 1.0 if (h >> 8) & 1 else -1.0
                out[i, idx] += sign
        return _l2_normalise(out)


class TfidfEmbedder(Embedder):
    """scikit-learn TF-IDF over word 1-2 grams. Must be ``fit`` before ``encode``."""

    def __init__(self):
        self.name = "tfidf"
        self._vec = None

    def fit(self, texts: Sequence[str]) -> "TfidfEmbedder":
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(
            lowercase=True, stop_words="english", ngram_range=(1, 2),
            min_df=1, norm="l2",
        )
        self._vec.fit(list(texts))
        self.dim = len(self._vec.vocabulary_)
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._vec is None:
            raise RuntimeError("TfidfEmbedder.encode called before fit().")
        mat = self._vec.transform(list(texts)).astype(np.float32).toarray()
        return _l2_normalise(mat)


class SentenceTransformerEmbedder(Embedder):
    """all-MiniLM-L6-v2 style embeddings. Downloads the model on first use."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.name = f"st:{model_name}"
        self.model_name = model_name
        from sentence_transformers import SentenceTransformer  # lazy

        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_sentence_embedding_dimension()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs = self._model.encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32)


def get_embedder(settings) -> Embedder:
    backend = (settings.embeddings or "tfidf").lower()
    if backend in ("hashing", "hash"):
        return HashingEmbedder(dim=settings.hashing_dim)
    if backend in ("tfidf", "sklearn"):
        return TfidfEmbedder()
    if backend in ("sentence-transformers", "st", "minilm"):
        return SentenceTransformerEmbedder(settings.st_model)
    raise ValueError(f"Unknown embeddings backend: {settings.embeddings!r}")
