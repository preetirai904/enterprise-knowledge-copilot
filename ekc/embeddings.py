"""Dense embeddings (BGE through fastembed, with an offline fallback) and BM25-style sparse vectors."""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from collections import Counter

from llama_index.core.embeddings import BaseEmbedding
from pydantic import PrivateAttr

log = logging.getLogger(__name__)

STOP = set("a an and are as at be by can do does for from how i in is it many may me much my of on or our per "
           "the to was we what when where which who will with you your there have has give show tell about "
           "this that any all if need get".split())


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in STOP]


def _bucket(term: str, size: int) -> int:
    return int.from_bytes(hashlib.md5(term.encode()).digest()[:4], "little") % size


class HashingEmbedding(BaseEmbedding):
    """Deterministic, download-free fallback. Lexical only, so it is weaker than a real model."""

    dim: int = 384

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        words = tokens(text)
        grams = [f"#{w[i:i + 4]}" for w in words for i in range(max(1, len(w) - 3))]
        for term, count in Counter(words + grams).items():
            vec[_bucket(term, self.dim)] += 1 + math.log(count)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed(text)

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)


class FastEmbedding(BaseEmbedding):
    _model = PrivateAttr()

    def __init__(self, name: str = "BAAI/bge-small-en-v1.5", **kwargs):
        super().__init__(model_name=name, **kwargs)
        from fastembed import TextEmbedding

        self._model = TextEmbedding(name)

    def _get_text_embedding(self, text: str) -> list[float]:
        return list(self._model.embed([text]))[0].tolist()

    def _get_query_embedding(self, query: str) -> list[float]:
        return list(self._model.query_embed([query]))[0].tolist()

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)


def get_embedding() -> tuple[BaseEmbedding, str]:
    """EKC_EMBEDDINGS = auto (default) | bge | hashing."""
    choice = os.getenv("EKC_EMBEDDINGS", "auto")
    if choice != "hashing":
        try:
            return FastEmbedding(), "BAAI/bge-small-en-v1.5"
        except Exception as exc:  # no network or no model cache
            if choice == "bge":
                raise
            log.warning("BGE model unavailable, using hashing fallback: %s", exc)
    return HashingEmbedding(), "hashing fallback (lexical)"


def sparse_vectors(texts: list[str]) -> tuple[list[list[int]], list[list[float]]]:
    """Term-frequency part of BM25. Qdrant applies IDF on the server side."""
    indices, values = [], []
    for text in texts:
        weights: dict[int, float] = {}
        for term, tf in Counter(tokens(text)).items():
            key = _bucket(term, 2**31)
            weights[key] = weights.get(key, 0.0) + tf * 2.2 / (tf + 1.2)
        indices.append(list(weights))
        values.append(list(weights.values()))
    return indices, values
