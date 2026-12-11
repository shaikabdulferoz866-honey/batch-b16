from __future__ import annotations

import hashlib
import logging
import math
import re
from functools import lru_cache
from typing import Iterable

import numpy as np

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class EmbeddingService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._model = None
        self._model_failed = False

    @property
    def dim(self) -> int:
        return int(self.settings.embedding_dim)

    def _load_sentence_transformer(self):
        if self._model is not None or self._model_failed:
            return self._model
        if self.settings.embedding_provider == "hash":
            self._model_failed = True
            return None
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.settings.embedding_model)
            logger.info("Loaded embedding model %s", self.settings.embedding_model)
        except Exception as exc:  # pragma: no cover - depends on optional deps/network
            logger.warning("Sentence-BERT unavailable, using hash embeddings: %s", exc)
            self._model_failed = True
            self._model = None
        return self._model

    def embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        values = [t if t else " " for t in texts]
        if not values:
            return []
        model = self._load_sentence_transformer()
        if model is not None and self.settings.embedding_provider != "hash":
            try:
                arr = model.encode(values, convert_to_numpy=True, normalize_embeddings=True)
                return np.asarray(arr, dtype=np.float32).tolist()
            except Exception as exc:  # pragma: no cover
                logger.warning("Sentence-BERT encoding failed, using hash embeddings: %s", exc)
                self._model_failed = True
                self._model = None
        return self._hash_embed(values)

    def embed_text(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def _hash_embed(self, texts: list[str]) -> list[list[float]]:
        dim = self.dim
        output = np.zeros((len(texts), dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = _TOKEN_RE.findall((text or "").lower())
            if not tokens:
                tokens = ["empty"]
            for token in tokens:
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                output[row, idx] += sign
            # add bigram signal for slightly better phrase sensitivity
            for left, right in zip(tokens, tokens[1:]):
                token = f"{left}_{right}"
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % dim
                output[row, idx] += 0.35
        norms = np.linalg.norm(output, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        output = output / norms
        return output.tolist()

    @staticmethod
    def cosine(a: list[float] | np.ndarray | None, b: list[float] | np.ndarray | None) -> float:
        if a is None or b is None:
            return 0.0
        av = np.asarray(a, dtype=np.float32)
        bv = np.asarray(b, dtype=np.float32)
        if av.shape != bv.shape or av.size == 0:
            return 0.0
        denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
        if denom == 0:
            return 0.0
        return float(np.dot(av, bv) / denom)


@lru_cache
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()
