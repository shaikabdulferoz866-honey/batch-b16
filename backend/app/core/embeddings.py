from __future__ import annotations

import hashlib
import logging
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
        self._model_info: tuple[str, object] | None = None
        self._model_loaded = False

    @property
    def dim(self) -> int:
        return int(self.settings.embedding_dim)

    def _provider_order(self) -> list[str]:
        provider = (self.settings.embedding_provider or "auto").lower()
        if provider == "hash":
            return []
        if provider in {"sentence", "fastembed"}:
            return [provider]
        return ["sentence", "fastembed"]

    def _load_sentence_transformer(self):
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.settings.embedding_model)
            logger.info("Loaded Sentence-BERT model %s", self.settings.embedding_model)
            return model
        except Exception as exc:  # pragma: no cover - depends on optional deps/network
            logger.warning("Sentence-BERT unavailable: %s", exc)
            return None

    def _load_fastembed(self):
        try:
            from fastembed import TextEmbedding

            model = TextEmbedding(model_name=self.settings.fastembed_model)
            logger.info("Loaded FastEmbed model %s", self.settings.fastembed_model)
            return model
        except Exception as exc:  # pragma: no cover - depends on optional deps/network
            logger.warning("FastEmbed unavailable: %s", exc)
            return None

    def _get_model(self) -> tuple[str, object] | None:
        if self._model_loaded:
            return self._model_info
        self._model_loaded = True
        for provider in self._provider_order():
            if provider == "sentence":
                model = self._load_sentence_transformer()
            elif provider == "fastembed":
                model = self._load_fastembed()
            else:
                model = None
            if model is not None:
                self._model_info = (provider, model)
                return self._model_info
        return None

    @staticmethod
    def _normalize(arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        values = [t if t else " " for t in texts]
        if not values:
            return []
        model_info = self._get_model()
        if model_info is not None:
            provider, model = model_info
            try:
                if provider == "sentence":
                    arr = model.encode(values, convert_to_numpy=True, normalize_embeddings=False)
                    return self._normalize(arr).tolist()
                if provider == "fastembed":
                    arr = np.asarray(list(model.embed(values)), dtype=np.float32)
                    return self._normalize(arr).tolist()
            except Exception as exc:  # pragma: no cover
                logger.warning("%s embedding failed, using hash embeddings: %s", provider, exc)
                self._model_info = None
                self._model_loaded = True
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
