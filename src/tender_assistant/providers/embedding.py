"""Text -> vector. Ollama for real use, a deterministic fake for tests."""

import hashlib
import math
import re
from typing import Protocol

import httpx

from tender_assistant.config import Settings
from tender_assistant.text import tr_lower

BATCH_SIZE = 16


class EmbeddingError(Exception):
    pass


class EmbeddingProvider(Protocol):
    @property
    def model(self) -> str: ...

    def prepare(self) -> None:
        """Make sure the model is available. May download it."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OllamaEmbedding:
    def __init__(self, url: str, model: str, dimensions: int) -> None:
        self.model = model
        self._dimensions = dimensions
        self._client = httpx.Client(base_url=url, timeout=300)

    def prepare(self) -> None:
        """Download the model on first use; returns at once if it is there."""
        try:
            response = self._client.post(
                "/api/pull", json={"model": self.model, "stream": False}, timeout=None
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise EmbeddingError(f"Ollama modeli hazırlanamadı ({self.model}): {error}") from error

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            try:
                # truncate=False: fail loudly instead of silently cutting a long clause.
                response = self._client.post(
                    "/api/embed", json={"model": self.model, "input": batch, "truncate": False}
                )
                response.raise_for_status()
            except httpx.HTTPStatusError as error:
                raise EmbeddingError(f"Ollama: {error.response.text}") from error
            except httpx.HTTPError as error:
                raise EmbeddingError(f"Ollama'ya ulaşılamadı: {error}") from error
            vectors.extend(response.json()["embeddings"])
        if any(len(vector) != self._dimensions for vector in vectors):
            raise EmbeddingError(
                f"{self.model} {len(vectors[0])} boyutlu vektör döndürdü, "
                f"beklenen {self._dimensions}."
            )
        return vectors


class FakeEmbedding:
    """Hashes word prefixes into a vector. Same text, same vector, no network.

    Texts that share words are close to each other, which is enough to test the
    search code. It says nothing about the quality of the real model.
    """

    model = "fake-hash"

    def __init__(self, dimensions: int) -> None:
        self._dimensions = dimensions

    def prepare(self) -> None:
        pass

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self._dimensions
        for word in re.findall(r"\w+", tr_lower(text)):
            digest = hashlib.sha256(word[:5].encode()).digest()
            vector[int.from_bytes(digest[:4]) % self._dimensions] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    config = settings.embedding
    if config.provider == "fake":
        return FakeEmbedding(config.dimensions)
    return OllamaEmbedding(settings.ollama_url, config.model, config.dimensions)
