"""E5 embedding modeli: `query:` / `passage:` önekleri ve normalize vektörler.

Model yalnızca yerel önbellekten yüklenir (`local_files_only`). İlk kurulumda
indirmek için: python -m backend.rag.embedding
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from typing import Any, Literal, Protocol, Sequence

import numpy as np

from backend.config import EmbeddingConfig, load_config

logger = logging.getLogger(__name__)

QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "
DOWNLOAD_COMMAND = r".\.venv\Scripts\python -m backend.rag.embedding"

TextKind = Literal["query", "passage"]


class EmbeddingModelMissingError(RuntimeError):
    """Model yerel önbellekte yok ve indirmeye izin verilmiyor."""


class _Encoder(Protocol):
    def encode(self, inputs: Sequence[str], **kwargs: Any) -> np.ndarray: ...


def _prefix(kind: TextKind) -> str:
    return QUERY_PREFIX if kind == "query" else PASSAGE_PREFIX


class Embedder:
    def __init__(self, config: EmbeddingConfig, model: _Encoder | None = None):
        self._config = config
        self._model = model
        self._lock = threading.Lock()
        self.load_seconds: float | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            if self._config.local_files_only:
                # huggingface_hub bu değişkeni içe aktarılırken okur; aksi halde
                # yerel dosyalar varken bile Hub'a sürüm sorgusu atılabiliyor.
                os.environ["HF_HUB_OFFLINE"] = "1"
            # İçe aktarma torch'u yüklediği için yalnızca gerektiğinde yapılır.
            from sentence_transformers import SentenceTransformer

            started = time.perf_counter()
            try:
                self._model = SentenceTransformer(
                    self._config.model,
                    device=self._config.device,
                    local_files_only=self._config.local_files_only,
                )
            except OSError as exc:
                if not self._config.local_files_only:
                    raise
                raise EmbeddingModelMissingError(
                    f"Embedding modeli yerel önbellekte bulunamadı: {self._config.model}. "
                    f"İlk kurulumda internet varken indirin: {DOWNLOAD_COMMAND}"
                ) from exc
            self.load_seconds = time.perf_counter() - started
            logger.info(
                "embedding modeli yüklendi model=%s device=%s yerel=%s sure_s=%.2f",
                self._config.model,
                self._config.device,
                self._config.local_files_only,
                self.load_seconds,
            )

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        self.load()
        assert self._model is not None
        vectors = self._model.encode(
            list(texts),
            batch_size=self._config.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_queries(self, queries: Sequence[str]) -> np.ndarray:
        return self._encode([QUERY_PREFIX + q for q in queries])

    def embed_passages(self, passages: Sequence[str]) -> np.ndarray:
        return self._encode([PASSAGE_PREFIX + p for p in passages])

    def count_tokens(self, text: str, kind: TextKind = "passage") -> int:
        """Modelin göreceği token sayısı: önek ve özel tokenlar dahil, kesme yok.

        E5'in 512 token sınırı bu sayıya uygulanır.
        """
        self.load()
        tokenizer = getattr(self._model, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("Embedding modelinin tokenizer'ı yok; token sayılamıyor")
        encoded = tokenizer(
            _prefix(kind) + text, add_special_tokens=True, truncation=False, verbose=False
        )
        return len(encoded["input_ids"])


def download_model(config: EmbeddingConfig) -> None:
    """Modeli Hugging Face önbelleğine indirir (ilk kurulum, internet gerekir)."""
    from sentence_transformers import SentenceTransformer

    SentenceTransformer(config.model, device=config.device)


if __name__ == "__main__":
    cfg = load_config().embedding
    print(f"İndiriliyor: {cfg.model}")
    download_model(cfg)
    print("Tamam. Model önbellekte; uygulama artık internetsiz yükleyebilir.")
    sys.exit(0)
