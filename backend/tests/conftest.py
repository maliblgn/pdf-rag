from __future__ import annotations

from pathlib import Path
from typing import Callable

import pytest

from backend.config import DEFAULT_CONFIG_PATH, Config, load_config


@pytest.fixture
def config_text() -> str:
    return DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")


@pytest.fixture
def write_config(tmp_path: Path, config_text: str) -> Callable[..., Path]:
    """Gerçek config.toml'u geçici klasöre kopyalar; isteğe bağlı metin değişikliği uygular."""

    def _write(replace: dict[str, str] | None = None) -> Path:
        text = config_text
        for old, new in (replace or {}).items():
            assert old in text, f"config.toml içinde bulunamadı: {old}"
            text = text.replace(old, new)
        path = tmp_path / "config.toml"
        path.write_text(text, encoding="utf-8")
        return path

    return _write


@pytest.fixture
def config(write_config: Callable[..., Path]) -> Config:
    return load_config(write_config())


@pytest.fixture(scope="session")
def real_config() -> Config:
    return load_config()


class HashingEncoder:
    """Embedding modeli yerine: kök kelimelerden karma (hash) tabanlı, normalize vektör.

    Ortak kelimesi çok olan metinler benzer vektör alır; aramanın uçtan uca sınanması için yeterli.
    """

    dim = 64

    class _Tokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": [0] + [1] * len(text.split()) + [2]}

    def __init__(self):
        self.tokenizer = self._Tokenizer()

    def encode(self, inputs, **kwargs):
        import zlib

        import numpy as np

        from backend.rag.turkish import normalize_tokens

        out = np.zeros((len(inputs), self.dim), dtype=np.float32)
        for row, text in enumerate(inputs):
            body = text.split(":", 1)[1] if ":" in text[:9] else text
            for token in normalize_tokens(body):
                out[row, zlib.crc32(token.encode()) % self.dim] += 1.0
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


@pytest.fixture
def hashing_embedder(config):
    from backend.rag.embedding import Embedder

    return Embedder(config.embedding, model=HashingEncoder())


class FakeQwenTokenizer:
    """Qwen tokenizer yerine: kelime sayısı; sohbet şablonu için mesaj başına +4, sonda +3."""

    def encode(self, text, add_special_tokens=False):
        return [0] * len(text.split())

    def apply_chat_template(self, messages, **kwargs):
        from collections import UserDict

        n = sum(len(m["content"].split()) + 4 for m in messages) + 3
        # Gerçek transformers'ın döndürdüğü BatchEncoding gibi sözlük benzeri bir nesne.
        return UserDict({"input_ids": [0] * n, "attention_mask": [1] * n})


@pytest.fixture
def fake_tokens(config):
    from backend.rag.qwen_tokens import QwenTokenCounter

    return QwenTokenCounter(config.answer, tokenizer=FakeQwenTokenizer())
