"""Qwen tokenizer'ı ile token sayımı (bütçe hesabı için).

Ollama tokenize ucu sunmadığı için tokenizer dosyaları ilk kurulumda Hugging Face'ten bir
kez indirilir (yalnızca tokenizer, model ağırlıkları değil) ve sonra önbellekten yüklenir.
İndirmek için: python -m backend.rag.qwen_tokens
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Any

from backend.config import AnswerConfig, load_config

TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json"]
DOWNLOAD_COMMAND = r".\.venv\Scripts\python -m backend.rag.qwen_tokens"


class TokenizerMissingError(RuntimeError):
    """Qwen tokenizer yerel önbellekte yok."""


class QwenTokenCounter:
    def __init__(self, config: AnswerConfig, tokenizer: Any | None = None):
        self._repo = config.tokenizer_repo
        self._tokenizer = tokenizer
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._tokenizer is not None

    def load(self) -> None:
        with self._lock:
            if self._tokenizer is not None:
                return
            os.environ["HF_HUB_OFFLINE"] = "1"
            from transformers import AutoTokenizer

            try:
                self._tokenizer = AutoTokenizer.from_pretrained(self._repo, local_files_only=True)
            except OSError as exc:
                raise TokenizerMissingError(
                    f"Qwen tokenizer önbellekte yok: {self._repo}. İlk kurulumda indirin: {DOWNLOAD_COMMAND}"
                ) from exc

    def count(self, text: str) -> int:
        self.load()
        return len(self._tokenizer.encode(text, add_special_tokens=False))

    def count_messages(self, messages: list[dict[str, str]]) -> int:
        """Sohbet şablonu (rol işaretleri dahil) uygulanmış istemin token sayısı."""
        self.load()
        try:
            ids = self._tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
        except Exception:
            # Şablon yoksa rol başına küçük bir ek yükle yaklaşık hesap.
            return sum(self.count(m["content"]) + 4 for m in messages) + 3
        # Yeni transformers sürümleri dict değil BatchEncoding döndürür.
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return len(ids)


def download_tokenizer(config: AnswerConfig) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(config.tokenizer_repo, allow_patterns=TOKENIZER_FILES)


if __name__ == "__main__":
    cfg = load_config().answer
    print(f"İndiriliyor (yalnızca tokenizer): {cfg.tokenizer_repo}")
    print(download_tokenizer(cfg))
    sys.exit(0)
