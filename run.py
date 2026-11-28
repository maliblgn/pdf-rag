"""Tek komutla başlatma: Ollama ve modeli kontrol eder, sunucuyu açar, tarayıcıyı açar.

Model kurulu değilse açılış durur (kurulum komutu gösterilir). Ollama'ya ulaşılamıyorsa
uyarı verilir ve açılış sürer; sağlık ucu durumu gösterir, Ollama sonradan açılabilir.
Model ısıtma uygulama açılırken arka planda yapılır (backend/app/main.py).
"""

from __future__ import annotations

import sys
import threading
import webbrowser
from dataclasses import dataclass

import uvicorn

from backend.config import Config, ConfigError, load_config
from backend.rag.llm import LLMClient, LLMError, make_llm_client


@dataclass(frozen=True)
class OllamaCheck:
    message: str | None
    fatal: bool = False


def check_ollama(client: LLMClient, model: str) -> OllamaCheck:
    try:
        if not client.has_model():
            return OllamaCheck(
                f"Ollama çalışıyor ama '{model}' modeli kurulu değil.\nKurmak için: ollama pull {model}",
                fatal=True,
            )
    except LLMError as exc:
        return OllamaCheck(
            f"{exc}\nUygulama yine açılıyor; soru sormadan önce Ollama'yı başlatın."
        )
    return OllamaCheck(None)


def check_provider(client: LLMClient, model: str) -> OllamaCheck:
    """OpenAI uyumlu sağlayıcı: anahtar ve model yoksa açılış durur."""
    try:
        if not client.has_model():
            return OllamaCheck(f"Model sağlayıcıda bulunamadı: {model}", fatal=True)
    except LLMError as exc:
        return OllamaCheck(str(exc), fatal=True)
    return OllamaCheck(None)


def app_url(config: Config) -> str:
    return f"http://{config.server.host}:{config.server.port}/"


def main() -> int:
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 2

    with make_llm_client(config) as client:
        check = (check_provider(client, config.model_name) if config.llm.provider == "openai_compat"
                 else check_ollama(client, config.ollama.model))
    if check.fatal:
        print(f"HATA: {check.message}", file=sys.stderr)
        return 1
    if check.message:
        print(f"UYARI: {check.message}", file=sys.stderr)

    url = app_url(config)
    print(f"Sunucu başlatılıyor: {url}")
    threading.Timer(3.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(
        "backend.app.main:create_app",
        factory=True,
        host=config.server.host,
        port=config.server.port,
        log_level=config.logging.level.lower(),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
