"""Konteyner girişi (Hugging Face Spaces): python -m backend.app.serve

Tarayıcı açmaz, Ollama denetlemez (o iş yerelde run.py'nin). Çok kullanıcılı modda gizli bilgiler
(model anahtarı, oturum imza anahtarı) ortamda yoksa açılmaz; değerler hiçbir yere yazılmaz.
Uvicorn erişim logu kapalıdır: istek adresleri (ör. yüklemedeki ?file_name=) loga düşmez.
"""

from __future__ import annotations

import os
import sys

import uvicorn

from backend.config import MIN_SECRET_CHARS, Config, ConfigError, load_config


def missing_secrets(config: Config) -> list[str]:
    missing = []
    if config.llm.provider == "openai_compat" and not os.environ.get(config.openai_compat.api_key_env, "").strip():
        missing.append(config.openai_compat.api_key_env)
    if config.sessions.multi and len(os.environ.get(config.sessions.secret_env, "")) < MIN_SECRET_CHARS:
        missing.append(f"{config.sessions.secret_env} (en az {MIN_SECRET_CHARS} karakter)")
    return missing


def main() -> int:
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 2
    missing = missing_secrets(config)
    if missing:
        print("HATA: ortam değişkeni eksik: " + ", ".join(missing) + ". Spaces'te Settings → Secrets.",
              file=sys.stderr)
        return 2
    uvicorn.run(
        "backend.app.main:create_app",
        factory=True,
        host=config.server.host,
        port=config.server.port,
        log_level=config.logging.level.lower(),
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
