"""Gerçek Ollama sunucusu ve kurulu model gerektirir: pytest -m integration"""

import pytest

from backend.rag.llm import OllamaClient

pytestmark = pytest.mark.integration


def test_model_is_installed(real_config):
    with OllamaClient(real_config.ollama) as client:
        assert client.has_model(), f"ollama pull {real_config.ollama.model}"


def test_chat_without_thinking(real_config):
    with OllamaClient(real_config.ollama) as client:
        result = client.chat(
            [{"role": "user", "content": "Türkiye'nin başkenti neresidir? Tek kelimeyle cevap ver."}]
        )

    assert result.thinking is None
    assert "<think>" not in result.content
    assert "Ankara" in result.content
    assert result.eval_count > 0
