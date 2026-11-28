"""Gerçek OpenAI uyumlu sağlayıcı (Groq) çağrısı; anahtar .env'de olmalı: pytest -m integration -k groq

Kotadan birkaç yüz token harcar.
"""

import json
import os

import pytest

from backend.rag.llm import OpenAICompatClient
from backend.rag.prompt import ANSWER_SCHEMA, MODEL_STATUSES, SYSTEM_PROMPT

pytestmark = pytest.mark.integration


@pytest.fixture
def groq(real_config):
    c = real_config.openai_compat
    if not os.environ.get(c.api_key_env):
        pytest.skip(f"{c.api_key_env} tanımlı değil")
    with OpenAICompatClient(c) as client:
        yield client


def test_groq_model_is_available(groq):
    assert groq.has_model()


def test_groq_streams_schema_answer_without_reasoning(groq):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "<kaynaklar>\n[K1] Rapor temmuz sonuna kadar hazırlanır.\n</kaynaklar>\n\n"
                                    "Soru: Rapor ne zamana kadar hazırlanır?"},
    ]
    lines = list(groq.chat_stream(messages, ANSWER_SCHEMA))
    content = "".join(line["message"]["content"] for line in lines)
    data = json.loads(content)
    assert data["durum"] in MODEL_STATUSES and "temmuz" in data["cevap"].lower()
    assert "<think>" not in content
    final = lines[-1]
    assert final["done"] and final["done_reason"] == "stop"
    assert final["prompt_eval_count"] > 0 and final["eval_count"] > 0
