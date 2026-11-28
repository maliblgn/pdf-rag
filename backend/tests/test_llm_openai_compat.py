"""OpenAI uyumlu istemci (Groq): sahte HTTP yanıtlarıyla; gerçek çağrı test_groq_integration.py'de."""

import dataclasses
import json
import logging
import time

import httpx
import pytest

from backend.rag.answer import AnswerService
from backend.rag.ingest import IngestService
from backend.rag.llm import (
    LLMError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUnavailableError,
    OllamaClient,
    OpenAICompatClient,
    make_llm_client,
    parse_wait_seconds,
)
from backend.rag.prompt import ANSWER_SCHEMA
from backend.rag.search import Searcher
from backend.rag.vector_index import VectorIndex
from backend.storage.db import Database
from backend.tests.pdf_factory import Page, make_pdf, prose_lines

FAKE_KEY = "gsk_test_SECRET_value_123"


@pytest.fixture
def compat_config(config, monkeypatch):
    monkeypatch.setenv(config.openai_compat.api_key_env, FAKE_KEY)
    return dataclasses.replace(config, llm=dataclasses.replace(config.llm, provider="openai_compat"))


def sse(*chunks, done=True):
    lines = [f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks]
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def delta(content=None, finish=None, **extra):
    d = {} if content is None else {"content": content}
    d.update(extra)
    return {"choices": [{"index": 0, "delta": d, "finish_reason": finish}]}


USAGE = {"prompt_tokens": 1234, "completion_tokens": 56, "completion_time": 0.5, "total_tokens": 1290}


def answer_stream(text, finish="stop"):
    pieces = [delta(text[i:i + 9]) for i in range(0, len(text), 9)]
    return sse(delta(role="assistant", content=""), *pieces, {**delta(finish=finish), "usage": USAGE})


def make_client(config, handler, sleep=None):
    return OpenAICompatClient(config.openai_compat, transport=httpx.MockTransport(handler),
                              sleep=sleep or (lambda s: None))


def stream_handler(body, captured=None, status=200, headers=None):
    def handler(request):
        if captured is not None:
            captured.append(request)
        return httpx.Response(status, content=body, headers={"content-type": "text/event-stream", **(headers or {})})
    return handler


def test_factory_follows_provider(config, compat_config):
    with make_llm_client(config) as client:
        assert isinstance(client, OllamaClient)
    with make_llm_client(compat_config) as client:
        assert isinstance(client, OpenAICompatClient)


def test_request_body_uses_strict_schema_temperature_and_reasoning_off(compat_config):
    captured = []
    compat_config = dataclasses.replace(compat_config, openai_compat=dataclasses.replace(
        compat_config.openai_compat, response_format="json_schema"))
    with make_client(compat_config, stream_handler(answer_stream("{}"), captured)) as client:
        list(client.chat_stream([{"role": "user", "content": "Soru"}], ANSWER_SCHEMA))

    request = captured[0]
    body = json.loads(request.content)
    c = compat_config.openai_compat
    assert request.url == f"{c.base_url}/chat/completions"
    assert request.headers["authorization"] == f"Bearer {FAKE_KEY}"
    assert body["model"] == c.model and body["stream"] is True
    assert body["temperature"] == 0.0 and body["max_completion_tokens"] == 700
    assert body["reasoning_effort"] == "none" and body["reasoning_format"] == "hidden"
    fmt = body["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    schema = fmt["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert schema["required"] == ANSWER_SCHEMA["required"]
    assert "additionalProperties" not in ANSWER_SCHEMA


def test_json_object_mode_and_empty_reasoning_settings_are_not_sent(compat_config):
    c = dataclasses.replace(compat_config.openai_compat, response_format="json_object",
                            reasoning_effort="", reasoning_format="")
    client = OpenAICompatClient(c, transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    body = client.build_chat_payload([], ANSWER_SCHEMA)
    assert body["response_format"] == {"type": "json_object"}
    assert "reasoning_effort" not in body and "reasoning_format" not in body
    assert "response_format" not in client.build_chat_payload([], None)


def test_stream_is_converted_to_ollama_lines_and_reasoning_is_dropped(compat_config):
    body = sse(
        delta(role="assistant", content=""),
        delta(reasoning="düşünüyorum, K2 belki"),
        delta('{"durum": "cevaplandi", '),
        {"x_groq": {"id": "req_1"}},
        delta(reasoning_content="gizli düşünce"),
        delta('"cevap": "Temmuz", "kaynak_kimlikleri": ["K1"]}'),
        {**delta(finish="stop"), "x_groq": {"usage": USAGE}},
    )
    with make_client(compat_config, stream_handler(body)) as client:
        lines = list(client.chat_stream([{"role": "user", "content": "Soru"}], ANSWER_SCHEMA))

    content = "".join(line["message"]["content"] for line in lines)
    assert json.loads(content)["cevap"] == "Temmuz"
    assert "düşün" not in content
    assert all(not line["done"] for line in lines[:-1])
    final = lines[-1]
    assert final["done"] is True and final["done_reason"] == "stop"
    assert (final["prompt_eval_count"], final["eval_count"], final["eval_duration"]) == (1234, 56, 500_000_000)


def test_length_finish_reason_is_reported(compat_config):
    with make_client(compat_config, stream_handler(answer_stream('{"durum": "cevap', finish="length"))) as client:
        final = list(client.chat_stream([], ANSWER_SCHEMA))[-1]
    assert final["done_reason"] == "length"


def test_error_chunk_in_stream_raises(compat_config):
    body = sse(delta("{"), {"error": {"message": "internal failure"}}, done=False)
    with make_client(compat_config, stream_handler(body)) as client:
        with pytest.raises(LLMError, match="internal failure"):
            list(client.chat_stream([], ANSWER_SCHEMA))


def test_429_waits_retry_after_and_retries(compat_config):
    calls, waits = [], []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": {"message": "rate limit"}}, headers={"retry-after": "7"})
        return httpx.Response(200, content=answer_stream('{"a": 1}'))

    with make_client(compat_config, handler, sleep=waits.append) as client:
        lines = list(client.chat_stream([], ANSWER_SCHEMA))
    assert len(calls) == 2 and waits == [7.0]
    assert lines[-1]["done"]


def test_429_uses_groq_reset_header_without_retry_after(compat_config):
    waits = []
    responses = [httpx.Response(429, headers={"x-ratelimit-reset-tokens": "1m2.5s"}),
                 httpx.Response(200, content=answer_stream("{}"))]
    c = dataclasses.replace(compat_config.openai_compat, retry_max_wait_seconds=120)
    client = OpenAICompatClient(c, transport=httpx.MockTransport(lambda r: responses.pop(0)), sleep=waits.append)
    list(client.chat_stream([], ANSWER_SCHEMA))
    assert waits == [62.5]


def test_long_wait_is_quota_error_without_sleeping(compat_config):
    waits = []
    handler = stream_handler(b"", status=429, headers={"retry-after": "3600"})
    with make_client(compat_config, handler, sleep=waits.append) as client:
        with pytest.raises(LLMRateLimitError, match="kota"):
            list(client.chat_stream([], ANSWER_SCHEMA))
    assert waits == []


def test_retries_are_bounded(compat_config):
    calls, waits = [], []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, headers={"retry-after": "1"})

    with make_client(compat_config, handler, sleep=waits.append) as client:
        with pytest.raises(LLMRateLimitError):
            list(client.chat_stream([], ANSWER_SCHEMA))
    assert len(calls) == compat_config.openai_compat.max_retries + 1 and len(waits) == 3


def test_wait_past_deadline_is_not_attempted(compat_config):
    waits = []
    handler = stream_handler(b"", status=429, headers={"retry-after": "20"})
    with make_client(compat_config, handler, sleep=waits.append) as client:
        with pytest.raises(LLMRateLimitError):
            list(client.chat_stream([], ANSWER_SCHEMA, deadline=time.monotonic() + 5))
    assert waits == []


def test_expired_deadline_during_stream_is_timeout(compat_config):
    with make_client(compat_config, stream_handler(answer_stream('{"durum": 1}'))) as client:
        with pytest.raises(LLMTimeoutError):
            list(client.chat_stream([], ANSWER_SCHEMA, deadline=time.monotonic() - 1))


def test_http_errors_are_mapped(compat_config):
    with make_client(compat_config, stream_handler(b'{"error": "bad"}', status=400)) as client:
        with pytest.raises(LLMError, match="HTTP 400"):
            list(client.chat_stream([], ANSWER_SCHEMA))

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    with make_client(compat_config, refuse) as client:
        with pytest.raises(LLMUnavailableError, match="bağlanılamadı"):
            list(client.chat_stream([], ANSWER_SCHEMA))


def test_missing_key_is_reported_without_request(config, monkeypatch):
    monkeypatch.delenv(config.openai_compat.api_key_env, raising=False)
    calls = []
    client = make_client(config, lambda r: calls.append(r) or httpx.Response(200))
    with pytest.raises(LLMError, match="GROQ_API_KEY ortam değişkeni tanımlı değil"):
        list(client.chat_stream([], ANSWER_SCHEMA))
    with pytest.raises(LLMError, match="tanımlı değil"):
        client.list_models()
    assert calls == []


def test_key_never_appears_in_errors_or_logs(compat_config, caplog):
    caplog.set_level(logging.DEBUG)
    errors = []
    for status in (401, 403, 429, 500):
        handler = stream_handler(b'{"error": {"message": "nope"}}', status=status, headers={"retry-after": "999"})
        with make_client(compat_config, handler) as client:
            try:
                list(client.chat_stream([], ANSWER_SCHEMA))
            except LLMError as exc:
                errors.append(str(exc))
            try:
                client.list_models()
            except LLMError as exc:
                errors.append(str(exc))
    with make_client(compat_config, stream_handler(answer_stream("{}"))) as client:
        list(client.chat_stream([], ANSWER_SCHEMA))

    assert len(errors) == 8
    assert any("anahtarı reddetti" in e for e in errors)
    assert all(FAKE_KEY not in e for e in errors)
    assert FAKE_KEY not in caplog.text and "Bearer" not in caplog.text


def test_list_models_and_has_model(compat_config):
    model = compat_config.openai_compat.model

    def handler(request):
        assert request.url.path.endswith("/models")
        return httpx.Response(200, json={"data": [{"id": "z-model"}, {"id": model}]})

    with make_client(compat_config, handler) as client:
        assert client.list_models() == sorted(["z-model", model])
        assert client.has_model()
        assert client.warmup() == 0.0


@pytest.mark.parametrize("value, seconds", [("7", 7.0), ("0.5", 0.5), ("1m26.4s", 86.4), ("450ms", 0.45),
                                            ("2h", 7200.0), ("", None), (None, None), ("soon", None)])
def test_parse_wait_seconds(value, seconds):
    assert parse_wait_seconds(value) == seconds


BUDGET_TEXT = ("Kurumsal mali durum ve beklentiler raporu temmuz ayi sonuna kadar hazirlanmalidir "
               "rapor butce giderleri gelirleri ve finansman bilgilerini icerir ").split()


@pytest.fixture
def answer_setup(tmp_path, compat_config, hashing_embedder, fake_tokens):
    def build(handler):
        db = Database(compat_config.paths.db_path)
        index = VectorIndex()
        ingest = IngestService(compat_config, db, hashing_embedder, index)
        pages = [Page(prose_lines(50, 120, BUDGET_TEXT * 2, per_line=10))]
        document, _ = ingest.register(make_pdf(tmp_path / "butce.pdf", pages), "butce.pdf")
        ingest.process(document.id)
        llm = make_client(compat_config, handler)
        searcher = Searcher(compat_config.search, db, index, hashing_embedder)
        return AnswerService(compat_config, db, searcher, llm, fake_tokens)
    return build


def test_full_answer_flow_with_provider_stream(answer_setup):
    reply = json.dumps({"durum": "cevaplandi", "cevap": "Temmuz ayı sonuna kadar.",
                        "kaynak_kimlikleri": ["K1", "K9"]}, ensure_ascii=False)
    service = answer_setup(stream_handler(answer_stream(reply)))

    events = list(service.ask_events("Rapor ne zamana kadar hazırlanmalı?"))
    kinds = [e["tip"] for e in events]
    assert kinds[0] == "baslangic" and "durum" in kinds and kinds[-1] == "son"
    assert "".join(e["metin"] for e in events if e["tip"] == "parca") == "Temmuz ayı sonuna kadar."
    result = events[-1]["sonuc"]
    assert result.durum == "cevaplandi" and result.basarili
    assert [s["kimlik"] for s in result.kaynaklar] == ["K1"]
    assert result.tokenler["ollama_istem"] == 1234 and result.tokenler["cevap"] == 56


def test_truncated_provider_output_is_model_error(answer_setup):
    service = answer_setup(stream_handler(answer_stream('{"durum": "cevaplandi", "cevap": "Tem', finish="length")))
    result = service.ask("Rapor ne zamana kadar hazırlanmalı?")
    assert result.durum == "model_hatasi" and "num_predict" in result.hata


def test_provider_quota_error_is_shown_as_quota_status(answer_setup):
    service = answer_setup(stream_handler(b"", status=429, headers={"retry-after": "3600"}))
    result = service.ask("Rapor ne zamana kadar hazırlanmalı?")
    assert result.durum == "kota_doldu" and "kota" in result.hata
    assert result.cevap == "Sitenin bugünkü model kotası doldu. Yarın yeniden dene."
