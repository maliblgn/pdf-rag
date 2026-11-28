import json

import httpx
import pytest

from backend.rag.llm import LLMError, LLMTimeoutError, OllamaClient, OllamaUnavailableError

CHAT_RESPONSE = {
    "model": "qwen3.5:4b-q4_K_M",
    "message": {"role": "assistant", "content": "Merhaba"},
    "done": True,
    "done_reason": "stop",
    "total_duration": 2_000_000_000,
    "load_duration": 500_000_000,
    "prompt_eval_count": 12,
    "eval_count": 40,
    "eval_duration": 1_000_000_000,
}


def make_client(config, handler):
    return OllamaClient(config.ollama, transport=httpx.MockTransport(handler))


def test_chat_sends_think_false_at_top_level_and_explicit_num_ctx(config):
    captured = {}

    def handler(request):
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=CHAT_RESPONSE)

    with make_client(config, handler) as client:
        client.chat([{"role": "user", "content": "Selam"}])

    body = captured["body"]
    assert captured["path"] == "/api/chat"
    assert body["think"] is False
    assert "think" not in body["options"]
    assert body["options"]["num_ctx"] == 4096
    assert body["options"]["num_predict"] == 700
    assert body["options"]["num_gpu"] == 30
    assert body["options"]["temperature"] == 0.0
    assert body["options"]["presence_penalty"] == 0.0
    assert body["model"] == "qwen3.5:4b-q4_K_M"
    assert body["stream"] is False
    assert "format" not in body


def test_chat_passes_format_when_given(config):
    captured = {}
    schema = {"type": "object", "properties": {"durum": {"type": "string"}}}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=CHAT_RESPONSE)

    with make_client(config, handler) as client:
        client.chat([{"role": "user", "content": "x"}], format=schema)

    assert captured["body"]["format"] == schema


def test_chat_parses_content_and_metrics(config):
    with make_client(config, lambda r: httpx.Response(200, json=CHAT_RESPONSE)) as client:
        result = client.chat([{"role": "user", "content": "Selam"}])

    assert result.content == "Merhaba"
    assert result.thinking is None
    assert result.eval_count == 40
    assert result.prompt_eval_count == 12
    assert result.tokens_per_second == pytest.approx(40.0)


def test_chat_exposes_thinking_if_model_returns_it(config):
    response = {**CHAT_RESPONSE, "message": {"role": "assistant", "content": "x", "thinking": "..."}}
    with make_client(config, lambda r: httpx.Response(200, json=response)) as client:
        assert client.chat([{"role": "user", "content": "x"}]).thinking == "..."


def test_connection_refused_maps_to_unavailable(config):
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with make_client(config, handler) as client:
        with pytest.raises(OllamaUnavailableError, match="bağlanılamadı"):
            client.chat([{"role": "user", "content": "x"}])


def test_read_timeout_maps_to_timeout_error(config):
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    with make_client(config, handler) as client:
        with pytest.raises(LLMTimeoutError):
            client.chat([{"role": "user", "content": "x"}])


def test_http_error_status_maps_to_llm_error(config):
    handler = lambda r: httpx.Response(404, json={"error": "model not found"})
    with make_client(config, handler) as client:
        with pytest.raises(LLMError, match="HTTP 404.*model not found"):
            client.chat([{"role": "user", "content": "x"}])


def test_has_model_checks_exact_tag(config):
    tags = {"models": [{"name": "qwen3:4b"}, {"name": "qwen3.5:4b-q4_K_M"}]}
    with make_client(config, lambda r: httpx.Response(200, json=tags)) as client:
        assert client.has_model()

    tags = {"models": [{"name": "qwen3:4b-instruct-2507-q4_K_M"}]}
    with make_client(config, lambda r: httpx.Response(200, json=tags)) as client:
        assert not client.has_model()


def ndjson(*objects):
    return "\n".join(json.dumps(o) for o in objects).encode()


def test_chat_stream_yields_lines_with_stream_true(config):
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, content=ndjson(
            {"message": {"content": '{"a"'}, "done": False},
            {"message": {"content": ": 1}"}, "done": True, "eval_count": 3}))

    with make_client(config, handler) as client:
        parts = list(client.chat_stream([{"role": "user", "content": "x"}], format={"type": "object"}))
    assert captured["body"]["stream"] is True and captured["body"]["think"] is False
    assert captured["body"]["format"] == {"type": "object"}
    assert "".join(p["message"]["content"] for p in parts) == '{"a": 1}'
    assert parts[-1]["done"]


def test_chat_stream_error_line_and_deadline(config):
    handler = lambda r: httpx.Response(200, content=ndjson({"error": "model yüklenemedi"}))
    with make_client(config, handler) as client:
        with pytest.raises(LLMError, match="model yüklenemedi"):
            list(client.chat_stream([{"role": "user", "content": "x"}]))

    handler = lambda r: httpx.Response(200, content=ndjson({"message": {"content": "a"}, "done": False}))
    with make_client(config, handler) as client:
        with pytest.raises(LLMTimeoutError):
            list(client.chat_stream([{"role": "user", "content": "x"}], deadline=0))


def test_chat_stream_unreachable_server(config):
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with make_client(config, handler) as client:
        with pytest.raises(OllamaUnavailableError):
            list(client.chat_stream([{"role": "user", "content": "x"}]))


def test_warmup_posts_empty_generate_with_answer_options(config):
    captured = {}

    def handler(request):
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"done": True})

    with make_client(config, handler) as client:
        assert client.warmup() >= 0
    assert captured["path"] == "/api/generate"
    assert "prompt" not in captured["body"]
    assert captured["body"]["options"] == {"num_ctx": 4096, "num_gpu": 30}
