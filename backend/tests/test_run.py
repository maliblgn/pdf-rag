import httpx

import run
from backend.rag.llm import OllamaClient


def make_client(config, handler):
    return OllamaClient(config.ollama, transport=httpx.MockTransport(handler))


def test_browser_opens_the_app_on_loopback(config):
    assert run.app_url(config) == f"http://127.0.0.1:{config.server.port}/"


def test_check_ollama_passes_when_model_installed(config):
    tags = {"models": [{"name": config.ollama.model}]}
    with make_client(config, lambda r: httpx.Response(200, json=tags)) as client:
        assert run.check_ollama(client, config.ollama.model) == run.OllamaCheck(None)


def test_missing_model_stops_startup_with_pull_command(config):
    tags = {"models": [{"name": "qwen3:4b"}]}
    with make_client(config, lambda r: httpx.Response(200, json=tags)) as client:
        check = run.check_ollama(client, config.ollama.model)
    assert check.fatal
    assert f"ollama pull {config.ollama.model}" in check.message


def test_unreachable_ollama_warns_but_does_not_stop_startup(config):
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with make_client(config, handler) as client:
        check = run.check_ollama(client, config.ollama.model)
    assert not check.fatal
    assert "bağlanılamadı" in check.message


def test_check_provider_is_fatal_without_key_or_model(config, monkeypatch):
    from backend.rag.llm import OpenAICompatClient

    monkeypatch.delenv(config.openai_compat.api_key_env, raising=False)
    no_key = OpenAICompatClient(config.openai_compat, transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    check = run.check_provider(no_key, config.openai_compat.model)
    assert check.fatal and "tanımlı değil" in check.message

    monkeypatch.setenv(config.openai_compat.api_key_env, "gsk_test_key")
    other = OpenAICompatClient(config.openai_compat, transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"data": [{"id": "baska-model"}]})))
    check = run.check_provider(other, config.openai_compat.model)
    assert check.fatal and "bulunamadı" in check.message
