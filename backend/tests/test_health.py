import logging

import httpx
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.rag.embedding import Embedder
from backend.rag.llm import OllamaClient
from backend.tests.test_embedding import FakeEncoder


def ollama_handler(models):
    def handler(request):
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.0.test"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m} for m in models]})
        return httpx.Response(404)

    return handler


def make_app(config, handler):
    llm = OllamaClient(config.ollama, transport=httpx.MockTransport(handler))
    embedder = Embedder(config.embedding, model=FakeEncoder())
    from backend.rag.qwen_tokens import QwenTokenCounter
    from backend.tests.conftest import FakeQwenTokenizer

    tokens = QwenTokenCounter(config.answer, tokenizer=FakeQwenTokenizer())
    return create_app(config, llm=llm, embedder=embedder, tokens=tokens)


def test_health_ok_when_ollama_model_and_embedding_ready(config):
    app = make_app(config, ollama_handler([config.ollama.model]))
    with TestClient(app) as client:
        body = client.get("/api/health").json()

    assert body["status"] == "ok"
    assert body["ollama"]["reachable"] is True
    assert body["ollama"]["model_available"] is True
    assert body["embedding"]["loaded"] is True


def test_health_degraded_when_model_missing(config):
    app = make_app(config, ollama_handler(["qwen3:4b"]))
    with TestClient(app) as client:
        body = client.get("/api/health").json()

    assert body["status"] == "degraded"
    assert body["ollama"]["reachable"] is True
    assert "kurulu değil" in body["ollama"]["error"]


def test_health_degraded_when_ollama_down(config):
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    app = make_app(config, handler)
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["ollama"]["reachable"] is False
    assert "bağlanılamadı" in body["ollama"]["error"]


def test_built_frontend_is_served_at_root_and_api_keeps_priority(config):
    dist = config.paths.frontend_dist
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<div id=root>arayuz</div>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    (dist / "assets" / "pdf.worker.min.mjs").write_text("export {}", encoding="utf-8")
    (dist / "assets" / "openjpeg.wasm").write_bytes(b"\0asm")
    app = make_app(config, ollama_handler([config.ollama.model]))
    with TestClient(app) as client:
        assert "arayuz" in client.get("/").text
        assert client.get("/assets/app.js").status_code == 200
        # Modül worker'ı yalnızca JavaScript MIME tipiyle yüklenir.
        assert client.get("/assets/pdf.worker.min.mjs").headers["content-type"].startswith("text/javascript")
        assert client.get("/assets/openjpeg.wasm").headers["content-type"] == "application/wasm"
        assert client.get("/api/health").json()["documents"]["max_upload_mb"] == config.documents.max_upload_mb


def test_missing_frontend_shows_build_commands(config):
    assert not config.paths.frontend_dist.exists()
    app = make_app(config, ollama_handler([config.ollama.model]))
    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "npm --prefix frontend run build" in response.text


def test_app_writes_log_file_under_configured_dir(config):
    make_app(config, ollama_handler([config.ollama.model]))
    logging.getLogger("backend.test").info("log denemesi")
    log_file = config.paths.log_dir / config.logging.file_name
    assert "log denemesi" in log_file.read_text(encoding="utf-8")


def test_health_reports_openai_compat_provider(config, monkeypatch):
    import dataclasses

    from backend.rag.llm import OpenAICompatClient

    monkeypatch.setenv(config.openai_compat.api_key_env, "gsk_test_key")
    config = dataclasses.replace(config, llm=dataclasses.replace(config.llm, provider="openai_compat"))
    model = config.openai_compat.model
    llm = OpenAICompatClient(config.openai_compat, transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"data": [{"id": model}]})))
    embedder = Embedder(config.embedding, model=FakeEncoder())
    from backend.rag.qwen_tokens import QwenTokenCounter
    from backend.tests.conftest import FakeQwenTokenizer

    app = create_app(config, llm=llm, embedder=embedder,
                     tokens=QwenTokenCounter(config.answer, tokenizer=FakeQwenTokenizer()))
    with TestClient(app) as client:
        body = client.get("/api/health").json()

    assert body["status"] == "ok"
    assert body["ollama"]["provider"] == "openai_compat" and body["ollama"]["model"] == model
    assert body["ollama"]["reachable"] is True and body["ollama"]["model_available"] is True
