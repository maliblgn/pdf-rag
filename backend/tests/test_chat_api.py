import json

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.rag.llm import OllamaClient
from backend.tests.pdf_factory import Page, make_pdf, prose_lines

WORDS = ("Rapor temmuz ayi sonuna kadar hazirlanmali ve butce gerceklesmeleri "
         "aylik olarak degerlendirilmelidir ").split()
REPLY = {"durum": "cevaplandi", "cevap": "Temmuz ayı sonuna kadar.\n\"Rapor\" hazırlanmalı.",
         "kaynak_kimlikleri": ["K1"]}


def ollama_handler(config, calls):
    def handler(request):
        path = request.url.path
        if path == "/api/version":
            return httpx.Response(200, json={"version": "test"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": config.ollama.model}]})
        if path == "/api/generate":
            calls.append(("generate", json.loads(request.content)))
            return httpx.Response(200, json={"done": True})
        if path == "/api/chat":
            body = json.loads(request.content)
            calls.append(("chat", body))
            text = json.dumps(REPLY, ensure_ascii=False)
            lines = [json.dumps({"message": {"content": text[i:i + 5]}, "done": False}) for i in range(0, len(text), 5)]
            lines.append(json.dumps({"message": {"content": ""}, "done": True, "done_reason": "stop",
                                     "prompt_eval_count": 10, "eval_count": 5, "eval_duration": 10**9}))
            return httpx.Response(200, content="\n".join(lines).encode())
        return httpx.Response(404)

    return handler


@pytest.fixture
def client(config, hashing_embedder, fake_tokens, tmp_path):
    calls = []
    llm = OllamaClient(config.ollama, transport=httpx.MockTransport(ollama_handler(config, calls)))
    app = create_app(config, llm=llm, embedder=hashing_embedder, tokens=fake_tokens)
    with TestClient(app) as c:
        pdf = make_pdf(tmp_path / "r.pdf", [Page(prose_lines(50, 120, WORDS * 3, per_line=10))])
        c.post("/api/documents", params={"file_name": "rapor.pdf"}, content=pdf.read_bytes())
        app.state.worker.wait_idle()
        c.calls = calls
        yield c


def parse_sse(text: str) -> list[dict]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append({"event": lines["event"], **json.loads(lines["data"])})
    return events


def test_warmup_loads_model_with_same_options(client, config):
    import threading

    for thread in threading.enumerate():
        if thread.name == "model-warmup":
            thread.join(timeout=10)
    generate = [body for kind, body in client.calls if kind == "generate"]
    assert generate and generate[0]["model"] == config.ollama.model
    assert generate[0]["options"] == {"num_ctx": config.ollama.num_ctx, "num_gpu": config.ollama.num_gpu}


def test_chat_returns_answer_and_creates_conversation(client):
    response = client.post("/api/chat", json={"soru": "Rapor ne zamana kadar hazırlanmalı?"})
    assert response.status_code == 200
    body = response.json()
    assert body["durum"] == "cevaplandi" and body["basarili"]
    assert body["cevap"] == REPLY["cevap"]
    assert body["kaynaklar"][0]["belge"] == "rapor.pdf"
    chat_call = next(b for kind, b in client.calls if kind == "chat")
    assert chat_call["stream"] is True and chat_call["think"] is False and "format" in chat_call

    conversation = client.get(f"/api/conversations/{body['konusma_id']}").json()
    assert [m["role"] for m in conversation["mesajlar"]] == ["user", "assistant"]
    assert conversation["mesajlar"][1]["payload"]["kaynaklar"][0]["kimlik"] == "K1"


def test_stream_sends_status_text_pieces_then_final_result(client):
    response = client.post("/api/chat/stream", json={"soru": "Rapor ne zamana kadar hazırlanmalı?"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    kinds = [e["event"] for e in events]
    assert kinds[0] == "baslangic" and kinds[1] == "durum" and kinds[-1] == "son"
    assert events[1]["durum"] == "cevaplandi"
    assert "".join(e["metin"] for e in events if e["event"] == "parca") == REPLY["cevap"]
    final = events[-1]["sonuc"]
    assert final["cevap"] == REPLY["cevap"] and final["kaynaklar"][0]["kimlik"] == "K1"


def test_follow_up_in_same_conversation(client):
    first = client.post("/api/chat", json={"soru": "Rapor ne zamana kadar hazırlanmalı?"}).json()
    second = client.post("/api/chat", json={"soru": "Neleri içermeli?", "konusma_id": first["konusma_id"]}).json()
    assert second["konusma_id"] == first["konusma_id"]
    last_chat = [b for kind, b in client.calls if kind == "chat"][-1]
    assert [m["role"] for m in last_chat["messages"]] == ["system", "user", "assistant", "user"]


def test_validation_and_unknown_conversation(client):
    assert client.post("/api/chat", json={"soru": ""}).status_code == 422
    assert client.post("/api/chat", json={"soru": "x", "konusma_id": 999}).status_code == 404
    assert client.post("/api/chat/stream", json={"soru": "x", "konusma_id": 999}).status_code == 404


def test_conversation_crud(client):
    created = client.post("/api/conversations", json={"baslik": "Bütçe soruları"})
    assert created.status_code == 201
    conv_id = created.json()["id"]
    assert conv_id in [c["id"] for c in client.get("/api/conversations").json()]
    assert client.delete(f"/api/conversations/{conv_id}").status_code == 204
    assert client.get(f"/api/conversations/{conv_id}").status_code == 404
    assert client.delete(f"/api/conversations/{conv_id}").status_code == 404


def test_chat_scope_to_unreadable_document_answers_without_model(client, tmp_path):
    scanned = make_pdf(tmp_path / "t.pdf", [Page(images=[(0, 0, 595, 842)])])
    doc_id = client.post("/api/documents", params={"file_name": "taranmis.pdf"},
                         content=scanned.read_bytes()).json()["document"]["id"]
    client.app.state.worker.wait_idle()
    assert client.get(f"/api/documents/{doc_id}").json()["status"] == "okunamadi"
    before = len([1 for kind, _ in client.calls if kind == "chat"])
    body = client.post("/api/chat", json={"soru": "Bu belge neyi anlatıyor?", "belge_idleri": [doc_id]}).json()
    assert body["durum"] == "belge_okunamadi"
    assert body["not"] is None
    assert len([1 for kind, _ in client.calls if kind == "chat"]) == before


def test_stream_events_closes_the_generator_when_the_client_leaves():
    import asyncio
    import threading

    from backend.app.chat import stream_events

    closed = threading.Event()
    release = threading.Event()

    def events():
        try:
            yield {"tip": "baslangic", "konusma_id": 1}
            release.wait(5)
            while True:
                yield {"tip": "parca", "metin": "x"}
        finally:
            closed.set()

    async def leave_after_first_event():
        stream = stream_events(events())
        first = await stream.__anext__()
        await stream.aclose()
        release.set()
        return first

    first = asyncio.run(leave_after_first_event())
    assert first.startswith("event: baslangic")
    assert closed.wait(5)
