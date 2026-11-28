"""Oturumlar arası erişim: bir oturum başka oturumun belgesini, PDF'ini, konuşmasını hiçbir uçtan
göremez; arama yalnızca oturumun belgelerinde yapılır."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.tests.multi import OTHER_WORDS, make_app, multi_config, pdf_bytes, second_client, session_id, upload
from backend.tests.test_chat_api import parse_sse


@pytest.fixture
def world(write_config, monkeypatch, hashing_embedder, fake_tokens, tmp_path):
    config = multi_config(write_config, monkeypatch)
    app, calls = make_app(config, hashing_embedder, fake_tokens)
    with TestClient(app) as a:
        b = second_client(app)
        doc = upload(a, pdf_bytes(tmp_path)).json()["document"]
        app.state.worker.wait_idle()
        answer = a.post("/api/chat", json={"soru": "Rapor ne zamana kadar hazırlanmalı?"}).json()
        assert answer["durum"] == "cevaplandi"
        yield {"app": app, "config": config, "a": a, "b": b, "doc": doc["id"], "conv": answer["konusma_id"],
               "calls": calls, "tmp": tmp_path}


def test_other_session_sees_no_documents_or_conversations(world):
    b = world["b"]
    assert b.get("/api/documents").json() == []
    assert b.get("/api/conversations").json() == []
    health = b.get("/api/health").json()
    assert health["index"]["documents"] == 0 and health["index"]["chunks"] == 0


@pytest.mark.parametrize("method, path", [
    ("get", "/api/documents/{doc}"),
    ("get", "/api/documents/{doc}/file"),
    ("delete", "/api/documents/{doc}"),
    ("get", "/api/conversations/{conv}"),
    ("delete", "/api/conversations/{conv}"),
])
def test_other_sessions_records_are_404(world, method, path):
    url = path.format(doc=world["doc"], conv=world["conv"])
    assert getattr(world["b"], method)(url).status_code == 404
    # Sahibi için kayıt yerinde.
    assert world["a"].get(f"/api/documents/{world['doc']}").status_code == 200
    assert world["a"].get(f"/api/conversations/{world['conv']}").status_code == 200


@pytest.mark.parametrize("path", ["/api/chat", "/api/chat/stream"])
def test_other_sessions_conversation_cannot_be_continued(world, path):
    calls_before = len(world["calls"])
    response = world["b"].post(path, json={"soru": "Devam?", "konusma_id": world["conv"]})
    assert response.status_code == 404
    assert len(world["calls"]) == calls_before


def test_other_sessions_document_ids_are_ignored(world):
    calls_before = len(world["calls"])
    body = world["b"].post("/api/chat", json={"soru": "Rapor ne zamana kadar?", "belge_idleri": [world["doc"]]}).json()
    assert body["durum"] == "belge_yok" and body["kaynaklar"] == []
    assert len(world["calls"]) == calls_before


def test_search_uses_only_own_documents(world):
    b, app = world["b"], world["app"]
    own = upload(b, pdf_bytes(world["tmp"], OTHER_WORDS, name="staj.pdf"), name="staj.pdf").json()["document"]
    app.state.worker.wait_idle()
    for path in ("/api/chat", "/api/chat/stream"):
        response = b.post(path, json={"soru": "Rapor temmuz ayı sonuna kadar hazırlanmalı mı?"})
        if path == "/api/chat":
            sources = response.json()["kaynaklar"]
        else:
            sources = [e for e in parse_sse(response.text) if e["event"] == "son"][0]["sonuc"]["kaynaklar"]
        assert sources and {s["belge_id"] for s in sources} == {own["id"]}
    prompt = json.dumps(world["calls"][-1][1]["messages"], ensure_ascii=False)
    assert "staj.pdf" in prompt and "rapor.pdf" not in prompt


def test_same_pdf_in_two_sessions_is_two_records_and_files(world):
    a, b, app = world["a"], world["b"], world["app"]
    data = pdf_bytes(world["tmp"])
    mine = upload(b, data).json()
    app.state.worker.wait_idle()
    assert mine["created"] is True and mine["document"]["id"] != world["doc"]
    db = app.state.db
    path_a = Path(db.get_document(world["doc"]).stored_path)
    path_b = Path(db.get_document(mine["document"]["id"]).stored_path)
    assert path_a != path_b and path_a.parent != path_b.parent
    assert session_id(a, world["config"]) not in str(path_a)

    assert a.delete(f"/api/documents/{world['doc']}").status_code == 204
    assert not path_a.exists() and path_b.is_file()
    assert b.get(f"/api/documents/{mine['document']['id']}").json()["status"] == "hazir"
    assert b.get(f"/api/documents/{mine['document']['id']}/file").status_code == 200


def test_development_search_endpoint_is_closed(world):
    assert world["a"].get("/api/search", params={"q": "rapor"}).status_code == 404


def test_streamed_and_file_responses_keep_session_cookie(world):
    a, config = world["a"], world["config"]
    name = config.sessions.cookie_name
    for response in (a.get(f"/api/documents/{world['doc']}/file"),
                     a.post("/api/chat/stream", json={"soru": "Rapor?", "konusma_id": world["conv"]})):
        assert f"{name}=" in response.headers.get("set-cookie", "")
