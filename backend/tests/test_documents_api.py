import dataclasses

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.rag.llm import OllamaClient
from backend.tests.pdf_factory import Page, make_pdf, prose_lines
from backend.tests.test_health import ollama_handler

WORDS = ("Rapor temmuz ayi sonuna kadar hazirlanmali ve butce gerceklesmeleri "
         "aylik olarak degerlendirilmelidir ").split()


@pytest.fixture
def client(config, hashing_embedder, fake_tokens):
    llm = OllamaClient(config.ollama, transport=httpx.MockTransport(ollama_handler([config.ollama.model])))
    app = create_app(config, llm=llm, embedder=hashing_embedder, tokens=fake_tokens)
    with TestClient(app) as c:
        c.app_state = app.state
        yield c


def pdf_bytes(tmp_path, words=WORDS):
    return make_pdf(tmp_path / "x.pdf", [Page(prose_lines(50, 120, words * 3, per_line=10))]).read_bytes()


def upload(client, data, name="rapor.pdf"):
    return client.post("/api/documents", params={"file_name": name}, content=data,
                       headers={"content-type": "application/pdf"})


def test_upload_processes_in_background_and_lists(client, tmp_path):
    response = upload(client, pdf_bytes(tmp_path))
    assert response.status_code == 202
    body = response.json()
    assert body["created"] is True
    assert body["document"]["status"] == "kuyrukta"
    assert "stored_path" not in body["document"]

    client.app_state.worker.wait_idle()
    doc_id = body["document"]["id"]
    document = client.get(f"/api/documents/{doc_id}").json()
    assert document["status"] == "hazir" and document["searchable"]
    assert [d["id"] for d in client.get("/api/documents").json()] == [doc_id]

    health = client.get("/api/health").json()
    assert health["index"]["searchable_documents"] == 1
    assert health["index"]["chunks"] == document["chunk_count"]


def test_duplicate_upload_returns_existing(client, tmp_path):
    data = pdf_bytes(tmp_path)
    first = upload(client, data).json()["document"]
    client.app_state.worker.wait_idle()
    response = upload(client, data, name="baska-ad.pdf")
    assert response.status_code == 200
    assert response.json() == {"document": client.get(f"/api/documents/{first['id']}").json(), "created": False}


def test_non_pdf_and_oversized_uploads_are_rejected(client, config, tmp_path):
    assert upload(client, b"merhaba dunya").status_code == 415
    too_big = config.documents.max_upload_mb * 1024 * 1024 + 1
    response = client.post("/api/documents", params={"file_name": "b.pdf"}, content=b"%PDF-",
                           headers={"content-length": str(too_big)})
    assert response.status_code == 413
    assert client.get("/api/documents").json() == []
    assert not list(config.paths.pdf_dir.glob("*.yukleniyor"))


def test_file_name_is_reduced_to_base_name(client, tmp_path):
    body = upload(client, pdf_bytes(tmp_path), name="..\\..\\gizli\\rapor.pdf").json()
    assert body["document"]["file_name"] == "rapor.pdf"


def test_traversal_file_name_never_reaches_the_disk(client, config, tmp_path):
    before = {p for p in tmp_path.rglob("*")}
    body = upload(client, pdf_bytes(tmp_path), name="../../kacak.pdf").json()
    client.app_state.worker.wait_idle()

    assert body["document"]["file_name"] == "kacak.pdf"
    stored = [p.name for p in config.paths.pdf_dir.iterdir()]
    assert stored == [f"{body['document']['sha256']}.pdf"]
    new_files = {p for p in tmp_path.rglob("*")} - before
    assert not [p for p in new_files if p.name.startswith("kacak")]
    assert not (tmp_path.parent / "kacak.pdf").exists()


def test_search_endpoint_and_scope(client, tmp_path):
    doc_id = upload(client, pdf_bytes(tmp_path)).json()["document"]["id"]
    client.app_state.worker.wait_idle()
    result = client.get("/api/search", params={"q": "Rapor ne zamana kadar hazırlanmalı?"}).json()
    assert result["hits"] and result["hits"][0]["document_id"] == doc_id
    scoped = client.get("/api/search", params={"q": "rapor", "doc_ids": [doc_id + 99]}).json()
    assert scoped["hits"] == []


def test_file_download_and_delete(client, tmp_path):
    data = pdf_bytes(tmp_path)
    doc_id = upload(client, data).json()["document"]["id"]
    client.app_state.worker.wait_idle()
    response = client.get(f"/api/documents/{doc_id}/file")
    assert response.status_code == 200 and response.content == data
    assert response.headers["content-type"] == "application/pdf"

    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404
    assert client.get("/api/search", params={"q": "rapor"}).json()["hits"] == []


def test_queued_documents_resume_after_restart(config, hashing_embedder, fake_tokens, tmp_path):
    from backend.rag.ingest import IngestService
    from backend.rag.vector_index import VectorIndex
    from backend.storage.db import Database

    db = Database(config.paths.db_path)
    service = IngestService(config, db, hashing_embedder, VectorIndex())
    document, _ = service.register(make_pdf(tmp_path / "y.pdf", [Page(prose_lines(50, 120, WORDS * 3, 10))]), "y.pdf")
    db.set_status(document.id, "isleniyor")  # uygulama işlem ortasında kapanmış gibi

    llm = OllamaClient(config.ollama, transport=httpx.MockTransport(ollama_handler([config.ollama.model])))
    app = create_app(config, llm=llm, embedder=hashing_embedder, tokens=fake_tokens)
    with TestClient(app) as c:
        app.state.worker.wait_idle()
        assert c.get(f"/api/documents/{document.id}").json()["status"] == "hazir"
