"""Çok kullanıcılı mod, tarayıcıda: iki ayrı tarayıcı bağlamı (iki ziyaretçi). A yükler, sorar ve
kaynağı PDF'te açar; B, A'nın belgesini ne listede ne dosya ucunda görür."""

import httpx
import pytest
from playwright.sync_api import expect

from backend.app.main import create_app
from backend.rag.llm import OllamaClient
from backend.tests.e2e.conftest import ANSWER_TEXT, ServerThread, fake_ollama
from backend.tests.e2e.test_ui_flows import ask, upload_and_wait
from backend.tests.multi import multi_config

pytestmark = pytest.mark.e2e


@pytest.fixture
def multi_server(write_config, monkeypatch, built_frontend, hashing_embedder, fake_tokens):
    config = multi_config(write_config, monkeypatch)
    import dataclasses

    config = dataclasses.replace(config, paths=dataclasses.replace(config.paths, frontend_dist=built_frontend))
    llm = OllamaClient(config.ollama, transport=httpx.MockTransport(fake_ollama(config)))
    app = create_app(config, llm=llm, embedder=hashing_embedder, tokens=fake_tokens)
    with ServerThread(app) as server:
        yield server, config


def test_two_visitors_see_only_their_own_documents(browser, multi_server, sample_pdf):
    server, config = multi_server
    a = browser.new_context().new_page()
    b = browser.new_context().new_page()
    for page in (a, b):
        page.set_default_timeout(15_000)

    upload_and_wait(a, server.url, sample_pdf)
    answer = ask(a, "Kontrol raporu ne zaman sunulur?")
    expect(answer).to_have_attribute("data-status", "cevaplandi")
    expect(answer).to_contain_text(ANSWER_TEXT)
    answer.get_by_test_id("source-card").get_by_role("button", name="PDF'te aç").click()
    expect(a.get_by_test_id("pdf-panel")).to_have_attribute("data-page", "2", timeout=20_000)

    cookies = a.context.cookies()
    session_cookie = next(c for c in cookies if c["name"] == config.sessions.cookie_name)
    assert session_cookie["httpOnly"] is True and session_cookie["sameSite"] == "Lax"
    assert a.evaluate("document.cookie") == ""

    documents = a.request.get(f"{server.url}/api/documents").json()
    doc_id = documents[0]["id"]

    b.goto(server.url)
    expect(b.get_by_test_id("document-row")).to_have_count(0)
    assert b.request.get(f"{server.url}/api/documents").json() == []
    assert b.request.get(f"{server.url}/api/documents/{doc_id}/file").status == 404
    assert b.request.get(f"{server.url}/api/documents/{doc_id}").status == 404
    assert a.request.get(f"{server.url}/api/documents/{doc_id}/file").status == 200
