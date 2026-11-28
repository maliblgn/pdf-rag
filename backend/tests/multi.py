"""Çok kullanıcılı mod testleri için ortak yardımcılar."""

from __future__ import annotations

import dataclasses

import httpx
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.config import Config, load_config
from backend.rag.llm import OllamaClient
from backend.tests.pdf_factory import Page, make_pdf, prose_lines
from backend.tests.test_chat_api import ollama_handler

SECRET = "test-secret-" + "x" * 40
WORDS = ("Rapor temmuz ayi sonuna kadar hazirlanmali ve butce gerceklesmeleri "
         "aylik olarak degerlendirilmelidir ").split()
OTHER_WORDS = ("Staj basvurulari eylul ayinda alinir ve komisyon tarafindan "
               "degerlendirilerek ogrencilere duyurulur ").split()


def multi_config(write_config, monkeypatch, **sessions) -> Config:
    monkeypatch.setenv("SESSION_SECRET", SECRET)
    # TestClient http üzerinden konuşur; Secure çerez geri gönderilmez.
    config = load_config(write_config({'mode = "single"': 'mode = "multi"',
                                       'cookie_secure = true': 'cookie_secure = false'}))
    return dataclasses.replace(config, sessions=dataclasses.replace(config.sessions, **sessions))


def make_app(config, embedder, tokens, calls=None, llm=None):
    calls = [] if calls is None else calls
    llm = llm or OllamaClient(config.ollama, transport=httpx.MockTransport(ollama_handler(config, calls)))
    return create_app(config, llm=llm, embedder=embedder, tokens=tokens), calls


def second_client(app, ip: str | None = None) -> TestClient:
    """Aynı uygulamaya ikinci tarayıcı (ayrı çerez kavanozu). Yaşam döngüsü ilk istemcide çalışır."""
    headers = {"x-forwarded-for": ip} if ip else {}
    return TestClient(app, headers=headers)


def pdf_bytes(tmp_path, words=WORDS, pages=1, name="x.pdf") -> bytes:
    return make_pdf(tmp_path / name, [Page(prose_lines(50, 120, words * 3, per_line=10))
                                      for _ in range(pages)]).read_bytes()


def upload(client, data, name="rapor.pdf"):
    return client.post("/api/documents", params={"file_name": name}, content=data,
                       headers={"content-type": "application/pdf"})


def session_id(client, config) -> str:
    return client.cookies[config.sessions.cookie_name].split(".")[0]
