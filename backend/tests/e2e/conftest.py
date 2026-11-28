"""Tarayıcı testleri: derlenmiş arayüz + gerçek FastAPI sunucusu (ayrı iş parçacığında uvicorn).

Model ve embedding sahte olduğu için sonuçlar belirlenimlidir; Ollama gerekmez. Testler
`pytest -m e2e` ile çalışır; derlenmiş arayüz ya da Chromium yoksa açıklamayla atlanır.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pytest
import uvicorn

from backend.app.main import create_app
from backend.config import PROJECT_ROOT, load_config
from backend.rag.llm import OllamaClient
from backend.tests.pdf_factory import Page, make_pdf, prose_lines

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
LOOPBACK = {"127.0.0.1", "localhost"}

# Sahte modelin cevabı sorudaki işarete göre seçilir: "bilinmeyen" geçen soru bilgi_yok alır.
NO_INFO_MARK = "bilinmeyen"
ANSWER_TEXT = "Kontrol raporu her ceyrek sonunda denetim kuruluna sunulur."
SOURCE_REF_MARK = "kimlik"
# K9 is not one of this answer's sources and must stay as written.
SOURCE_REF_ANSWER = "K1 belgesine gore rapor her ceyrek sunulur; K9 ise yok."
CONFLICT_MARK = "farkli"
MARKDOWN_MARK = "bicim"
MARKDOWN_ANSWER = "**Kontrol raporu** her ceyrek sunulur ( K1 ).\n- *ilk* madde\n- ikinci madde"


def fake_ollama(config, delay_s: float = 0.0):
    def reply_for(body: dict) -> dict:
        question = body["messages"][-1]["content"]
        asked = question.split("Soru:")[-1]
        if NO_INFO_MARK in asked:
            return {"durum": "bilgi_yok", "cevap": "Belgelerde bu konuda bilgi yok.", "kaynak_kimlikleri": []}
        if SOURCE_REF_MARK in asked:
            return {"durum": "cevaplandi", "cevap": SOURCE_REF_ANSWER, "kaynak_kimlikleri": ["K1"]}
        if MARKDOWN_MARK in asked:
            return {"durum": "cevaplandi", "cevap": MARKDOWN_ANSWER, "kaynak_kimlikleri": ["K1"]}
        if CONFLICT_MARK in asked:
            # The backend shows a conflict as a plain answer (conflict_as_answered).
            return {"durum": "celiski", "cevap": "Kaynaklar farkli bilgi veriyor.", "kaynak_kimlikleri": ["K1"]}
        return {"durum": "cevaplandi", "cevap": ANSWER_TEXT, "kaynak_kimlikleri": ["K1"]}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/version":
            return httpx.Response(200, json={"version": "test"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": config.ollama.model}]})
        if path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        if path == "/api/chat":
            text = json.dumps(reply_for(json.loads(request.content)), ensure_ascii=False)
            lines = [json.dumps({"message": {"content": text[i:i + 6]}, "done": False})
                     for i in range(0, len(text), 6)]
            lines.append(json.dumps({"message": {"content": ""}, "done": True, "done_reason": "stop",
                                     "prompt_eval_count": 50, "eval_count": 20, "eval_duration": 10**9}))
            return httpx.Response(200, content="\n".join(lines).encode())
        return httpx.Response(404)

    return handler


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerThread:
    def __init__(self, app):
        self.port = free_port()
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, name="e2e-server", daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.thread.start()
        deadline = time.monotonic() + 30
        while not self.server.started:
            if time.monotonic() > deadline or not self.thread.is_alive():
                raise RuntimeError("e2e sunucusu açılamadı")
            time.sleep(0.05)
        return self

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=15)


@pytest.fixture(scope="session")
def built_frontend() -> Path:
    if not (FRONTEND_DIST / "index.html").is_file():
        pytest.skip("Arayüz derlenmemiş: npm --prefix frontend run build")
    return FRONTEND_DIST


@pytest.fixture(scope="session", autouse=True)
def chromium_installed(browser_type):
    if not Path(browser_type.executable_path).exists():
        pytest.skip("Chromium kurulu değil: python -m playwright install chromium")


@pytest.fixture
def e2e_config(write_config, built_frontend):
    path = write_config({'frontend_dist = "frontend/dist"': f'frontend_dist = "{built_frontend.as_posix()}"'})
    return load_config(path)


@pytest.fixture
def app_server(e2e_config, hashing_embedder, fake_tokens):
    llm = OllamaClient(e2e_config.ollama, transport=httpx.MockTransport(fake_ollama(e2e_config)))
    app = create_app(e2e_config, llm=llm, embedder=hashing_embedder, tokens=fake_tokens)
    with ServerThread(app) as server:
        yield server


@dataclass
class AppPage:
    page: object
    url: str
    external: list[str]
    seen: list[str]


@pytest.fixture
def app_page(page, app_server):
    """Arayüz sayfası; 127.0.0.1 dışına giden her istek engellenir ve test sonunda boş olmalıdır."""
    external: list[str] = []
    seen: list[str] = []

    def guard(route):
        url = route.request.url
        seen.append(url)
        if url.startswith(("data:", "blob:")) or urlparse(url).hostname in LOOPBACK:
            route.continue_()
        else:
            external.append(url)
            route.abort()

    page.context.route("**/*", guard)
    page.set_default_timeout(15_000)
    yield AppPage(page, app_server.url, external, seen)
    assert external == [], f"dış istek: {external}"


WORDS_INTRO = ("Bu belge kurumun genel tanitimini yapar ve organizasyon semasini aciklar "
               "birimlerin gorevleri ve iletisim bilgileri burada yer alir ").split()
WORDS_REPORT = ("Kontrol raporu her ceyrek sonunda denetim kuruluna sunulur ve rapor "
                "risk bulgularini oncelik sirasina gore listeler ").split()


@pytest.fixture
def sample_pdf(tmp_path) -> Path:
    """İki sayfalı PDF: cevap ikinci sayfada; kaynak kartı sayfa 2'yi açmalı."""
    return make_pdf(tmp_path / "denetim-raporu.pdf", [
        Page(prose_lines(50, 120, WORDS_INTRO * 3, per_line=10)),
        Page(prose_lines(50, 120, WORDS_REPORT * 3, per_line=10)),
    ])
