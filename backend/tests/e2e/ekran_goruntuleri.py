"""Arayüz ekran görüntüleri (elle değerlendirme ve masaüstü karşılaştırması için; test değildir).

Kullanım (önce: npm --prefix frontend run build):
    python -m backend.tests.e2e.ekran_goruntuleri CIKTI_KLASORU [--masaustu-tek] [--hepsi]

Sahte model ve sahte embedding kullanır; model kotası harcanmaz. Her durum açık ve koyu temada alınır.
`--masaustu-tek`: yalnızca tek kullanıcı modu, 1280x800 (masaüstünün değişmediğini karşılaştırmak için).
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import tempfile
from pathlib import Path

import httpx
from playwright.sync_api import Page, expect, sync_playwright

from backend.app.main import create_app
from backend.config import load_config
from backend.rag.embedding import Embedder
from backend.rag.llm import OllamaClient
from backend.rag.qwen_tokens import QwenTokenCounter
from backend.tests.conftest import FakeQwenTokenizer, HashingEncoder
from backend.tests.e2e.conftest import FRONTEND_DIST, WORDS_INTRO, WORDS_REPORT, ServerThread, fake_ollama
from backend.tests.pdf_factory import Page as PdfPage, make_pdf, prose_lines

DESKTOP = {"width": 1280, "height": 800}
PHONES = {"telefon360": {"width": 360, "height": 780}, "telefon390": {"width": 390, "height": 844}}
QUESTION = "Kontrol raporu ne zaman sunulur?"


def server(work: Path, multi: bool) -> ServerThread:
    config = load_config()
    paths = dataclasses.replace(config.paths, data_dir=work, log_dir=work / "logs", pdf_dir=work / "pdfs",
                                db_path=work / "rag.sqlite3", frontend_dist=FRONTEND_DIST)
    sessions = config.sessions
    if multi:
        os.environ.setdefault("SESSION_SECRET", "ekran-goruntusu-" + "x" * 40)
        sessions = dataclasses.replace(sessions, mode="multi", cookie_secure=False)
    config = dataclasses.replace(config, paths=paths, sessions=sessions)
    llm = OllamaClient(config.ollama, transport=httpx.MockTransport(fake_ollama(config)))
    app = create_app(config, llm=llm, embedder=Embedder(config.embedding, model=HashingEncoder()),
                     tokens=QwenTokenCounter(config.answer, tokenizer=FakeQwenTokenizer()))
    return ServerThread(app)


def sample_pdf(work: Path) -> Path:
    return make_pdf(work / "denetim-raporu.pdf", [
        PdfPage(prose_lines(50, 120, WORDS_INTRO * 3, per_line=10)),
        PdfPage(prose_lines(50, 120, WORDS_REPORT * 3, per_line=10)),
    ])


def new_page(browser, viewport: dict, theme: str, phone: bool) -> Page:
    context = browser.new_context(viewport=viewport, reduced_motion="reduce", is_mobile=phone, has_touch=phone,
                                  device_scale_factor=2 if phone else 1)
    context.add_init_script(f"try {{ localStorage.setItem('tema', '{theme}') }} catch (e) {{}}")
    page = context.new_page()
    page.set_default_timeout(20_000)
    return page


def shot(page: Page, out: Path, name: str) -> None:
    page.wait_for_timeout(300)
    page.screenshot(path=str(out / f"{name}.png"))
    print(out / f"{name}.png")


def desktop_single(browser, url: str, pdf: Path, out: Path, theme: str) -> None:
    page = new_page(browser, DESKTOP, theme, phone=False)
    page.goto(url)
    expect(page.get_by_placeholder("Belgelere bir soru sorun")).to_be_visible()
    shot(page, out, f"masaustu-tek-bos-{theme}")
    page.get_by_test_id("upload-input").set_input_files(str(pdf))
    expect(page.get_by_test_id("document-row").first).to_have_attribute("data-status", "hazir", timeout=30_000)
    page.get_by_placeholder("Belgelere bir soru sorun").fill(QUESTION)
    page.keyboard.press("Enter")
    expect(page.get_by_test_id("answer").last).to_have_attribute("aria-busy", "false")
    page.mouse.move(0, 0)
    shot(page, out, f"masaustu-tek-cevap-{theme}")
    page.get_by_test_id("source-card").first.get_by_role("button", name="PDF'te aç").click()
    expect(page.get_by_test_id("pdf-panel")).to_have_attribute("data-page", "2")
    shot(page, out, f"masaustu-tek-pdf-{theme}")
    page.context.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--masaustu-tek", action="store_true")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, sync_playwright() as p:
        browser = p.chromium.launch()
        for theme in ("light", "dark"):
            work = Path(tmp) / f"tek-{theme}"
            work.mkdir()
            with server(work, multi=False) as srv:
                desktop_single(browser, srv.url, sample_pdf(work), args.out, theme)
        if not args.masaustu_tek:
            from backend.tests.e2e.ekran_cok_kullanici import capture_multi

            capture_multi(browser, Path(tmp), args.out, server, sample_pdf, new_page, shot, PHONES, DESKTOP)
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
