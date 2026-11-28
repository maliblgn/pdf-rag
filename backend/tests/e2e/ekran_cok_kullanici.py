"""Çok kullanıcılı mod ekran görüntüleri: telefon (360, 390) ve masaüstü; açık ve koyu.

`ekran_goruntuleri.py` çağırır; sınır kartı sahte bir akış yanıtıyla (page.route) gösterilir.
"""

from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import Page, expect

QUESTION = "Kontrol raporu ne zaman sunulur?"


def limit_stream(status: str, text: str) -> str:
    result = {"konusma_id": 999, "mesaj_id": None, "durum": status, "cevap": text, "kaynaklar": [],
              "kaynaksiz": False, "not": None}
    events = [{"tip": "baslangic", "konusma_id": 999}, {"tip": "durum", "durum": status},
              {"tip": "son", "sonuc": result}]
    return "".join(f"event: {e['tip']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events)


def upload(page: Page, pdf: Path, phone: bool) -> None:
    if phone:
        page.get_by_test_id("drawer-button").click()
    page.get_by_test_id("upload-input").set_input_files(str(pdf))
    expect(page.get_by_test_id("document-row").first).to_have_attribute("data-status", "hazir", timeout=30_000)


def ask(page: Page, question: str = QUESTION) -> None:
    page.locator("#question").fill(question)
    page.keyboard.press("Enter")
    expect(page.get_by_test_id("answer").last).to_have_attribute("aria-busy", "false")


def capture_multi(browser, tmp: Path, out: Path, server, sample_pdf, new_page, shot, phones, desktop) -> None:
    layouts = {**phones, "masaustu": desktop}
    for theme in ("light", "dark"):
        for name, viewport in layouts.items():
            phone = name != "masaustu"
            work = tmp / f"cok-{name}-{theme}"
            work.mkdir()
            with server(work, multi=True) as srv:
                pdf = sample_pdf(work)
                page = new_page(browser, viewport, theme, phone)
                prefix = f"{name}-cok"
                page.goto(srv.url)
                expect(page.get_by_test_id("privacy-notice")).to_be_visible()
                shot(page, out, f"{prefix}-bos-{theme}")

                page.get_by_test_id("privacy-button").click()
                expect(page.get_by_test_id("privacy-dialog")).to_be_visible()
                shot(page, out, f"{prefix}-gizlilik-{theme}")
                page.keyboard.press("Escape")

                upload(page, pdf, phone)
                if phone:
                    shot(page, out, f"{prefix}-cekmece-{theme}")
                    page.get_by_role("button", name="Paneli kapat").click()
                page.get_by_role("button", name="Anladım").click()
                ask(page)
                page.mouse.move(0, 0)
                shot(page, out, f"{prefix}-cevap-{theme}")

                page.get_by_test_id("source-card").first.get_by_role("button", name="PDF'te aç").click()
                expect(page.get_by_test_id("pdf-panel")).to_have_attribute("data-page", "2")
                shot(page, out, f"{prefix}-kaynak-{theme}")
                page.get_by_role("button", name="PDF panelini kapat").click()

                page.route("**/api/chat/stream", lambda route: route.fulfill(
                    status=200, content_type="text/event-stream",
                    body=limit_stream("soru_siniri", "Bugünkü soru hakkınız doldu. Yarın yeniden sorabilirsiniz.")))
                ask(page, "Bir soru daha?")
                shot(page, out, f"{prefix}-sinir-{theme}")
                page.context.close()
