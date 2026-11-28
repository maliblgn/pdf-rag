import pytest
from playwright.sync_api import expect

from backend.tests.e2e.conftest import ANSWER_TEXT

pytestmark = pytest.mark.e2e


def upload_and_wait(page, url, pdf):
    page.goto(url)
    page.get_by_test_id("upload-input").set_input_files(str(pdf))
    row = page.get_by_test_id("document-row").filter(has_text=pdf.name)
    expect(row).to_have_attribute("data-status", "hazir", timeout=30_000)
    return row


def ask(page, question):
    page.locator("#question").fill(question)
    page.keyboard.press("Enter")
    answer = page.get_by_test_id("answer").last
    expect(answer).to_have_attribute("aria-busy", "false")
    return answer


def test_uploaded_pdf_becomes_ready_with_page_count(app_page, sample_pdf):
    row = upload_and_wait(app_page.page, app_page.url, sample_pdf)
    expect(row).to_contain_text("Hazır, 2 sayfa")
    scope = app_page.page.get_by_test_id("scope-line")
    expect(scope).to_contain_text("1 belge")
    expect(scope).to_have_attribute("title", "Aranacak: tüm hazır belgeler (1)")


def test_answer_streams_with_source_card_that_opens_the_right_page(app_page, sample_pdf):
    page = app_page.page
    upload_and_wait(app_page.page, app_page.url, sample_pdf)
    answer = ask(page, "Kontrol raporu ne zaman sunulur?")

    expect(answer).to_have_attribute("data-status", "cevaplandi")
    expect(answer).to_contain_text(ANSWER_TEXT)
    card = answer.get_by_test_id("source-card")
    expect(card).to_have_count(1)
    expect(card).to_have_attribute("data-page", "2")
    expect(card).to_contain_text(sample_pdf.stem)

    # The original text is not under the answer; it opens with the page in the source panel.
    card.get_by_role("button", name="PDF'te aç").click()
    panel = page.get_by_test_id("pdf-panel")
    expect(panel).to_have_attribute("data-page", "2", timeout=20_000)
    expect(panel).to_contain_text("2 / 2")
    expect(panel.get_by_test_id("source-quote")).to_contain_text("Kontrol raporu her ceyrek sonunda")
    page.keyboard.press("Escape")
    expect(panel).to_have_count(0)


def test_no_info_answer_is_shown_in_its_own_box(app_page, sample_pdf):
    page = app_page.page
    upload_and_wait(app_page.page, app_page.url, sample_pdf)
    answer = ask(page, "Kontrol raporu bilinmeyen hangi kuruma gider?")

    expect(answer).to_have_attribute("data-status", "bilgi_yok")
    box = answer.get_by_test_id("status-box")
    expect(box).to_contain_text("Belgelerde bilgi bulunamadı")
    expect(answer.get_by_test_id("source-card")).to_have_count(0)


def test_conversation_survives_page_reload(app_page, sample_pdf):
    page = app_page.page
    upload_and_wait(app_page.page, app_page.url, sample_pdf)
    ask(page, "Kontrol raporu ne zaman sunulur?")
    expect(page).to_have_url(f"{app_page.url}/#k=1")

    page.reload()
    expect(page.get_by_test_id("question")).to_have_text("Kontrol raporu ne zaman sunulur?")
    answer = page.get_by_test_id("answer")
    expect(answer).to_contain_text(ANSWER_TEXT)
    expect(answer.get_by_test_id("source-card")).to_have_attribute("data-page", "2")
    expect(page.get_by_test_id("conversation-list")).to_contain_text("Kontrol raporu ne zaman sunulur?")


def test_document_is_deleted_after_confirmation(app_page, sample_pdf):
    page = app_page.page
    row = upload_and_wait(app_page.page, app_page.url, sample_pdf)
    row.get_by_role("button", name=f"{sample_pdf.name} belgesini sil").click()
    row.get_by_role("button", name="Sil", exact=True).click()
    expect(page.get_by_test_id("document-row")).to_have_count(0)
    expect(page.get_by_test_id("document-list")).to_contain_text("Henüz belge yok.")


def test_app_and_pdf_viewer_load_without_any_external_request(app_page, sample_pdf):
    page = app_page.page
    upload_and_wait(app_page.page, app_page.url, sample_pdf)
    ask(page, "Kontrol raporu ne zaman sunulur?")
    page.get_by_test_id("source-card").get_by_role("button", name="PDF'te aç").click()
    expect(page.get_by_test_id("pdf-panel")).to_have_attribute("data-page", "2", timeout=20_000)
    # Filtre PDF.js worker'ının isteğini de görmeli; görmüyorsa "dış istek yok" sonucu anlamsızdır.
    assert any("pdf.worker" in url for url in app_page.seen)
    assert any(url.endswith("/api/documents/1/file") for url in app_page.seen)
    assert app_page.external == []


def test_pdf_page_text_is_selectable(app_page, sample_pdf):
    page = app_page.page
    upload_and_wait(page, app_page.url, sample_pdf)
    ask(page, "Kontrol raporu ne zaman sunulur?")
    page.get_by_test_id("source-card").get_by_role("button", name="PDF'te aç").click()
    panel = page.get_by_test_id("pdf-panel")
    expect(panel).to_have_attribute("data-page", "2", timeout=20_000)
    expect(panel.locator(".textLayer")).to_contain_text("Kontrol raporu her ceyrek sonunda")


def test_request_guard_blocks_and_records_outside_requests(app_page):
    page = app_page.page
    page.goto(app_page.url)
    blocked = page.evaluate("fetch('https://example.com/x.js').then(() => 'ok', () => 'blocked')")
    assert blocked == "blocked"
    assert app_page.external == ["https://example.com/x.js"]
    app_page.external.clear()  # Fikstürün son kontrolü yalnızca arayüzün kendi isteklerini sınasın.


def test_source_ids_in_answer_become_links_to_the_pdf_page(app_page, sample_pdf):
    page = app_page.page
    upload_and_wait(page, app_page.url, sample_pdf)
    answer = ask(page, "Rapor kimlik sorusu?")

    ref = answer.get_by_test_id("source-ref")
    expect(ref).to_have_count(1)
    # The id is shown as the source's number; the document and page are its accessible name.
    expect(ref).to_have_text("1")
    expect(ref).to_have_accessible_name(f"{sample_pdf.stem}, s. 2")
    expect(answer).to_contain_text("K9 ise yok.")
    expect(answer).not_to_contain_text("K1 belgesine")

    ref.click()
    expect(page.get_by_test_id("pdf-panel")).to_have_attribute("data-page", "2", timeout=20_000)


def test_answer_markdown_is_rendered_and_bracketed_ids_lose_brackets(app_page, sample_pdf):
    page = app_page.page
    upload_and_wait(page, app_page.url, sample_pdf)
    answer = ask(page, "Rapor bicim sorusu?")

    expect(answer.locator("strong")).to_have_text("Kontrol raporu")
    expect(answer.locator("ul > li")).to_have_count(2)
    expect(answer.locator("li em")).to_have_text("ilk")
    expect(answer).not_to_contain_text("**")
    ref = answer.get_by_test_id("source-ref")
    expect(ref).to_have_count(1)
    expect(answer.locator("p").first).to_have_text("Kontrol raporu her ceyrek sunulur 1.")

    ref.click()
    expect(page.get_by_test_id("pdf-panel")).to_have_attribute("data-page", "2", timeout=20_000)


def test_conflict_is_shown_as_answer_and_never_labelled(app_page, sample_pdf):
    page = app_page.page
    upload_and_wait(page, app_page.url, sample_pdf)
    page.evaluate("""() => {
        window.__statuses = [];
        new MutationObserver(() => document.querySelectorAll('[data-testid=answer]')
            .forEach((a) => window.__statuses.push(a.dataset.status)))
            .observe(document.body, {subtree: true, childList: true, attributes: true});
    }""")
    answer = ask(page, "Kaynaklar farkli mi?")

    expect(answer).to_have_attribute("data-status", "cevaplandi")
    assert "celiski" not in page.evaluate("window.__statuses")
