"""Telefon boyutunda arayüz (360x780, 390x844), sınır kartları, "Belgelerimi şimdi sil", gizlilik bilgisi
ve masaüstü/tek kullanıcı görünümünün değişmediği."""

import pytest
from playwright.sync_api import expect

from backend.tests.e2e.ekran_cok_kullanici import limit_stream
from backend.tests.e2e.test_multi_session import multi_server  # noqa: F401  (fixture)
from backend.tests.e2e.test_ui_flows import ask, upload_and_wait

pytestmark = pytest.mark.e2e

PHONES = [(360, 780), (390, 844)]
MIN_TARGET = 44


def phone_page(browser, size):
    width, height = size
    # Reduced motion: the sheet is measured in place, not mid-animation.
    context = browser.new_context(viewport={"width": width, "height": height}, is_mobile=True, has_touch=True,
                                  reduced_motion="reduce")
    page = context.new_page()
    page.set_default_timeout(15_000)
    return page


def no_horizontal_scroll(page):
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    assert page.evaluate("document.body.scrollWidth <= window.innerWidth")


def assert_target(locator):
    box = locator.bounding_box()
    assert box is not None and box["width"] >= MIN_TARGET - 0.5 and box["height"] >= MIN_TARGET - 0.5, box


def stream_reply(status):
    return lambda route: route.fulfill(status=200, content_type="text/event-stream",
                                       body=limit_stream(status, "Sunucu metni"))


def upload_reply(status, detail):
    return lambda route: (route.fulfill(status=status, json={"detail": detail})
                          if route.request.method == "POST" else route.continue_())


def phone_upload(page, url, pdf):
    page.goto(url)
    page.get_by_test_id("drawer-button").click()
    expect(page.get_by_test_id("library-drawer")).to_be_visible()
    page.get_by_test_id("upload-input").set_input_files(str(pdf))
    expect(page.get_by_test_id("document-row").first).to_have_attribute("data-status", "hazir", timeout=30_000)
    page.get_by_role("button", name="Paneli kapat").click()
    expect(page.get_by_test_id("library-drawer")).to_have_count(0)


@pytest.mark.parametrize("size", PHONES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_phone_upload_ask_open_and_close_source(browser, multi_server, sample_pdf, size):  # noqa: F811
    server, _ = multi_server
    page = phone_page(browser, size)
    width, height = size
    phone_upload(page, server.url, sample_pdf)
    no_horizontal_scroll(page)
    page.get_by_role("button", name="Anladım").click()

    for name in ("Belgeler ve konuşmalar", "Gizlilik", "Açık temaya geç"):
        assert_target(page.get_by_role("button", name=name, exact=True))
    question = page.locator("#question")
    box = question.bounding_box()
    assert box["y"] + box["height"] <= height and box["y"] > height - 140

    # The keyboard shrinks the layout viewport (interactive-widget=resizes-content); the box stays in view.
    question.click()
    page.set_viewport_size({"width": width, "height": height - 300})
    box = question.bounding_box()
    assert box["y"] >= 0 and box["y"] + box["height"] <= height - 300
    page.set_viewport_size({"width": width, "height": height})

    answer = ask(page, "Kontrol raporu ne zaman sunulur?")
    expect(answer).to_have_attribute("data-status", "cevaplandi")
    card = answer.get_by_test_id("source-card").first.get_by_role("button")
    assert_target(card)
    assert_target(page.get_by_role("button", name="Sor"))
    no_horizontal_scroll(page)

    card.click()
    sheet = page.get_by_test_id("pdf-panel")
    expect(sheet).to_have_attribute("data-layout", "sheet")
    expect(sheet).to_have_attribute("data-page", "2", timeout=20_000)
    box = sheet.bounding_box()
    assert (box["x"], box["y"], round(box["width"]), round(box["height"])) == (0, 0, width, height)
    for name in ("PDF panelini kapat", "Önceki sayfa", "Yakınlaştır", "Uzaklaştır"):
        assert_target(page.get_by_role("button", name=name))

    zoom = page.get_by_test_id("zoom")
    page.get_by_role("button", name="Yakınlaştır").click()
    expect(zoom).to_have_attribute("data-zoom", "1.5")
    expect(sheet).to_have_attribute("data-page", "2")
    scroller = sheet.locator("canvas").locator("xpath=ancestor::div[contains(@class,'overflow-auto')][1]")
    assert scroller.evaluate("el => el.scrollWidth > el.clientWidth")
    page.get_by_role("button", name="Genişliğe sığdır").click()
    expect(zoom).to_have_attribute("data-zoom", "1")
    no_horizontal_scroll(page)

    page.get_by_role("button", name="PDF panelini kapat").click()
    expect(sheet).to_have_count(0)

    # The browser's back button closes the sheet and leaves the conversation in place.
    url = page.url
    card.click()
    expect(page.get_by_test_id("pdf-panel")).to_be_visible()
    page.go_back()
    expect(page.get_by_test_id("pdf-panel")).to_have_count(0)
    assert page.url == url
    expect(page.get_by_test_id("answer")).to_have_count(1)
    page.context.close()


LIMITS = [
    ("soru_siniri", "Bugünkü soru hakkın doldu", "03:00"),
    ("kota_doldu", "Sitenin bugünkü kotası doldu", "03:00"),
    ("yogun", "Şu an yoğun", "Birkaç saniye sonra yeniden dene."),
]


def test_limit_cards_from_stream(browser, multi_server, sample_pdf):  # noqa: F811
    server, _ = multi_server
    page = phone_page(browser, (390, 844))
    phone_upload(page, server.url, sample_pdf)
    for status, title, hint in LIMITS:
        page.unroute("**/api/chat/stream")
        page.route("**/api/chat/stream", stream_reply(status))
        answer = ask(page, f"{status} sorusu")
        expect(answer).to_have_attribute("data-status", status)
        box = answer.get_by_test_id("status-box")
        expect(box).to_contain_text(title)
        expect(answer.get_by_test_id("limit-hint")).to_contain_text(hint)
        expect(box).not_to_contain_text("UTC")
        expect(box).not_to_contain_text("Sunucu metni")
    page.context.close()


UPLOAD_ERRORS = [
    (413, "Dosya çok büyük (en fazla 20 MB)"),
    (413, "PDF çok uzun (en fazla 300 sayfa)"),
    (409, "En fazla 5 belge yükleyebilirsin. Yeni belge için birini sil."),
    (429, "Bugünkü yükleme hakkın doldu. Yarın yeniden dene."),
]


def test_upload_limit_messages(browser, multi_server, sample_pdf):  # noqa: F811
    server, _ = multi_server
    page = phone_page(browser, (360, 780))
    page.goto(server.url)
    page.get_by_test_id("drawer-button").click()
    for status, detail in UPLOAD_ERRORS:
        page.unroute("**/api/documents?*")
        page.route("**/api/documents?*", upload_reply(status, detail))
        page.get_by_test_id("upload-input").set_input_files(str(sample_pdf))
        notice = page.get_by_test_id("upload-notice").last
        expect(notice).to_contain_text(f"{sample_pdf.name}: {detail}")
        assert "UTC" not in notice.inner_text()
        assert_target(notice.get_by_role("button", name="Bildirimi kapat"))
    no_horizontal_scroll(page)
    page.context.close()


def test_delete_everything_now(page, multi_server, sample_pdf):  # noqa: F811
    server, config = multi_server
    page.set_default_timeout(15_000)
    upload_and_wait(page, server.url, sample_pdf)
    ask(page, "Kontrol raporu ne zaman sunulur?")
    expect(page.get_by_test_id("conversation-list")).to_contain_text("Kontrol raporu")
    before = next(c["value"] for c in page.context.cookies() if c["name"] == config.sessions.cookie_name)

    page.get_by_role("button", name="Belgelerimi şimdi sil").click()
    expect(page.get_by_role("group", name="Silmeyi onayla")).to_contain_text("silinsin mi?")
    page.get_by_role("button", name="Hepsini sil").click()
    expect(page.get_by_test_id("session-footer")).to_contain_text("Belgelerin ve konuşmaların silindi.")
    expect(page.get_by_test_id("document-row")).to_have_count(0)
    expect(page.get_by_test_id("conversation-list")).to_contain_text("Henüz konuşma yok.")
    expect(page.get_by_test_id("answer")).to_have_count(0)
    expect(page.get_by_test_id("session-bar")).to_contain_text("0/5 belge")
    assert page.request.get(f"{server.url}/api/oturum").json()["belge_sayisi"] == 0
    after = [c["value"] for c in page.context.cookies() if c["name"] == config.sessions.cookie_name]
    assert after and after[0] != before


def test_privacy_notice_is_remembered_and_dialog_explains(page, multi_server):  # noqa: F811
    server, _ = multi_server
    page.set_default_timeout(15_000)
    page.goto(server.url)
    notice = page.get_by_test_id("privacy-notice")
    expect(notice).to_contain_text("Groq hesabımızda veri saklama kapalı; gönderilen içerik Groq tarafından saklanmaz.")
    expect(notice).to_contain_text("Gizli belge yükleme.")
    notice.get_by_role("button", name="Ayrıntılar").click()
    dialog = page.get_by_test_id("privacy-dialog")
    for text in ("Hangi veri", "Nereye gider", "Ne kadar saklanır", "Nasıl silinir",
                 "PDF'lerin ve sohbetlerin, sitenin kendi sunucusunda (Oracle Cloud, Frankfurt) tutulur.",
                 "Groq hesabımızda veri saklama kapalı", "24 saat"):
        expect(dialog).to_contain_text(text)
    expect(dialog).not_to_contain_text("KVKK")
    page.keyboard.press("Escape")
    expect(dialog).to_have_count(0)
    page.get_by_role("button", name="Anladım").click()
    page.reload()
    expect(page.get_by_test_id("session-bar")).to_be_visible()
    expect(page.get_by_test_id("privacy-notice")).to_have_count(0)
    page.get_by_test_id("privacy-button").click()
    expect(page.get_by_test_id("privacy-dialog")).to_be_visible()


def test_desktop_single_user_layout_is_unchanged(app_page, sample_pdf):
    page = app_page.page
    page.set_viewport_size({"width": 1280, "height": 800})
    upload_and_wait(page, app_page.url, sample_pdf)
    expect(page).to_have_title("Yerel PDF Soru-Cevap")
    # The local app keeps its formal wording.
    expect(page.locator("#question")).to_have_attribute("placeholder", "Belgelere bir soru sorun")
    for test_id in ("drawer-button", "session-bar", "session-footer", "privacy-notice", "privacy-button"):
        expect(page.get_by_test_id(test_id)).to_have_count(0)
    library = page.locator("#library").bounding_box()
    chat = page.get_by_role("main").bounding_box()
    assert library["x"] + library["width"] <= chat["x"]
    answer = ask(page, "Kontrol raporu ne zaman sunulur?")
    answer.get_by_test_id("source-card").get_by_role("button", name="PDF'te aç").click()
    panel = page.get_by_test_id("pdf-panel")
    expect(panel).to_have_attribute("data-page", "2", timeout=20_000)
    assert panel.get_attribute("data-layout") is None
    box = panel.bounding_box()
    assert box["width"] < 1280 * 0.7 and box["x"] > 0
    expect(page.get_by_test_id("zoom")).to_have_count(0)


def test_public_site_speaks_informally_and_local_wording_is_kept(page, multi_server):  # noqa: F811
    server, _ = multi_server
    page.set_default_timeout(15_000)
    page.goto(server.url)
    main = page.get_by_role("main")
    expect(main.get_by_role("heading", level=2)).to_have_text("PDF'lerine sor, cevabı kaynağıyla al")
    expect(page.locator("#question")).to_have_attribute("placeholder", "Belgelerine bir soru sor")
    expect(main).to_contain_text("neye güvendiğini her zaman görürsün")
    expect(main).to_contain_text("sol panelden bir PDF ekle.")
    for formal in ("Sorunuzu", "güvendiğinizi", "ekleyin", "sorabilirsiniz"):
        expect(main).not_to_contain_text(formal)


def session_reply(**overrides):
    body = {"mod": "multi", "belge_sayisi": 1, "belge_siniri": 5, "kalan_soru": 7, "soru_siniri": 15,
            "max_upload_mb": 20, "max_sayfa": 300, "silinme_saat": 24, "site_kotasi_doldu": False, **overrides}
    return lambda route: route.fulfill(status=200, json=body)


@pytest.mark.parametrize("status, session, bar", [
    ("soru_siniri", {"kalan_soru": 0}, "Bugünkü soru hakkın doldu"),
    ("kota_doldu", {"site_kotasi_doldu": True}, "Sitenin bugünkü kotası doldu"),
    ("yogun", {"kalan_soru": 9}, "Bugün 9 soru hakkın kaldı"),
])
def test_counter_is_refreshed_when_a_limit_arrives(browser, multi_server, sample_pdf, status, session, bar):  # noqa: F811
    server, _ = multi_server
    page = phone_page(browser, (390, 844))
    phone_upload(page, server.url, sample_pdf)
    expect(page.get_by_test_id("session-bar")).to_contain_text("Bugün 15 soru hakkın kaldı")
    seen = []
    page.on("request", lambda r: seen.append(r.url) if r.url.endswith("/api/oturum") else None)
    page.route("**/api/oturum", session_reply(**session))
    page.route("**/api/chat/stream", stream_reply(status))
    ask(page, "Bir soru daha?")
    expect(page.get_by_test_id("session-bar")).to_contain_text(bar)
    expect(page.get_by_test_id("session-bar")).not_to_contain_text("UTC")
    assert seen
    page.context.close()


def test_phone_quote_fades_and_expands(browser, multi_server, sample_pdf):  # noqa: F811
    server, _ = multi_server
    page = phone_page(browser, (360, 780))
    phone_upload(page, server.url, sample_pdf)
    ask(page, "Kontrol raporu ne zaman sunulur?").get_by_test_id("source-card").first.get_by_role("button").click()
    quote = page.get_by_test_id("source-quote")
    expect(quote).to_have_attribute("data-overflow", "true")
    expect(quote.get_by_test_id("quote-fade")).to_be_visible()
    more = quote.get_by_role("button", name="Tamamını göster")
    assert_target(more)
    more.click()
    expect(quote).to_have_attribute("data-expanded", "true")
    text = quote.locator("blockquote")
    text.evaluate("el => { el.scrollTop = el.scrollHeight; el.dispatchEvent(new Event('scroll')); }")
    expect(quote.get_by_test_id("quote-fade")).to_have_count(0)
    quote.get_by_role("button", name="Kısalt").click()
    expect(quote).to_have_attribute("data-expanded", "false")
    page.context.close()


def test_first_visit_uses_a_single_session_even_if_a_slow_reply_comes_last(page, multi_server, sample_pdf):  # noqa: F811
    """Paralel ilk istekler çerezsiz gitse her biri ayrı oturum alırdı; geç dönen yanıtın çerezi
    yüklemenin oturumunu ezerdi. Açılışta önce tek istekle oturum alınır."""
    server, _ = multi_server
    page.set_default_timeout(15_000)

    def slow_health(route):
        # The request reaches the server at once with the cookies the page had then (none on the
        # first load); its reply, carrying that request's own Set-Cookie, reaches the page late.
        import httpx

        reply = httpx.get(route.request.url, headers={k: v for k, v in route.request.headers.items()})
        page.wait_for_timeout(1500)
        route.fulfill(status=reply.status_code, body=reply.content,
                      headers={k: v for k, v in reply.headers.items() if k.lower() != "content-length"})

    page.route("**/api/health", slow_health)
    page.goto(server.url)
    page.get_by_test_id("upload-input").set_input_files(str(sample_pdf))
    expect(page.get_by_test_id("document-row").first).to_have_attribute("data-status", "hazir", timeout=30_000)
    page.wait_for_timeout(2500)  # the slow health reply has arrived by now
    page.unroute("**/api/health")
    page.reload()
    expect(page.get_by_test_id("document-row")).to_have_count(1)
