import pytest

from backend.rag.extract import (
    Line,
    body_style,
    detect_columns,
    edge_key,
    extract_document,
    find_repeated_edges,
    group_lines,
    is_numeric_row,
    mark_headings,
    merge_offset_value_lines,
    order_lines,
    _page_words,
)
from backend.tests.pdf_factory import PAGE_HEIGHT, PAGE_WIDTH, Page, Text, make_pdf, prose_lines

WORDS = (
    "kurum butce raporu hazirlanirken gider gelir finansman bilgileri ayrintili bicimde "
    "aciklanmali ve performans hedefleri ile karsilastirilmalidir donem sonunda "
).split() * 6


def word(text, x0, top, size=10.0, font="Helvetica"):
    return {"text": text, "x0": x0, "x1": x0 + len(text) * size * 0.5, "top": top,
            "bottom": top + size, "size": size, "fontname": font}


def line_of(texts_with_x, top, size=10.0, font="Helvetica"):
    return Line(tuple(word(t, x, top, size, font) for t, x in texts_with_x))


def test_group_lines_orders_words_and_splits_by_vertical_position():
    words = [word("ikinci", 120, 30), word("birinci", 50, 10.5), word("satir", 50, 30), word("cumle", 110, 10)]
    lines = group_lines(words, tolerance=3)
    assert [l.text for l in lines] == ["birinci cumle", "satir ikinci"]


def test_repeated_edges_need_most_pages_same_zone_and_position(config):
    cfg = config.extraction
    header = lambda n: line_of([("Rapor", 50), (f"Sayfa {n}", 300)], top=20)
    body = lambda n: line_of([(f"icerik {n}", 50)], top=400)
    pages = [([header(n), body(n)], PAGE_HEIGHT) for n in range(1, 5)]
    repeated = find_repeated_edges(pages, cfg)
    # Sayılar karşılaştırmada yok sayılır; gövdedeki satır kenar bölgesinde değil.
    assert edge_key(header(1), PAGE_HEIGHT, cfg) in repeated
    assert edge_key(body(1), PAGE_HEIGHT, cfg) is None


def test_repeated_edges_ignored_for_short_documents(config):
    cfg = config.extraction
    pages = [([line_of([("Baslik", 50)], top=20)], PAGE_HEIGHT)] * (cfg.repeat_min_pages - 1)
    assert find_repeated_edges(pages, cfg) == set()


def test_repeated_edges_require_same_position(config):
    cfg = config.extraction
    pages = [([line_of([("Baslik", 50)], top=20 + 30 * n)], PAGE_HEIGHT) for n in range(4)]
    assert find_repeated_edges(pages, cfg) == set()


def _tag(i: int) -> str:
    # Sentetik kelimelerde sıra numarası harfle yazılır: rakamla biten satırlar etiket–değer tablosu
    # kuralına (her satır bir değerle bitiyor) takılır, gerçek düzyazıda bu oran düşüktür.
    return "".join(chr(ord("a") + int(d)) for d in str(i))


def _two_column_lines(rows=10):
    left = [("sol", 50), ("sutun", 80), ("metni", 115), ("devam", 150), ("ediyor", 185)]
    right = [("sag", 320), ("sutun", 345), ("metni", 380), ("burada", 415), ("akiyor", 455)]
    return [line_of([(f"{t}{_tag(i)}", x) for t, x in left + right], top=100 + 14 * i) for i in range(rows)]


def test_two_column_band_is_read_left_then_right(config):
    lines = _two_column_lines()
    x, bands = detect_columns(lines, PAGE_WIDTH, min_gutter=7, cfg=config.extraction)
    assert x is not None and 230 < x < 320
    ordered = order_lines(lines, x, bands)
    texts = [l.text for l in ordered]
    assert texts[0].startswith("sol" + _tag(0)) and texts[9].startswith("sol" + _tag(9))
    assert texts[10].startswith("sag" + _tag(0))
    assert {l.column for l in ordered} == {"sol", "sag"}


def _prose_line(top, n_words=11, seed=0):
    # Gerçekçi kelime aralığı (~3 pt); kelime uzunlukları satırdan satıra değişir.
    texts, x = [], 50.0
    for j in range(n_words):
        text = "kelime"[: 3 + (j + seed) % 4] + str(j)
        texts.append((text, x))
        x += len(text) * 5 + 3
    return line_of(texts, top)


def test_single_column_prose_is_not_split(config):
    lines = [_prose_line(100 + 14 * i, seed=i) for i in range(12)]
    x, bands = detect_columns(lines, PAGE_WIDTH, min_gutter=7, cfg=config.extraction)
    assert bands == []
    assert order_lines(lines, x, bands) == lines


def test_numeric_table_rows_are_not_split_into_columns(config):
    rows = [line_of([("Model", 60), ("0.735", 150), ("0.436", 220), ("0.234", 330), ("0.718", 420)],
                    top=100 + 12 * i) for i in range(10)]
    assert is_numeric_row(rows[0])
    x, bands = detect_columns(rows, PAGE_WIDTH, min_gutter=7, cfg=config.extraction)
    assert bands == []


def test_body_style_ignores_short_list_lines_and_marks_headings():
    body = [line_of([(f"kelime{j}", 50 + j * 40) for j in range(8)], top=200 + 14 * i, size=12) for i in range(5)]
    short_list = [line_of([("Bakanlik", 50), (str(i), 120)], top=400 + 10 * i, size=9) for i in range(40)]
    heading = line_of([("1.", 50), ("Giris", 70)], top=150, size=12, font="Helvetica-Bold")
    size, bold = body_style(body + short_list + [heading])
    assert (size, bold) == (12.0, False)
    marked = mark_headings([heading] + body, size, bold)
    assert marked[0].is_heading
    assert not any(l.is_heading for l in marked[1:])


def _report_pages(n_pages: int) -> list[Page]:
    pages = []
    for n in range(1, n_pages + 1):
        texts = [Text(50, 20, "KURUM RAPORU - GIZLI DEGIL", 9), Text(270, 810, f"{n} / {n_pages}", 9)]
        # Her sayfanın gövdesi farklı kelimelerle başlar (gerçek belgelerde olduğu gibi).
        texts += prose_lines(50, 140, WORDS[n * 7: n * 7 + 60], per_line=10)
        pages.append(Page(texts))
    return pages


def test_extract_removes_repeated_header_footer_but_keeps_them_in_raw_text(tmp_path, config):
    path = make_pdf(tmp_path / "rapor.pdf", _report_pages(4))
    doc = extract_document(path, config.extraction)
    for page in doc.pages:
        body_text = "\n".join(l.text for l in page.lines)
        assert "KURUM RAPORU" not in body_text
        assert "/ 4" not in body_text
        assert "KURUM RAPORU" in page.raw_text
        assert page.removed_lines == 2
        assert page.status == "ok"


def test_extract_two_column_pdf_reading_order(tmp_path, config):
    left = prose_lines(50, 100, [f"sol{_tag(i)}" for i in range(60)], per_line=6)
    right = prose_lines(320, 100, [f"sag{_tag(i)}" for i in range(60)], per_line=6)
    path = make_pdf(tmp_path / "iki.pdf", [Page([Text(50, 60, "Iki Sutunlu Makale Basligi", 14)] + left + right)])
    doc = extract_document(path, config.extraction)
    page = doc.pages[0]
    assert page.two_column
    words = " ".join(l.text for l in page.lines).split()
    assert words.index("sol" + _tag(59)) < words.index("sag" + _tag(0))


def test_blank_and_image_only_pages_get_their_own_status(tmp_path, config):
    pages = [Page(prose_lines(50, 100, WORDS[:40], per_line=10)), Page(), Page(images=[(50, 50, 400, 600)])]
    doc = extract_document(make_pdf(tmp_path / "karma.pdf", pages), config.extraction)
    assert [p.status for p in doc.pages] == ["ok", "bos", "okunamayan"]
    assert doc.blank_pages == [2]
    assert doc.unreadable_pages == [3]


@pytest.mark.parametrize("labels", [None, ["i", "ii"]])
def test_page_labels_are_attached(tmp_path, config, labels):
    pages = [Page([Text(50, 100, "bir")]), Page([Text(50, 100, "iki")])]
    doc = extract_document(make_pdf(tmp_path / "e.pdf", pages), config.extraction, labels)
    assert [p.page_label for p in doc.pages] == (labels or [None, None])


def test_label_value_rows_are_not_split_into_columns(config):
    # Finansal tablo: sol tarafta etiket, sağ tarafta yalnızca tutarlar; aralarında geniş boşluk.
    rows = [line_of([("Genel", 60), ("Yonetim", 95), ("Giderleri", 140), (f"-19{i}.117", 420), (f"-27{i}.326", 480)],
                    top=100 + 12 * i) for i in range(12)]
    x, bands = detect_columns(rows, PAGE_WIDTH, min_gutter=7, cfg=config.extraction)
    assert bands == []


def test_repeated_header_lines_are_collected_once_with_letters_only(tmp_path, config):
    doc = extract_document(make_pdf(tmp_path / "rapor.pdf", _report_pages(4)), config.extraction)
    assert doc.header_lines == ["KURUM RAPORU - GIZLI DEGIL"]
    assert doc.header_page == 1


def test_title_is_the_largest_font_lines_on_first_page():
    from backend.rag.extract import largest_font_title

    lines = [line_of([("Rapor", 50)], top=30, size=9),
             line_of([("Kurumsal", 50), ("Mali", 120)], top=100, size=20),
             line_of([("Durum", 50), ("Raporu", 120)], top=125, size=20),
             line_of([("Giris", 50)], top=200, size=10),
             line_of([("2026", 50)], top=300, size=30)]
    assert largest_font_title(lines) == "Kurumsal Mali Durum Raporu"
    assert largest_font_title([line_of([("123", 50)], top=10)]) is None


class _CharPage:
    def __init__(self, chars):
        self.chars = chars


def _chars(spec, size=10.0, top=100.0, gap=0.0):
    """spec: [(text, fontname)]; glyphs 0.5 em wide, separated by `gap` x size."""
    chars, x = [], 50.0
    for text, font in spec:
        width = size * 0.5
        chars.append({"text": text, "x0": x, "x1": x + width, "top": top, "bottom": top + size,
                      "doctop": top, "size": size, "fontname": font, "upright": True,
                      "width": width, "height": size})
        x += width + gap * size
    return chars


def test_letters_from_another_subset_of_the_same_font_stay_in_the_word(config):
    # Exporters may put non-ASCII glyphs into a second subset of the same font.
    spec = [("d", "AAAAAA+Arial"), ("e", "AAAAAA+Arial"), ("g", "BBBBBB+Arial"),
            ("i", "AAAAAA+Arial"), ("s", "AAAAAA+Arial")]
    words = _page_words(_CharPage(_chars(spec)), config.extraction)
    assert [w["text"] for w in words] == ["degis"]
    assert words[0]["fontname"] == "Arial"


def test_bold_and_word_gaps_still_split_words(config):
    bold = _chars([("a", "AAAAAA+Arial"), ("b", "BBBBBB+Arial-Bold")])
    assert [w["text"] for w in _page_words(_CharPage(bold), config.extraction)] == ["a", "b"]
    spaced = _chars([("a", "AAAAAA+Arial"), ("b", "AAAAAA+Arial")], gap=0.3)
    assert [w["text"] for w in _page_words(_CharPage(spaced), config.extraction)] == ["a", "b"]


_CALENDAR_LABELS = ["Kayit Yenileme", "Danisman Onayi", "Ders Ekleme ve Birakma", "Zorunlu Yabanci Dil Sinavi",
                    "Mazeretli Gec Kayit Son Basvuru Tarihi", "Ek Sinav", "Ara Sinavlar", "Final Sinavlari"]


def _calendar_rows():
    # Etiket–tarih tablosu: solda kısa, uzunlukları değişen etiketler; sağda tarih aralıkları.
    rows = []
    for i, label in enumerate(_CALENDAR_LABELS):
        words = [(w, 30 + 45 * j) for j, w in enumerate(label.split())]
        dates = [(f"{7 + i}-12", 330), ("Eylul", 362), ("2026", 395), (f"{18 + i}", 450), ("Ocak", 468), ("2027", 495)]
        rows.append(line_of(words + dates, top=100 + 22 * i))
    return rows


def test_label_date_table_band_is_not_split_into_columns(config):
    rows = _calendar_rows()
    x, bands = detect_columns(rows, PAGE_WIDTH, min_gutter=7, cfg=config.extraction)
    assert bands == []
    assert order_lines(rows, x, bands) == rows


def test_two_column_prose_with_numbers_on_the_right_is_still_split(config):
    # Kaynakça gibi sağ sütunda her satırda sayı olan iki sütunlu düzyazı: sol sütun iki yana yaslı.
    # Sol sütun harflerden oluşur ve sütunu doldurur; sağda her satırda bir yıl ve atıf numarası.
    left = [("sol", 50), ("sutun", 70), ("metni", 100), ("devam", 132), ("ediyor", 164), ("burada", 200), ("son", 236)]
    right = [("[12]", 320), ("Yazar", 345), ("makale", 380), ("arXiv", 420), ("2023.", 455)]
    lines = [line_of(left + right, top=100 + 14 * i) for i in range(10)]
    x, bands = detect_columns(lines, PAGE_WIDTH, min_gutter=7, cfg=config.extraction)
    assert bands


def test_offset_value_line_merges_with_its_label():
    # Hücrede dikey ortalanmış tarih etiketinden 5 pt yukarıda başlıyor: tek satır sayılmalı.
    value = line_of([("28", 332), ("Aralik", 345), ("2026", 380)], top=514.1, size=10)
    label = line_of([("Ortak", 29), ("Zorunlu", 55), ("Final", 95), ("Sinavi", 120)], top=519.1, size=9)
    nxt = line_of([("Final", 29), ("Sinavlari", 55)], top=538.7, size=10)
    merged = merge_offset_value_lines([value, label, nxt])
    assert [l.text for l in merged] == ["Ortak Zorunlu Final Sinavi 28 Aralik 2026", "Final Sinavlari"]


def test_prose_lines_and_numbered_labels_are_not_merged():
    first = line_of([("Bu", 50), ("madde", 70), ("2026", 110)], top=100)
    second = line_of([("yilinda", 50), ("uygulanir", 90)], top=114)
    # Solundaki satır rakam içeriyorsa etiket değildir; birleştirilmez.
    numbered = line_of([("Madde", 29), ("3", 60)], top=300)
    value = line_of([("5", 340), ("gun", 350)], top=296)
    merged = merge_offset_value_lines([first, second, value, numbered])
    assert [l.text for l in merged] == ["Bu madde 2026", "yilinda uygulanir", "5 gun", "Madde 3"]


def test_gutter_between_two_value_columns_is_not_a_band(config):
    # Etiketler uzun ve sütun boşluğunu kesiyor; tek aday iki tarih sütununun arası. Sol parçalar
    # tarihle bittiği için bu bant iki metin sütunu değildir.
    rows = []
    for i in range(8):
        label = [("Uzun", 30), ("etiket", 60), ("metni", 100), ("burada", 140), ("devam", 190), ("ediyor", 240), ("son", 290)]
        rows.append(line_of(label + [(f"{7 + i}", 330), ("Eylul", 345), ("2026", 378), (f"{18 + i}", 440),
                                     ("Ocak", 455), ("2027", 485)], top=100 + 22 * i))
    x, bands = detect_columns(rows, PAGE_WIDTH, min_gutter=7, cfg=config.extraction)
    assert bands == []


def _unit_calendar_pages(n_pages=4, header=("AKADEMIK FAALIYET", "GUZ YARIYILI", "BAHAR YARIYILI")):
    # Her birimin sayfası aynı şablon: farklı birim başlığı, aynı yerde aynı sütun başlığı satırı.
    pages = []
    for n in range(n_pages):
        texts = [Text(60, 30, f"BIRIM {chr(65 + n)} FAKULTESI AKADEMIK TAKVIMI", 12, bold=True),
                 Text(60, 80, header[0], 10), Text(330, 80, header[1], 10), Text(470, 80, header[2], 10)]
        rows = [("Kayit Yenileme", f"{8 + n}-15 Eylul 2025", "26 Ocak 2026"),
                ("Final Sinavlari", f"{3 + n} - 11 Ocak 2026", "1 - 12 Haziran 2026"),
                ("Butunleme Sinavlari", f"{19 + n} - 25 Ocak 2026", "15 - 21 Haziran 2026"),
                ("Ders Ekleme", "18-19 Eylul 2025", "5-6 Subat 2026")]
        for k, (label, guz, bahar) in enumerate(rows):
            top = 140 + 40 * k
            texts += [Text(40, top, label, 10), Text(320, top, guz, 10), Text(460, top, bahar, 10)]
        pages.append(Page(texts))
    return pages


def test_repeated_table_header_row_with_a_table_below_stays_on_the_page(tmp_path, config):
    doc = extract_document(make_pdf(tmp_path / "takvim.pdf", _unit_calendar_pages()), config.extraction,
                           tables=config.tables)
    for page in doc.pages:
        assert "AKADEMIK FAALIYET GUZ YARIYILI BAHAR YARIYILI" in [l.text for l in page.lines]
    assert all("GUZ YARIYILI" not in h for h in doc.header_lines)


def test_repeated_wide_header_without_a_table_is_still_removed(tmp_path, config):
    # Rakamsız, geniş boşluklu sayfa üst bilgisi: altında değer tablosu olmadığı için kenar satırıdır.
    pages = []
    for n in range(4):
        texts = [Text(40, 30, "Kurum Adi", 9), Text(250, 30, "Rapor Basligi", 9), Text(470, 30, "Bolum", 9)]
        texts += prose_lines(50, 140, WORDS[n * 7: n * 7 + 60], per_line=10)
        pages.append(Page(texts))
    doc = extract_document(make_pdf(tmp_path / "rapor.pdf", pages), config.extraction, tables=config.tables)
    for page in doc.pages:
        assert not any("Rapor Basligi" in l.text for l in page.lines)
    assert any("Rapor Basligi" in h for h in doc.header_lines)


def test_without_tables_config_header_rows_are_removed_as_before(tmp_path, config):
    doc = extract_document(make_pdf(tmp_path / "takvim.pdf", _unit_calendar_pages()), config.extraction)
    assert all("AKADEMIK FAALIYET GUZ YARIYILI BAHAR YARIYILI" not in [l.text for l in p.lines] for p in doc.pages)
