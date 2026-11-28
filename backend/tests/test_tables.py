import dataclasses

from backend.rag.chunking import Chunker
from backend.rag.extract import DocumentContent, Line, PageContent
from backend.rag.tables import analyze_tables, detect_unit, is_data_row

SIZE = 9.0
CHAR = SIZE * 0.5


def text(t, x0, top):
    return {"text": t, "x0": x0, "x1": x0 + len(t) * CHAR, "top": top, "bottom": top + SIZE,
            "size": SIZE, "fontname": "Helvetica"}


def right(t, x1, top):
    """Sağa yaslı hücre."""
    return {"text": t, "x0": x1 - len(t) * CHAR, "x1": x1, "top": top, "bottom": top + SIZE,
            "size": SIZE, "fontname": "Helvetica"}


def words(phrase, x0, top):
    out, x = [], x0
    for token in phrase.split():
        out.append(text(token, x, top))
        x += len(token) * CHAR + 3
    return out


def line(*parts, column="tam"):
    flat = sorted((w for part in parts for w in (part if isinstance(part, list) else [part])),
                  key=lambda w: w["x0"])
    return Line(tuple(flat), column=column)


COLS = (300, 400, 500)  # sütunların sağ kenarı


def row(label, values, top, cols=COLS):
    cells = [right(v, x1, top) for v, x1 in zip(values, cols) if v is not None]
    return line(words(label, 50, top), cells)


def balance_sheet(top=100, header=True, extra_rows=()):
    lines = []
    if header:
        lines.append(line(words("Cari", 270, top), words("Onceki", 360, top), words("Yil", 470, top)))
        lines.append(line(words("Donem", 265, top + 12), words("Donem", 365, top + 12), words("Tahmin", 455, top + 12)))
    rows = [("Nakit", ["528.792", "721.669", "800.000"]),
            ("Ticari Alacaklar", ["395.111", "734.212", "700.000"]),
            ("TOPLAM VARLIKLAR", ["42.582.469", "43.709.703", "44.000.000"]),
            *extra_rows]
    for i, (label, values) in enumerate(rows):
        lines.append(row(label, values, top + 30 + 20 * i))
    return lines


def analyze(lines, cfg, hint=()):
    return analyze_tables(lines, cfg.tables, hint)


def test_numbers_inside_prose_are_not_table_rows():
    prose = line(words("Rapor 30 Haziran 2026 tarihinde 2 kez guncellendi", 50, 100))
    assert not is_data_row(prose)
    assert is_data_row(row("Nakit", ["528.792", "721.669"], 100))
    assert not is_data_row(row("Nakit", ["528.792", "721.669"], 100).__class__(
        row("Nakit", ["528.792", "721.669"], 100).words, column="sol"))


def test_multiline_headers_are_joined_and_rows_rewritten(config):
    lines = balance_sheet()
    [table] = analyze(lines, config)
    assert table.transformed, table.reason
    assert table.headers == ["Cari Donem", "Onceki Donem", "Yil Tahmin"]
    total = next(l for l in lines if l.text.startswith("TOPLAM"))
    assert table.model_lines[id(total)] == \
        "TOPLAM VARLIKLAR | Cari Donem: 42.582.469 | Onceki Donem: 43.709.703 | Yil Tahmin: 44.000.000"
    # İlk başlık satırı tablonun özetini taşır, diğer başlık satırları model metninden çıkar.
    assert table.model_lines[id(lines[0])].startswith("Sütunlar: Cari Donem | Onceki Donem")
    assert table.model_lines[id(lines[1])] == ""


def test_spanning_header_is_combined_with_sub_headers(config):
    top = 100
    # 1. sütunun solundan 2. sütunun sağına uzanan, kelimeleri eşit aralıklı üst başlık.
    lines = [line(words("Sinirli Denetimden Gecmis Donem", 262, top)),
             line(words("2026", 280, top + 12), words("2025", 380, top + 12), words("Not", 480, top + 12))]
    lines += [row(label, values, top + 40 + 20 * i) for i, (label, values) in enumerate(
        [("Hasilat", ["1.312.125", "1.055.773", "16"]), ("Gider", ["(370.499)", "(280.498)", "17"]),
         ("Kar", ["941.626", "775.274", "18"])])]
    [table] = analyze(lines, config)
    assert table.transformed, table.reason
    assert table.headers == ["Sinirli Denetimden Gecmis Donem / 2026", "Sinirli Denetimden Gecmis Donem / 2025",
                             "Not"]


def test_ambiguous_spanning_header_falls_back_to_raw_rows(config):
    top = 100
    # Üst başlık 1. sütunun ortasından sonra başlıyor, 2. sütuna uzanıyor: kapsadığı sütunlar kesin değil.
    lines = [line(words("Denetimden Gecmis Tutar", 290, top)),
             line(words("2026", 280, top + 12), words("2025", 380, top + 12), words("Not", 480, top + 12))]
    lines += [row(f"Kalem{i}", ["1.000", "2.000", "3"], top + 40 + 20 * i) for i in range(3)]
    [table] = analyze(lines, config)
    assert not table.transformed
    assert table.reason == "üst başlığın kapsadığı sütunlar belirsiz"
    assert all(v == lines[0].text or k != id(lines[0]) for k, v in table.model_lines.items())


def test_empty_cell_is_omitted_not_shifted(config):
    lines = balance_sheet(extra_rows=[("Stoklar", ["181.817", None, "190.000"])])
    [table] = analyze(lines, config)
    stok = next(l for l in lines if l.text.startswith("Stoklar"))
    assert table.model_lines[id(stok)] == "Stoklar | Cari Donem: 181.817 | Yil Tahmin: 190.000"


def test_shifted_cell_is_merged_into_nearest_row_missing_that_column(config):
    lines = balance_sheet(extra_rows=[("Hasilat", ["1.312.125", "664.781", None])])
    hasilat = lines[-1]
    shifted = line(right("509.764", COLS[2], hasilat.top - 6))  # hücre satırın biraz üstüne kaymış
    lines.insert(len(lines) - 1, shifted)
    [table] = analyze(lines, config)
    assert table.transformed, table.reason
    assert table.model_lines[id(shifted)] == ""
    assert table.model_lines[id(hasilat)].endswith("Yil Tahmin: 509.764")


def test_misaligned_columns_fall_back_to_raw_rows(config):
    top = 100
    lines = [line(words("Ozet Tablo Basligi", 300, top))]
    # Değerler hizasız: her satırda farklı konumda.
    for i, (a, b) in enumerate([(250, 330), (290, 410), (330, 470)]):
        lines.append(line(words(f"Kalem{i}", 50, top + 20 + 20 * i), right("1.000", a, top + 20 + 20 * i),
                          right("2.000", b, top + 20 + 20 * i)))
    [table] = analyze(lines, config)
    assert not table.transformed
    assert table.reason == "sütunlar hizadan belirlenemedi"
    assert all(id(l) not in table.model_lines for l in lines[1:])


def test_unit_from_document_header_is_written_into_amount_column_headers(config):
    lines = balance_sheet()
    [table] = analyze(lines, config, hint=["ORNEK A.S.", "Sunum Para Birimi 1.000 TL"])
    assert table.unit == "bin TL"
    assert table.headers[0] == "Cari Donem (bin TL)"
    assert "Cari Donem (bin TL)" in table.prefix
    assert detect_unit(["(Tutarlar aksi belirtilmedikçe Türk Lirası (“TL”) olarak ifade edilmiştir.)"]) == "TL"
    assert detect_unit(["in thousands of USD"]) == "thousand USD"
    assert detect_unit(["Rapor metni"]) is None


def test_year_header_row_with_label_becomes_header(config):
    top = 100
    lines = [line(words("Dipnot", 50, top), right("2026", COLS[0], top), right("2025", COLS[1], top))]
    lines += [row(f"Kalem{i}", [f"{i + 1}.000", f"{i + 2}.000"], top + 20 + 20 * i, COLS[:2]) for i in range(3)]
    [table] = analyze(lines, config)
    assert table.transformed, table.reason
    assert table.headers == ["2026", "2025"]


def test_chunk_keeps_display_text_and_repeats_table_prefix(config):
    lines = balance_sheet(extra_rows=[(f"Kalem {i}", [f"{i}.111", f"{i}.222", f"{i}.333"]) for i in range(20)])
    page = PageContent(1, None, "ok", lines, "\n".join(l.text for l in lines), 1000, 0)
    count_words = lambda s: len(s.split()) + 3
    chunker = Chunker(dataclasses.replace(config.chunking, max_tokens=80), config.extraction, count_words,
                      config.tables)
    chunks = chunker.chunk_document(DocumentContent([page]))
    assert len(chunks) > 1 and chunker.tables[0].transformed
    joined_display = "\n".join(c.text for c in chunks)
    assert "TOPLAM VARLIKLAR 42.582.469 43.709.703 44.000.000" in joined_display
    assert all(c.model_text.startswith("Sütunlar: Cari Donem") for c in chunks)
    assert any("TOPLAM VARLIKLAR | Cari Donem: 42.582.469" in c.model_text for c in chunks)
    assert all("|" not in c.text for c in chunks)
    assert {c.table_key for c in chunks} == {"1:0"}


def test_tables_are_ignored_without_config(config):
    page = PageContent(1, None, "ok", balance_sheet(), "", 1000, 0)
    chunks = Chunker(config.chunking, config.extraction, lambda s: len(s.split())).chunk_document(
        DocumentContent([page]))
    assert all(c.model_text == c.text for c in chunks)


def _calendar_table(top=100):
    from backend.rag.tables import analyze_value_tables  # noqa: F401

    lines = [line(words("AKADEMIK FAALIYET", 60, top), words("GUZ YARIYILI", 330, top), words("BAHAR YARIYILI", 470, top))]
    rows = [("Kayit Yenileme", "7-12 Eylul 2026", "18 Ocak - 23 Ocak 2027"),
            ("Final Sinavlari", "26 Aralik 2026 - 03 Ocak 2027", "24 Mayis - 01 Haziran 2027"),
            ("Butunleme Sinavlari", "09 - 17 Ocak 2027", "07 - 15 Haziran 2027"),
            ("Ders Programi Son Tarih", "31 Agustos 2026", None)]
    for k, (label, guz, bahar) in enumerate(rows):
        parts = [words(label, 30, top + 20 * (k + 1)), words(guz, 305, top + 20 * (k + 1))]
        if bahar:
            parts.append(words(bahar, 445, top + 20 * (k + 1)))
        lines.append(line(*parts))
    lines.append(line(words("* Bu sinav Yabanci Diller tarafindan yapilacaktir.", 40, top + 120)))
    return lines


def test_value_table_rows_get_column_headers(config):
    from backend.rag.tables import analyze_value_tables

    lines = _calendar_table()
    [table] = analyze_value_tables(lines, config.tables)
    assert table.prefix == "Tablo: AKADEMIK FAALIYET | Sütunlar: GUZ YARIYILI | BAHAR YARIYILI"
    assert table.model_lines[id(lines[2])] == (
        "Final Sinavlari | GUZ YARIYILI: 26 Aralik 2026 - 03 Ocak 2027 | BAHAR YARIYILI: 24 Mayis - 01 Haziran 2027")
    assert table.model_lines[id(lines[4])] == "Ders Programi Son Tarih | GUZ YARIYILI: 31 Agustos 2026"
    assert lines[5] not in table.lines  # dipnot tabloya girmez


def test_value_table_needs_a_header_row_and_skips_claimed_lines(config):
    from backend.rag.tables import analyze_value_tables

    lines = _calendar_table()
    assert analyze_value_tables(lines[1:], config.tables) == []
    assert analyze_value_tables(lines, config.tables, skip={id(l) for l in lines}) == []


def test_prose_with_dates_is_not_a_value_table(config):
    from backend.rag.tables import analyze_value_tables

    prose = [line(words(f"Rapor 30 Haziran 2026 tarihinde yayimlandi ve uygulama {k} ay surdu", 50, 100 + 14 * k))
             for k in range(6)]
    assert analyze_value_tables(prose, config.tables) == []


def test_numeric_tables_are_unchanged_by_value_tables(config):
    lines = balance_sheet()
    before = analyze(lines, config)
    doc = DocumentContent([PageContent(1, None, "ok", lines, "", 1000, 0)])
    chunker = Chunker(config.chunking, config.extraction, lambda t: len(t.split()), config.tables)
    chunker.chunk_document(doc)
    assert [t.prefix for t in chunker.tables] == [t.prefix for t in before]


def _heading(t, x0, top, size=12.0):
    return Line(tuple(text(w, x0 + i * 60, top) | {"size": size} for i, w in enumerate(t.split())), is_heading=True)


def test_value_tables_carry_their_unit_context(config):
    from backend.rag.tables import analyze_value_tables

    page = [_heading("BIRIM HUKUK TAKVIMI", 60, 20), _heading("DOKTORA PROGRAMI", 60, 40)]
    first = _calendar_table(top=70)
    second = _calendar_table(top=300)
    lines = page + first + [_heading("TEZSIZ PROGRAM", 60, 280)] + second
    tables = analyze_value_tables(lines, config.tables)
    assert [t.prefix for t in tables] == [
        "Tablo: BIRIM HUKUK TAKVIMI DOKTORA PROGRAMI / AKADEMIK FAALIYET | Sütunlar: GUZ YARIYILI | BAHAR YARIYILI",
        "Tablo: BIRIM HUKUK TAKVIMI / TEZSIZ PROGRAM / AKADEMIK FAALIYET | Sütunlar: GUZ YARIYILI | BAHAR YARIYILI",
    ]


def test_value_table_context_length_comes_from_config(config):
    from backend.rag.tables import analyze_value_tables

    cfg = dataclasses.replace(config.tables, context_max_chars=10)
    lines = [_heading("BIRIM HUKUK TAKVIMI", 60, 20)] + _calendar_table(top=70)
    [table] = analyze_value_tables(lines, cfg)
    assert table.prefix.startswith("Tablo: BIRIM HUKU / AKADEMIK FAALIYET")


def test_value_table_context_reaches_every_chunk_but_not_the_display(config):
    lines = [_heading("BIRIM HUKUK TAKVIMI", 60, 20)] + _calendar_table(top=70)
    doc = DocumentContent([PageContent(1, None, "ok", lines, "", 1000, 0)])
    chunking = dataclasses.replace(config.chunking, max_tokens=40, overlap_tokens=5)
    chunks = Chunker(chunking, config.extraction, lambda t: len(t.split()), config.tables).chunk_document(doc)
    table_chunks = [c for c in chunks if c.table_key]
    assert len(table_chunks) >= 2
    for chunk in table_chunks:
        assert "Tablo: BIRIM HUKUK TAKVIMI / AKADEMIK FAALIYET" in chunk.model_text
        assert "Tablo:" not in chunk.text
