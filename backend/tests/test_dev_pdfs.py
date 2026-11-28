"""Geliştirme PDF'lerinde (TEST-PDFLER, git dışında) çıkarım davranışı: pytest -m integration"""

from pathlib import Path

import pytest

from backend.config import PROJECT_ROOT
from backend.rag.chunking import split_blocks
from backend.rag.extract import extract_document
from backend.rag.pdf_check import check_pdf

PDF_DIR = PROJECT_ROOT / "TEST-PDFLER"
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not PDF_DIR.is_dir(), reason="TEST-PDFLER klasörü yok"),
]


def pdf(prefix: str) -> Path:
    matches = sorted(PDF_DIR.glob(prefix + "*.pdf"))
    if not matches:
        pytest.skip(f"{prefix}* bulunamadı")
    return matches[0]


def body_text(page) -> str:
    return "\n".join(line.text for line in page.lines)


def test_scanned_tcmb_report_has_no_readable_page(real_config):
    doc = extract_document(pdf("TCMB"), real_config.extraction)
    assert doc.readable_pages == []
    assert len(doc.unreadable_pages) == len(doc.pages) == 45


def test_letter_footer_and_signature_removed_from_index_text(real_config):
    doc = extract_document(pdf("Beklentiler"), real_config.extraction)
    for page in doc.pages:
        text = body_text(page)
        assert "Belge Doğrulama Kodu" not in text
        assert "elektronik imza" not in text
        assert "Belge Doğrulama Kodu" in page.raw_text


def test_policy_header_table_and_footer_removed(real_config):
    doc = extract_document(pdf("SNU"), real_config.extraction)
    for page in doc.pages:
        text = body_text(page)
        assert "Doküman Kodu" not in text
        assert "Sayfa No" not in text
    assert "Amaç ve Kapsam" in body_text(doc.pages[0])


def test_two_column_pages_detected_only_where_expected(real_config):
    cfg = real_config.extraction
    assert extract_document(pdf("Gedik"), cfg).pages[0].two_column
    findings = extract_document(pdf("2025.findings"), cfg)
    assert sum(p.two_column for p in findings.pages) >= 15
    for single in ("Beklentiler", "SNU", "salih"):
        assert not any(p.two_column for p in extract_document(pdf(single), cfg).pages), single


def test_english_paper_words_are_not_glued(real_config):
    doc = extract_document(pdf("Evaluating"), real_config.extraction)
    words = " ".join(body_text(p) for p in doc.pages).split()
    long_words = [w for w in words if len(w) >= 25 and "/" not in w and "@" not in w]
    assert len(long_words) / len(words) < 0.005


def test_full_width_tables_stay_whole_with_their_captions(real_config):
    page = extract_document(pdf("Evaluating"), real_config.extraction).pages[4]
    blocks = split_blocks(page.lines, real_config.extraction.block_gap_ratio)
    captions = {b.caption[0].text: b for b in blocks if b.caption}
    for name in ("Table 2", "Table 3", "Table 4", "Table 5"):
        assert name in captions, name
        assert any("Human Judgement" in line.text for line in captions[name].lines), name


def test_caption_below_table_attaches_to_table_not_paragraph(real_config):
    page = extract_document(pdf("2025.findings"), real_config.extraction).pages[4]
    blocks = split_blocks(page.lines, real_config.extraction.block_gap_ratio)
    table = next(b for b in blocks if b.caption and b.caption[0].text.startswith("Table 1"))
    assert any("TriviaQA" in line.text for line in table.lines)
    assert not any("ConsJudge Training" in line.text for line in table.lines)


def test_blank_back_cover_does_not_make_document_partial(real_config):
    doc = extract_document(pdf("salih"), real_config.extraction)
    assert doc.blank_pages == [33]
    assert doc.unreadable_pages == []


def test_no_dev_pdf_has_page_labels():
    # G18 sorusundaki basılı sayfa numarası PDF bilgisinden alınamıyor; yalnızca fiziksel sayfa var.
    for path in PDF_DIR.glob("*.pdf"):
        assert check_pdf(path).page_labels is None, path.name
