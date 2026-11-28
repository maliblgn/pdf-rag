from pypdf import PdfWriter

from backend.rag.pdf_check import check_pdf
from backend.tests.pdf_factory import Page, Text, make_pdf


def test_valid_pdf(tmp_path):
    path = make_pdf(tmp_path / "a.pdf", [Page([Text(72, 72, "Merhaba")]), Page()])
    result = check_pdf(path)
    assert result.status == "ok"
    assert result.page_count == 2
    assert result.page_labels is None


def _encrypted(tmp_path, user_password: str):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt(user_password=user_password, owner_password="sahip")
    path = tmp_path / "sifreli.pdf"
    with path.open("wb") as f:
        writer.write(f)
    return path


def test_password_protected_pdf_is_reported(tmp_path):
    result = check_pdf(_encrypted(tmp_path, "gizli"))
    assert result.status == "sifreli"
    assert "parola" in result.error


def test_owner_password_only_pdf_is_readable(tmp_path):
    assert check_pdf(_encrypted(tmp_path, "")).status == "ok"


def test_garbage_file_is_corrupt(tmp_path):
    path = tmp_path / "bozuk.pdf"
    path.write_bytes(b"%PDF-1.4\nbu bir pdf degil")
    assert check_pdf(path).status == "bozuk"


def test_truncated_pdf_is_corrupt(tmp_path):
    good = make_pdf(tmp_path / "iyi.pdf", [Page([Text(72, 72, "Merhaba")])])
    path = tmp_path / "kesik.pdf"
    path.write_bytes(good.read_bytes()[:60])
    assert check_pdf(path).status == "bozuk"


def test_page_labels_are_returned_when_present(tmp_path):
    writer = PdfWriter()
    for _ in range(3):
        writer.add_blank_page(width=200, height=200)
    writer.set_page_label(0, 0, style="/r")
    writer.set_page_label(1, 2, style="/D")
    path = tmp_path / "etiket.pdf"
    with path.open("wb") as f:
        writer.write(f)
    assert check_pdf(path).page_labels == ["i", "1", "2"]


def test_metadata_title_is_returned(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_metadata({"/Title": "  Ulastirma   Politika Belgesi "})
    path = tmp_path / "baslik.pdf"
    with path.open("wb") as f:
        writer.write(f)
    assert check_pdf(path).title == "Ulastirma Politika Belgesi"
    assert check_pdf(make_pdf(tmp_path / "yok.pdf", [Page([Text(72, 72, "Merhaba")])])).title is None
