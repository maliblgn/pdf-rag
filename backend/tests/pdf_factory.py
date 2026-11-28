"""Testler için küçük PDF üretici: metni verilen konuma yazar, istenirse resim ekler.

Standart Helvetica (WinAnsi) kullanıldığı için metin cp1252 ile yazılabilen karakterlerle
sınırlıdır; Türkçe normalizasyon ayrıca dize düzeyinde sınanır.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PAGE_WIDTH = 595
PAGE_HEIGHT = 842


@dataclass
class Text:
    x: float
    top: float
    text: str
    size: float = 10
    bold: bool = False


@dataclass
class Page:
    texts: list[Text] = field(default_factory=list)
    images: list[tuple[float, float, float, float]] = field(default_factory=list)  # x, top, w, h


def _escape(text: str) -> bytes:
    raw = text.encode("cp1252")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def _content(page: Page) -> bytes:
    parts: list[bytes] = []
    for t in page.texts:
        font = b"/F2" if t.bold else b"/F1"
        baseline = PAGE_HEIGHT - t.top - t.size
        parts.append(
            b"BT " + font + b" %.2f Tf %.2f %.2f Td (" % (t.size, t.x, baseline)
            + _escape(t.text)
            + b") Tj ET"
        )
    for x, top, w, h in page.images:
        parts.append(b"q %.2f 0 0 %.2f %.2f %.2f cm /Im1 Do Q" % (w, h, x, PAGE_HEIGHT - top - h))
    return b"\n".join(parts)


def make_pdf(path: Path, pages: list[Page]) -> Path:
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_regular = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    font_bold = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    image = add(
        b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray"
        b" /BitsPerComponent 8 /Length 1 >>\nstream\n\x80\nendstream"
    )
    pages_id = len(objects) + 1
    objects.append(b"")  # sayfalar düğümü sonra doldurulur
    page_ids: list[int] = []
    for page in pages:
        content = _content(page)
        content_id = add(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
        page_ids.append(
            add(
                b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %d %d] /Contents %d 0 R"
                b" /Resources << /Font << /F1 %d 0 R /F2 %d 0 R >> /XObject << /Im1 %d 0 R >> >> >>"
                % (pages_id, PAGE_WIDTH, PAGE_HEIGHT, content_id, font_regular, font_bold, image)
            )
        )
    kids = b" ".join(b"%d 0 R" % pid for pid in page_ids)
    objects[pages_id - 1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(page_ids))
    catalog = add(b"<< /Type /Catalog /Pages %d 0 R >>" % pages_id)

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        catalog,
        xref,
    )
    path.write_bytes(bytes(out))
    return path


def prose_lines(x: float, top: float, words: list[str], per_line: int, size: float = 10,
                leading: float = 14) -> list[Text]:
    """Kelimeleri satır başına `per_line` kelimelik satırlara dizer."""
    lines = [words[i:i + per_line] for i in range(0, len(words), per_line)]
    return [Text(x, top + i * leading, " ".join(line), size) for i, line in enumerate(lines)]
