"""PDF metin çıkarımı (pdfplumber).

Sıra: kelimeler (yazı boyutuna göreli harf aralığı) → satırlar → her sayfada tekrar
eden kenar satırlarının ayıklanması → sütun tespiti ve okuma sırası → başlık işareti.
Tablolar ayrıca tespit edilmez; okuma sırasındaki satırlar olarak gelir (RAG-Plan.md).
"""

from __future__ import annotations

import logging
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Sequence

import pdfplumber
from pdfplumber.utils import extract_words

from backend.config import ExtractionConfig, TablesConfig

logger = logging.getLogger(__name__)

PageStatus = Literal["ok", "okunamayan", "bos"]
Column = Literal["tam", "sol", "sag"]

HEADING_SIZE_RATIO = 1.15
HEADING_MAX_WORDS = 14
BODY_MIN_WORDS = 6
NUMERIC_ROW_RATIO = 0.5
TITLE_SIZE_TOLERANCE = 0.5
MAX_TITLE_CHARS = 200
_BOLD_RE = re.compile(r"bold|black|heavy|semibold", re.IGNORECASE)
_DIGITS_RE = re.compile(r"\d+")
_DIGIT_RE = re.compile(r"\d")
_SPACES_RE = re.compile(r"\s+")
_NUMERIC_RE = re.compile(r"^[-+−(]?[\d.,%]*\d[\d.,%)]*$")
_TURKISH_LETTERS = frozenset("çğıöşüÇĞİÖŞÜ")
_SUBSET_PREFIX_RE = re.compile(r"^[A-Z]{6}\+")


@dataclass(frozen=True)
class Line:
    words: tuple[dict[str, Any], ...]
    column: Column = "tam"
    is_heading: bool = False

    @property
    def text(self) -> str:
        return " ".join(w["text"] for w in self.words)

    @property
    def x0(self) -> float:
        return self.words[0]["x0"]

    @property
    def x1(self) -> float:
        return self.words[-1]["x1"]

    @property
    def top(self) -> float:
        return min(w["top"] for w in self.words)

    @property
    def bottom(self) -> float:
        return max(w["bottom"] for w in self.words)

    @property
    def size(self) -> float:
        return statistics.median(w.get("size", 0.0) for w in self.words)

    @property
    def bold(self) -> bool:
        return all(_BOLD_RE.search(w.get("fontname", "")) for w in self.words)


@dataclass
class PageContent:
    page_number: int
    page_label: str | None
    status: PageStatus
    lines: list[Line]
    raw_text: str
    char_count: int
    image_count: int
    two_column: bool = False
    removed_lines: int = 0


@dataclass
class DocumentContent:
    pages: list[PageContent] = field(default_factory=list)
    # Her sayfada tekrar ettiği için gövdeden ayıklanan satırlar (harf içerenler, her biri bir kez,
    # özgün metniyle). Belge kimliği, birim, tarih gibi belge düzeyi bilgileri taşıyabilir.
    header_lines: list[str] = field(default_factory=list)
    header_page: int | None = None
    # İlk sayfadaki en büyük puntolu satır(lar); PDF meta verisinde başlık yoksa belge başlığı.
    title_line: str | None = None

    @property
    def unreadable_pages(self) -> list[int]:
        return [p.page_number for p in self.pages if p.status == "okunamayan"]

    @property
    def blank_pages(self) -> list[int]:
        return [p.page_number for p in self.pages if p.status == "bos"]

    @property
    def readable_pages(self) -> list[int]:
        return [p.page_number for p in self.pages if p.status == "ok"]

    def isolated_turkish_letters(self) -> dict[int, int]:
        """{sayfa: kelimeden ayrılmış tek Türkçe harf sayısı}; çıkarım profili için."""
        counts: dict[int, int] = {}
        for page in self.pages:
            n = sum(1 for line in page.lines for w in line.words if w["text"] in _TURKISH_LETTERS)
            if n:
                counts[page.page_number] = n
        return counts


def group_lines(words: Sequence[dict[str, Any]], tolerance: float) -> list[Line]:
    """Dikey konumu `tolerance` içinde kalan kelimeleri soldan sağa tek satırda toplar."""
    groups: list[list[dict[str, Any]]] = []
    for word in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
        if groups and abs(groups[-1][0]["top"] - word["top"]) <= tolerance:
            groups[-1].append(word)
        else:
            groups.append([word])
    return [Line(tuple(sorted(g, key=lambda w: w["x0"]))) for g in groups]


def _has_digit(words: Sequence[dict[str, Any]]) -> bool:
    return any(_DIGIT_RE.search(w["text"]) for w in words)


def merge_offset_value_lines(lines: Sequence[Line]) -> list[Line]:
    """Etiketinden birkaç punto yukarıda başlayan değer satırını etiketle tek satır yapar.

    Tablo hücresinde dikey ortalanan değer (ör. tarih) satır toleransını aşınca ayrı satır olur ve
    etiketinden önce okunur. Koşul eşiksizdir: dikeyde örtüşen, x aralıkları ayrık, solu rakamsız
    (etiket), sağı değer ifadesi olan iki satır. Değer ifadesi rakamlı bir kelimeyle başlar ve en az iki
    kelimedir ("28 Aralık 2026", "5 gün"); tek başına duran rakam (sayfa kenarı filigranı) ya da sonu
    rakamla biten düzyazı değer sayılmaz. İki sütunlu bantta birleşen satır okuma sırasında sütun
    boşluğundan yeniden bölünür (ILERLEME.md, 5. aşama 2. düzeltme turu, 1a).
    """
    ordered = sorted(lines, key=lambda l: l.top)
    partner: dict[int, int] = {}
    taken: set[int] = set()
    for i, value in enumerate(ordered):
        if len(value.words) < 2 or not _has_digit(value.words[:1]):
            continue
        best, best_overlap = None, 0.0
        for j, label in enumerate(ordered):
            if label.top >= value.bottom:
                break
            if j == i or j in taken or _has_digit(label.words) or label.x1 >= value.x0:
                continue
            overlap = min(label.bottom, value.bottom) - max(label.top, value.top)
            if overlap > best_overlap:
                best, best_overlap = j, overlap
        if best is not None and i not in taken:
            partner[best] = i
            taken.update((best, i))
    merged = []
    for j, line in enumerate(ordered):
        if j in partner:
            words = tuple(sorted(line.words + ordered[partner[j]].words, key=lambda w: w["x0"]))
            merged.append(Line(words))
        elif j not in taken:
            merged.append(line)
    return sorted(merged, key=lambda l: (round(l.top), l.x0))


def normalize_for_repeat(text: str) -> str:
    """Tekrar karşılaştırması için: küçük harf, sayılar tek işaret, boşluklar tek."""
    return _SPACES_RE.sub(" ", _DIGITS_RE.sub("#", text.lower())).strip()


EdgeKey = tuple[str, int, str]


def edge_key(line: Line, page_height: float, cfg: ExtractionConfig) -> EdgeKey | None:
    zone_height = page_height * cfg.edge_zone_ratio
    if line.top < zone_height:
        zone = "ust"
    elif line.bottom > page_height - zone_height:
        zone = "alt"
    else:
        return None
    return zone, round(line.top / cfg.repeat_position_tolerance), normalize_for_repeat(line.text)


def find_repeated_edges(
    pages: Sequence[tuple[Sequence[Line], float]], cfg: ExtractionConfig
) -> set[EdgeKey]:
    """Belgenin sayfalarının çoğunda aynı kenar konumunda tekrar eden satırların anahtarları."""
    if len(pages) < cfg.repeat_min_pages:
        return set()
    counts: Counter[EdgeKey] = Counter()
    for lines, height in pages:
        keys = {edge_key(line, height, cfg) for line in lines}
        keys.discard(None)
        counts.update(keys)  # type: ignore[arg-type]
    needed = max(2, cfg.repeat_page_ratio * len(pages))
    return {key for key, count in counts.items() if count >= needed}


LineStatus = Literal["kesiyor", "bolunmus", "sol", "sag"]


def is_numeric_row(line: Line) -> bool:
    """Kelimelerinin çoğu sayı olan satır (tablo satırı)."""
    numeric = sum(1 for w in line.words if _NUMERIC_RE.match(w["text"]))
    return numeric / len(line.words) > NUMERIC_ROW_RATIO


def line_status(line: Line, x: float, min_gutter: float) -> LineStatus:
    # Tablo satırları hücre boşluklarından sütunlara bölünmesin.
    if is_numeric_row(line):
        return "kesiyor"
    left = [w for w in line.words if w["x1"] <= x]
    right = [w for w in line.words if w["x0"] >= x]
    if len(left) + len(right) < len(line.words):
        return "kesiyor"
    if left and right:
        # Bir tarafı yalnızca sayı olan satır (etiket–değer tablosu satırı) sütun değildir.
        if all(_NUMERIC_RE.match(w["text"]) for w in left) or all(_NUMERIC_RE.match(w["text"]) for w in right):
            return "kesiyor"
        return "bolunmus" if right[0]["x0"] - left[-1]["x1"] >= min_gutter else "kesiyor"
    return "sol" if left else "sag"


def is_label_value_band(lines: Sequence[Line], x: float, cfg: ExtractionConfig) -> bool:
    """Bant iki metin sütunu değil etiket–değer tablosu mu?

    E2a'nın genellemesi (yalnızca sayı değil, "7-12 Eylül 2026" gibi değer ifadeleri). İki durumda tablo:
    - sol parçaların çoğu bir değerle bitiyor: bant iki değer sütununun arasından geçiyor;
    - sağ parçaların çoğu rakam içeriyor ve sol taraf kısa etiketlerden oluşuyor (iki yana yaslı
      düzyazı sütunu doldurur, etiketler doldurmaz).
    Eşikler teşhis ölçümünden (ILERLEME.md, 5. aşama 2. düzeltme turu, 1a).
    """
    lefts = [ws for ws in ([w for w in line.words if w["x1"] <= x] for line in lines) if ws]
    rights = [ws for ws in ([w for w in line.words if w["x0"] >= x] for line in lines) if ws]
    if not lefts or not rights:
        return False
    if sum(_has_digit(ws[-1:]) for ws in lefts) / len(lefts) >= cfg.table_band_min_value_ratio:
        return True
    if sum(_has_digit(ws) for ws in rights) / len(rights) < cfg.table_band_min_value_ratio:
        return False
    left_min = min(ws[0]["x0"] for ws in lefts)
    width = (max(ws[-1]["x1"] for ws in lefts) - left_min) or 1.0
    fill = statistics.median((ws[-1]["x1"] - left_min) / width for ws in lefts)
    return fill <= cfg.table_band_max_left_fill


def _bands_at(
    lines: Sequence[Line], x: float, min_gutter: float, cfg: ExtractionConfig
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """(iki sütunlu bantlar, etiket–değer tablosu olduğu için bant sayılmayan aralıklar)."""
    statuses = [line_status(line, x, min_gutter) for line in lines] + ["kesiyor"]
    bands: list[tuple[int, int]] = []
    tables: list[tuple[int, int]] = []
    start: int | None = None
    for i, status in enumerate(statuses):
        if status != "kesiyor" and start is None:
            start = i
        elif status == "kesiyor" and start is not None:
            segment = statuses[start:i]
            left = sum(1 for s in segment if s in ("sol", "bolunmus"))
            right = sum(1 for s in segment if s in ("sag", "bolunmus"))
            if (
                len(segment) >= cfg.column_min_band_lines
                and left >= cfg.column_min_side_lines
                and right >= cfg.column_min_side_lines
            ):
                if is_label_value_band(lines[start:i], x, cfg):
                    tables.append((start, i))
                else:
                    bands.append((start, i))
            start = None
    return bands, tables


def detect_columns(
    lines: Sequence[Line],
    page_width: float,
    min_gutter: float,
    cfg: ExtractionConfig,
    x_range: tuple[float, float] | None = None,
) -> tuple[float | None, list[tuple[int, int]]]:
    """İki sütunlu bantları ve sütun boşluğunun x konumunu bulur.

    Bant: aday x'i hiçbir satırın kesmediği, iki yanında da yeterli satır olan ardışık
    satırlar. En çok satırı kapsayan x seçilir; eşitlikte sayfa ortasına yakın olan.
    """
    best: tuple[int, float | None, list[tuple[int, int]]] = (0, None, [])
    low, high = x_range or (page_width * cfg.gutter_min_x_ratio, page_width * cfg.gutter_max_x_ratio)
    # Bir x'te etiket–değer tablosu sayılan satırlar başka bir x'te de iki sütun sayılmaz.
    in_table: set[int] = set()
    candidates = []
    x = low
    while x <= high:
        bands, tables = _bands_at(lines, x, min_gutter, cfg)
        in_table.update(i for start, end in tables for i in range(start, end))
        candidates.append((x, bands))
        x += 2
    for x, all_bands in candidates:
        bands = [(start, end) for start, end in all_bands if not in_table.intersection(range(start, end))]
        covered = sum(end - start for start, end in bands)
        if covered and (
            covered > best[0]
            or (covered == best[0] and abs(x - page_width / 2) < abs(best[1] - page_width / 2))  # type: ignore[operator]
        ):
            best = (covered, x, bands)
    return best[1], best[2]


def order_lines(lines: Sequence[Line], x: float | None, bands: Sequence[tuple[int, int]]) -> list[Line]:
    """Bant içinde önce sol, sonra sağ sütunu; bant dışında satırları olduğu gibi verir."""
    if x is None:
        return list(lines)
    band_end = dict(bands)
    ordered: list[Line] = []
    i = 0
    while i < len(lines):
        if i in band_end:
            end = band_end[i]
            for column in ("sol", "sag"):
                for line in lines[i:end]:
                    words = tuple(
                        w for w in line.words if (w["x1"] <= x if column == "sol" else w["x0"] >= x)
                    )
                    if words:
                        ordered.append(Line(words, column=column))  # type: ignore[arg-type]
            i = end
        else:
            ordered.append(lines[i])
            i += 1
    return ordered


def body_style(lines: Sequence[Line]) -> tuple[float, bool]:
    """Gövde yazısının boyutu (karakter ağırlıklı en yaygın) ve kalın olup olmadığı.

    Belgenin tamamı üzerinden hesaplanır; tek sayfada dipnot gibi küçük yazılar baskın olabilir.
    """
    sizes: Counter[float] = Counter()
    bold: Counter[bool] = Counter()
    # Liste, isim ve tablo satırları gibi kısa satırlar gövde yazısını temsil etmez.
    prose = [line for line in lines if len(line.words) >= BODY_MIN_WORDS] or list(lines)
    for line in prose:
        for w in line.words:
            sizes[round(w.get("size", 0.0), 1)] += len(w["text"])
    for line in prose:
        bold[line.bold] += len(line.text)
    if not sizes:
        return 0.0, False
    return sizes.most_common(1)[0][0], bold.most_common(1)[0][0]


def mark_headings(lines: Sequence[Line], body_size: float, body_bold: bool) -> list[Line]:
    """Gövde yazısından belirgin büyük ya da (gövde kalın değilken) kalın kısa satırlar başlıktır."""
    marked = []
    for line in lines:
        short = len(line.words) <= HEADING_MAX_WORDS and any(c.isalpha() for c in line.text)
        bigger = line.size >= body_size * HEADING_SIZE_RATIO
        bolder = line.bold and not body_bold
        marked.append(replace(line, is_heading=short and (bigger or bolder)))
    return marked


def _document_gutters(
    raw_pages: Sequence[tuple[Any, list[Line], int, int]],
    repeated: set[EdgeKey],
    cfg: ExtractionConfig,
    keep: set[int] = frozenset(),
) -> tuple[list[float], list[tuple[float, float] | None]]:
    """Sayfa başına en küçük sütun boşluğu ve sütun boşluğunun aranacağı x aralığı.

    İki sütunlu bir belgede sütun boşluğu her sayfada aynı yerdedir. Önce her sayfada
    serbest arama yapılır; bulunan konumların ortancası belgenin sütun boşluğu sayılır ve
    sayfalar yalnızca onun yakınında yeniden aranır. Böylece tam genişlikteki bir tablonun
    hücre boşluğu sütun sanılmaz.
    """
    min_gutters: list[float] = []
    found: list[float] = []
    for page, lines, _, _ in raw_pages:
        sizes = sorted(c["size"] for c in page.chars) or [10.0]
        min_gutter = cfg.gutter_font_ratio * sizes[len(sizes) // 2]
        min_gutters.append(min_gutter)
        kept = [line for line in lines if id(line) in keep or edge_key(line, page.height, cfg) not in repeated]
        x, bands = detect_columns(kept, page.width, min_gutter, cfg)
        if bands and x is not None:
            found.append(x)
    if not found:
        return min_gutters, [None] * len(raw_pages)
    center = statistics.median(found)
    window = (center - cfg.column_gutter_tolerance, center + cfg.column_gutter_tolerance)
    return min_gutters, [window] * len(raw_pages)


def largest_font_title(lines: Sequence[Line]) -> str | None:
    """En büyük puntolu, harf içeren ilk satır ve hemen ardından gelen aynı puntolu satırlar."""
    candidates = [line for line in lines if any(ch.isalpha() for ch in line.text)]
    if not candidates:
        return None
    biggest = max(line.size for line in candidates)
    ordered = sorted(candidates, key=lambda line: line.top)
    start = next(i for i, line in enumerate(ordered) if line.size >= biggest - TITLE_SIZE_TOLERANCE)
    parts = []
    for line in ordered[start:]:
        if line.size < biggest - TITLE_SIZE_TOLERANCE:
            break
        parts.append(line.text)
    return " ".join(" ".join(parts).split())[:MAX_TITLE_CHARS] or None


def base_font_name(name: str) -> str:
    """Gömülü font alt kümesinin 6 harfli önekini atar: "ABCDEF+Arial" → "Arial"."""
    return _SUBSET_PREFIX_RE.sub("", name)


def _page_words(page: Any, cfg: ExtractionConfig) -> list[dict[str, Any]]:
    # Bazı dışa aktarıcılar Türkçe harfleri aynı fontun ayrı bir alt kümesine koyar; ham font adı
    # kelime ayırıcı sayılırsa "Çal ı ş ma" gibi kelimeler harf harf bölünür. Kalın/normal ayrımı
    # (taban font adı) korunur.
    chars = [{**c, "fontname": base_font_name(c.get("fontname", ""))} for c in page.chars]
    return extract_words(
        chars, x_tolerance_ratio=cfg.x_tolerance_ratio, extra_attrs=["size", "fontname"]
    )


def table_header_lines(lines: Sequence[Line], candidates: Sequence[Line], tables: TablesConfig) -> set[int]:
    """Adaylardan, sayfada altında değer tablosu oluşan başlık satırları (kimlikleri).

    Aynı şablonlu birçok tablonun sayfa başındaki sütun başlığı satırı her sayfada aynı yerde durduğu için
    tekrar eden üst bilgi sanılıyordu; satır silinince tablo hiç tanınmıyordu (5. aşama 3. düzeltme turu, A).
    Yalnızca 1c'nin başlık satırı tanımına uyan ve gerçekten bir değer tablosu başlatan satırlar ayrılır;
    altında tablo olmayan geniş boşluklu üst bilgi satırı kenar satırı olarak kalır.
    """
    from backend.rag.tables import CELL_GAP_RATIO, _header_row, analyze_value_tables

    heads = {id(line) for line in candidates if _header_row(line, CELL_GAP_RATIO * (line.size or 10.0), tables)}
    if not heads:
        return set()
    return heads & {id(table.first_line) for table in analyze_value_tables(lines, tables)}


def extract_document(
    path: Path, cfg: ExtractionConfig, page_labels: Sequence[str] | None = None,
    tables: TablesConfig | None = None,
) -> DocumentContent:
    raw_pages: list[tuple[Any, list[Line], int, int]] = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            lines = merge_offset_value_lines(group_lines(_page_words(page, cfg), cfg.line_tolerance))
            raw_pages.append((page, lines, len(page.chars), len(page.images)))

        repeated = find_repeated_edges(
            [(lines, page.height) for page, lines, _, _ in raw_pages], cfg
        )
        keep: set[int] = set()
        if tables is not None:
            for page, lines, _, _ in raw_pages:
                candidates = [line for line in lines if edge_key(line, page.height, cfg) in repeated]
                keep |= table_header_lines(lines, candidates, tables)

        body_size, body_bold = body_style([line for _, lines, _, _ in raw_pages for line in lines])
        min_gutters, gutter_ranges = _document_gutters(raw_pages, repeated, cfg, keep)
        content = DocumentContent()
        if raw_pages:
            content.title_line = largest_font_title(raw_pages[0][1])
        seen_headers: set[str] = set()
        for index, (page, lines, char_count, image_count) in enumerate(raw_pages):
            number = index + 1
            label = page_labels[index] if page_labels and index < len(page_labels) else None
            if char_count < cfg.min_page_chars:
                status: PageStatus = "okunamayan" if image_count else "bos"
            else:
                status = "ok"

            keys = [None if id(line) in keep else edge_key(line, page.height, cfg) for line in lines]
            kept = [line for line, key in zip(lines, keys) if key not in repeated]
            head = [line for line, key in zip(lines, keys) if key in repeated and key[0] == "ust"]
            foot = [line for line, key in zip(lines, keys) if key in repeated and key[0] == "alt"]
            for line in [*head, *foot]:
                normalized = normalize_for_repeat(line.text)
                if normalized not in seen_headers and any(ch.isalpha() for ch in line.text):
                    seen_headers.add(normalized)
                    content.header_lines.append(line.text)
                    content.header_page = content.header_page or number

            gutter_x, bands = detect_columns(
                kept, page.width, min_gutters[index], cfg, gutter_ranges[index]
            )
            ordered = mark_headings(order_lines(kept, gutter_x, bands), body_size, body_bold)

            raw_text = "\n".join(line.text for line in [*head, *ordered, *foot])
            content.pages.append(
                PageContent(
                    page_number=number,
                    page_label=label,
                    status=status,
                    lines=ordered,
                    raw_text=raw_text,
                    char_count=char_count,
                    image_count=image_count,
                    two_column=bool(bands),
                    removed_lines=len(lines) - len(kept),
                )
            )
    logger.info(
        "çıkarım tamam path=%s sayfa=%d okunamayan=%s bos=%s iki_sutun=%d",
        path.name,
        len(content.pages),
        content.unreadable_pages,
        content.blank_pages,
        sum(p.two_column for p in content.pages),
    )
    return content
