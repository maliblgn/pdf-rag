"""Tablo bölgeleri: sütunlar konumdan kesin çıkarılabiliyorsa satırları "etiket | sütun başlığı: değer"
biçiminde yazar (model, kelime araması ve embedding metni için); gösterilen metin değişmez.

Yalnızca tam genişlikteki satırlara bakılır (iki sütunlu sayfa metni etkilenmez). Bir bölge, aralarında
büyük boşluk olmayan ve en az `min_data_rows` sayısal satır içeren satırlardır. Sütunlar sayısal
hücrelerin sağ kenar hizasından kümelenir. Başlık parçaları ve birden çok sütunu kapsayan üst başlıklar
konumlarına göre sütunlara bağlanır. Herhangi bir adım kesin değilse (sütun kümelenemiyor, bir hücre ya
da başlık iki sütun arasında kalıyor, bir sütunun başlığı yok, üst başlığın kapsadığı sütunlar belirsiz)
o tabloda dönüşüm yapılmaz ve ham satırlar kalır. Her durumda tablonun başlığı ve birimi, tablonun
parçalarının başında model metnine eklenir.
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Sequence

from backend.config import TablesConfig
from backend.rag.extract import Line

_NUMERIC_RE = re.compile(r"^[-+−(]?[\d.,%]*\d[\d.,%)]*$")
_PLACEHOLDERS = {"-", "–", "—"}
_CAPTION_WORDS = r"(tablo|table|şekil|sekil|figure|fig\.|grafik|chart|çizelge)"
# "Tablo 3", "Table 3" ya da "1. Tablo:" biçimindeki tablo/şekil başlıkları.
_CAPTION_RE = re.compile(rf"^\s*(?:{_CAPTION_WORDS}\s*\d+|\d+\.\s*{_CAPTION_WORDS})", re.IGNORECASE)
# Sütun başlığı olarak kullanılan yıl ve tarih hücreleri ("2026", "31.03.2026").
_DATEISH_RE = re.compile(r"^(\d{4}|\d{1,2}[./]\d{1,2}[./]\d{2,4})$")
MAX_HEADER_ROW_LABEL_WORDS = 3
_AMOUNT_RE = re.compile(r"\d[.,]\d{3}|\(\d")
_UNIT_PATTERNS = [
    (re.compile(r"\b1[.,]000[.,]000\s*(tl|türk lirası)", re.I), "milyon TL"),
    (re.compile(r"\b1[.,]000\s*(tl|türk lirası)", re.I), "bin TL"),
    (re.compile(r"\bbin\s*(tl|türk lirası)\b", re.I), "bin TL"),
    (re.compile(r"\bmilyon\s*(tl|türk lirası)\b", re.I), "milyon TL"),
    (re.compile(r"\bmilyar\s*(tl|türk lirası)\b", re.I), "milyar TL"),
    (re.compile(r"\b(in\s+)?thousands?\s+of\s+(usd|us\s*dollars|euro|eur|tl|try)\b", re.I), "thousand {2}"),
    (re.compile(r"\b(in\s+)?millions?\s+of\s+(usd|us\s*dollars|euro|eur|tl|try)\b", re.I), "million {2}"),
    (re.compile(r"(türk lirası|\(“?\"?tl\"?”?\)|\btl cinsinden)", re.I), "TL"),
]


@dataclass
class TableResult:
    transformed: bool
    reason: str | None
    lines: list[Line]
    first_line: Line
    prefix: str
    unit: str | None
    model_lines: dict[int, str] = field(default_factory=dict)  # id(line) -> model metni ("" = çıkar)
    headers: list[str] = field(default_factory=list)
    # Başlığı (prefix) zaten taşıyan satır; parçada yoksa prefix parçanın başına eklenir.
    carrier: int | None = None


def is_numeric(word: dict[str, Any]) -> bool:
    return bool(_NUMERIC_RE.match(word["text"]))


def _is_cell_token(word: dict[str, Any]) -> bool:
    return is_numeric(word) or word["text"] in _PLACEHOLDERS


# Bir sayı, iki yanındaki kelimelerden en az (yazı boyutu x bu oran) uzaksa tablo hücresidir; "30 Haziran 2026"
# gibi metin içindeki sayılar komşu kelimelere bitişiktir.
CELL_GAP_RATIO = 0.8


def _cell_flags(line: Line) -> list[bool]:
    words = line.words
    flags = []
    for i, word in enumerate(words):
        if not _is_cell_token(word):
            flags.append(False)
            continue
        gap = CELL_GAP_RATIO * (word.get("size") or 10.0)
        left_ok = i == 0 or word["x0"] - words[i - 1]["x1"] >= gap
        right_ok = i == len(words) - 1 or words[i + 1]["x0"] - word["x1"] >= gap
        flags.append(left_ok and right_ok)
    return flags


def is_data_row(line: Line) -> bool:
    """Tam genişlikte, en az iki sayısal hücre içeren ve hücreyle biten satır."""
    if line.column != "tam":
        return False
    flags = _cell_flags(line)
    cells = sum(1 for word, flag in zip(line.words, flags) if flag and is_numeric(word))
    return cells >= 2 and flags[-1]


def detect_unit(texts: Sequence[str]) -> str | None:
    """Tablo başlığı, tablo satırları ya da belge üst bilgisi içindeki birim ifadesi."""
    for text in texts:
        for pattern, unit in _UNIT_PATTERNS:
            match = pattern.search(text)
            if match:
                return unit.format(*([None] + list(match.groups()))) if "{" in unit else unit
    return None


def _line_height(lines: Sequence[Line]) -> float:
    return statistics.median(line.bottom - line.top for line in lines) or 1.0


def find_regions(lines: Sequence[Line], cfg: TablesConfig) -> list[tuple[int, int]]:
    """Tablo bölgeleri: (başlangıç, bitiş) dizinleri; başlık satırları hariç."""
    if not lines:
        return []
    height = _line_height(lines)
    regions: list[tuple[int, int]] = []
    i = 0
    while i < len(lines):
        if not is_data_row(lines[i]):
            i += 1
            continue
        start, end, data = i, i + 1, 1
        while end < len(lines):
            prev, cur = lines[end - 1], lines[end]
            if cur.column != "tam" or cur.top < prev.top - height:
                break
            if cur.top - prev.bottom > cfg.region_gap_ratio * height:
                break
            label_words = sum(1 for flag in _cell_flags(cur) if not flag)
            if not is_data_row(cur) and label_words > cfg.max_label_words:
                break
            data += is_data_row(cur)
            end += 1
        # Sondaki sayısız satırlar bir sonraki bölümün başlığıdır; değer satırından hemen sonra
        # gelen (etiketi altta kalmış) satır hariç.
        while end > start and not is_data_row(lines[end - 1]) and not _value_only(lines[end - 2]):
            end -= 1
        if data >= cfg.min_data_rows:
            regions.append((start, end))
        i = max(end, i + 1)
    return regions


def _is_header_value_row(line: Line) -> bool:
    flags = _cell_flags(line)
    cells = [w["text"] for w, flag in zip(line.words, flags) if flag]
    labels = len(line.words) - len(cells)
    return len(cells) >= 2 and labels <= MAX_HEADER_ROW_LABEL_WORDS and all(_DATEISH_RE.match(c) for c in cells)


def _value_only(line: Line) -> bool:
    return all(_cell_flags(line))


def _header_lines(lines: Sequence[Line], start: int, cfg: TablesConfig) -> tuple[list[Line], list[Line]]:
    """Bölgenin hemen üstündeki başlık satırları ve tablo başlığı (caption) satırları."""
    height = _line_height(lines)
    headers: list[Line] = []
    captions: list[Line] = []
    j = start - 1
    below = lines[start]
    while j >= 0 and len(headers) + len(captions) < cfg.max_header_lines:
        line = lines[j]
        if line.column != "tam" or is_data_row(line) or below.top - line.bottom > cfg.header_gap_ratio * height:
            break
        if _CAPTION_RE.match(line.text):
            captions.insert(0, line)
            break
        if len(line.words) > cfg.max_header_words:
            break
        # Noktayla biten çok kelimeli satır tablonun üstündeki gövde metnidir, başlık değil.
        if line.text.rstrip().endswith(".") and len(line.words) >= 5:
            break
        headers.insert(0, line)
        below = line
        j -= 1
    return headers, captions


@dataclass
class _Column:
    x0: float
    x1: float
    left_margin: float = 0.0
    right_margin: float = 0.0

    @property
    def center(self) -> float:
        return (self.x0 + self.x1) / 2


def _cluster_columns(rows: Sequence[Line], tolerance: float) -> list[_Column] | None:
    # Yalnızca hücre olan sayılar; etiketin içindeki sayılar ("Kalem 3", "Not 5") sütun değildir.
    edges = sorted((w["x1"], w["x0"]) for line in rows
                   for w, flag in zip(line.words[1:], _cell_flags(line)[1:]) if flag and is_numeric(w))
    if not edges:
        return None
    groups: list[list[tuple[float, float]]] = [[edges[0]]]
    for edge in edges[1:]:
        if edge[0] - groups[-1][-1][0] <= tolerance:
            groups[-1].append(edge)
        else:
            groups.append([edge])
    if len(groups) < 2 or any(len(g) < 2 for g in groups):
        return None
    columns = [_Column(min(x0 for _, x0 in g), max(x1 for x1, _ in g)) for g in groups]
    for left, right in zip(columns, columns[1:]):
        if left.x1 >= right.x0:
            return None
        gap = (right.x0 - left.x1) / 2
        left.right_margin = right.left_margin = gap
    columns[0].left_margin = min(tolerance, columns[0].right_margin or tolerance)
    columns[-1].right_margin = tolerance
    return columns


def _column_of(x0: float, x1: float, columns: Sequence[_Column]) -> int | str | None:
    """Sütun dizini, "etiket" (ilk sütunun solu) ya da None (belirsiz)."""
    center = (x0 + x1) / 2
    if center < columns[0].x0 - columns[0].left_margin:
        return "etiket"
    for i, col in enumerate(columns):
        if col.x0 - col.left_margin <= center <= col.x1 + col.right_margin:
            return i
    return None


def _phrases(line: Line, gap: float) -> list[list[dict[str, Any]]]:
    phrases = [[line.words[0]]]
    for word in line.words[1:]:
        if word["x0"] - phrases[-1][-1]["x1"] > gap:
            phrases.append([word])
        else:
            phrases[-1].append(word)
    return phrases


def _split_per_column(phrase: list[dict[str, Any]], covered: Sequence[int], columns: Sequence[_Column],
                      gap: float) -> list[tuple[int, str]] | None:
    """Parçayı en büyük iç boşluklarından bölüp her bölüm tam bir sütunun hizasına düşüyorsa
    (ör. "30 Haziran 2025   30 Haziran 2025") sütun başına başlıklar döndürür; değilse None.
    Kesim boşlukları sıradan kelime boşluğundan belirgin büyük olmalıdır; eşit aralıklı bir üst başlık
    ("Sınırlı Denetimden Geçmiş") bölünmez."""
    if len(phrase) < len(covered):
        return None
    width = {i: phrase[i]["x0"] - phrase[i - 1]["x1"] for i in range(1, len(phrase))}
    gaps = sorted(width, key=width.get, reverse=True)
    cuts = sorted(gaps[: len(covered) - 1])
    rest = [width[i] for i in gaps[len(covered) - 1:]]
    smallest_cut = min(width[i] for i in cuts)
    if smallest_cut < SPLIT_GAP_FACTOR * max(rest, default=0.0) or smallest_cut < 0.5 * gap:
        return None
    parts = [phrase[a:b] for a, b in zip([0, *cuts], [*cuts, len(phrase)])]
    out = []
    for part, col in zip(parts, covered):
        x0, x1 = part[0]["x0"], part[-1]["x1"]
        hits = [i for i, c in enumerate(columns) if x1 >= c.x0 and x0 <= c.x1]
        if hits != [col]:
            return None
        out.append((col, " ".join(w["text"] for w in part)))
    return out


def _aligned(x0: float, x1: float, column: _Column, tolerance: float) -> bool:
    return (abs((x0 + x1) / 2 - column.center) <= tolerance or abs(x1 - column.x1) <= tolerance
            or abs(x0 - column.x0) <= tolerance)


# Bölünmüş başlıkta kesim boşluğu, parça içindeki en büyük kelime boşluğunun en az bu katı olmalı.
SPLIT_GAP_FACTOR = 2.0


def _headers(header_lines: Sequence[Line], columns: Sequence[_Column], gap: float, label_right: float | None
             ) -> tuple[list[str] | None, list[str], str | None]:
    """Sütun başlıkları, tablo adı satırları ve (başarısızsa) neden. `label_right`: satır etiketlerinin
    sağ ucu; bundan solda başlayan parça etiket alanından başlamış sayılır."""
    fragments: list[list[str]] = [[] for _ in columns]
    spanning: list[list[str]] = [[] for _ in columns]
    titles: list[str] = []
    first = columns[0]
    for line in header_lines:
        for phrase in _phrases(line, gap):
            text = " ".join(w["text"] for w in phrase)
            x0, x1 = phrase[0]["x0"], phrase[-1]["x1"]
            # Önce sütunların asıl hizasıyla (paysız) örtüşme; hiçbiriyle örtüşmüyorsa paylarla.
            covered = [i for i, c in enumerate(columns) if x1 >= c.x0 and x0 <= c.x1]
            if not covered:
                covered = [i for i, c in enumerate(columns)
                           if x1 >= c.x0 - c.left_margin and x0 <= c.x1 + c.right_margin]
            starts_in_label = x0 < (label_right if label_right is not None else first.x0 - first.left_margin)
            if not covered:
                if x1 < first.x0 - first.left_margin:
                    continue  # satır etiketlerinin başlığı
                return None, titles, "başlık parçası iki sütun arasında"
            if starts_in_label and len(covered) >= 2:
                titles.append(text)  # tablonun adı
                continue
            if len(covered) == 1:
                # Etiket alanından başlayıp tek sütuna uzanan parça, o sütuna hizalıysa (ortası, sağ ya da
                # sol kenarı) sütundan geniş bir sütun başlığıdır; hizalı değilse tablonun adıdır.
                if starts_in_label and not _aligned(x0, x1, columns[covered[0]], gap):
                    titles.append(text)
                    continue
                fragments[covered[0]].append(text)
                continue
            if starts_in_label:
                return None, titles, "başlık parçası etiket alanından sütuna taşıyor"
            per_column = _split_per_column(phrase, covered, columns, gap)
            if per_column:
                for col, part_text in per_column:
                    fragments[col].append(part_text)
                continue
            # Üst başlık kapsadığı her sütunun ortasını (paysız) örtmelidir; örtmüyorsa kapsam kesin değildir.
            if any(not (x0 <= columns[i].center <= x1) for i in covered):
                return None, titles, "üst başlığın kapsadığı sütunlar belirsiz"
            for i in covered:
                spanning[i].append(text)
    headers = []
    for i in range(len(columns)):
        parts = [" ".join(spanning[i])] if spanning[i] else []
        if fragments[i]:
            parts.append(" ".join(fragments[i]))
        if not parts:
            return None, titles, "başlığı olmayan sütun"
        headers.append(" / ".join(parts))
    return headers, titles, None


def _format_row(label: str, cells: dict[int, list[str]], headers: Sequence[str]) -> str:
    parts = [label] if label else []
    for i in sorted(cells):
        parts.append(f"{headers[i]}: {' '.join(cells[i])}")
    return " | ".join(parts)


def analyze_tables(lines: Sequence[Line], cfg: TablesConfig, unit_hint: Sequence[str] = ()) -> list[TableResult]:
    results: list[TableResult] = []
    for start, end in find_regions(lines, cfg):
        header_lines, caption_lines = _header_lines(lines, start, cfg)
        region = list(lines[start:end])
        # Başlıkla ilk satır arasındaki tek değerli satır kaymış bir hücredir; başlık değil, tablo satırıdır.
        while header_lines and _value_only(header_lines[-1]) and len(header_lines[-1].words) == 1:
            region.insert(0, header_lines.pop())
        size = statistics.median(w.get("size", 10.0) for line in region for w in line.words) or 10.0
        tolerance = cfg.column_tolerance_ratio * size
        texts = [l.text for l in [*caption_lines, *header_lines, *region]]
        unit = detect_unit(texts) or detect_unit(unit_hint)
        first_line = (caption_lines or header_lines or region)[0]
        all_lines = [*caption_lines, *header_lines, *region]
        raw_header = " / ".join(l.text for l in header_lines)
        caption = " ".join(l.text for l in caption_lines)

        result = _transform(region, header_lines, caption_lines, tolerance, unit)
        # Bölgenin başındaki değer satırları başlık sayıldıysa, başlığın ilk satırı değişmemiştir.
        if isinstance(result, str):
            prefix_parts = [p for p in (caption, raw_header) if p]
            prefix = "Tablo başlığı: " + " / ".join(prefix_parts) if prefix_parts else ""
            if unit:
                prefix = f"{prefix} | Birim: {unit}" if prefix else f"Birim: {unit}"
            model_lines = {}
            if prefix and header_lines:
                # Ham tabloda başlık satırı yerinde kalır; birim varsa başlığın yanına eklenir.
                model_lines[id(header_lines[0])] = header_lines[0].text + (f" [Birim: {unit}]" if unit else "")
            carrier = id(header_lines[0]) if header_lines else None
            results.append(TableResult(False, result, all_lines, first_line, prefix, unit, model_lines,
                                       carrier=carrier))
        else:
            headers, titles, model_lines, used_headers = result
            name = " ".join(p for p in (caption, " ".join(titles)) if p)
            prefix = (f"Tablo: {name} | " if name else "") + "Sütunlar: " + " | ".join(headers)
            model_lines[id(used_headers[0])] = prefix
            for line in used_headers[1:]:
                model_lines[id(line)] = ""
            results.append(TableResult(True, None, all_lines, first_line, prefix, unit, model_lines, headers,
                                       carrier=id(used_headers[0])))
    return results


def _transform(region: list[Line], header_lines: list[Line], caption_lines: list[Line], tolerance: float,
               unit: str | None) -> str | tuple[list[str], list[str], dict[int, str], list[Line]]:
    """Başarılıysa (başlıklar, tablo adları, satır metinleri); değilse ham kalma nedeni."""
    # Bölgenin başındaki, hücreleri yalnızca yıl ya da tarih olan satırlar (ör. "31.03.2026 31.12.2025",
    # "Referansları 2026 2025") sütun başlığıdır; tutar içeren satırlar başlık sayılmaz.
    while region and _is_header_value_row(region[0]):
        header_lines = [*header_lines, region[0]]
        region = region[1:]
    if not header_lines:
        return "sütun başlığı satırı yok"
    data_rows = [line for line in region if is_data_row(line)]
    if not data_rows:
        return "sütunlar hizadan belirlenemedi"
    columns = _cluster_columns(data_rows, tolerance)
    if columns is None:
        return "sütunlar hizadan belirlenemedi"
    label_ends = [w["x1"] for line in data_rows for w in line.words
                  if _column_of(w["x0"], w["x1"], columns) == "etiket"]
    headers, titles, reason = _headers(header_lines, columns, tolerance, max(label_ends, default=None))
    if headers is None:
        return reason or "başlık belirsiz"
    if len(set(headers)) < len(headers):
        return "sütun başlıkları ayırt edilemiyor"

    rows: list[tuple[Line, list[str], dict[int, list[str]]]] = []
    for line in region:
        label: list[str] = []
        cells: dict[int, list[str]] = defaultdict(list)
        for word in line.words:
            where = _column_of(word["x0"], word["x1"], columns)
            if where == "etiket":
                if cells:
                    return "etiket sözcüğü değerlerden sonra geliyor"
                label.append(word["text"])
            elif where is None:
                return "hücre konumu belirsiz"
            else:
                cells[where].append(word["text"])
        rows.append((line, label, cells))

    # Birim, tutar içeren sütunların başlığına yazılır (dipnot numarası gibi küçük tamsayı sütunlarına değil).
    if unit:
        for i in range(len(columns)):
            values = [" ".join(c[i]) for _, _, c in rows if i in c]
            if values and any(_AMOUNT_RE.search(v) for v in values):
                headers[i] = f"{headers[i]} ({unit})"

    # Etiketsiz (yalnız değer) satırlar, dikeyde en yakın ve o sütunları boş olan etiketli satıra eklenir.
    height = _line_height(region)
    model: dict[int, str] = {}
    merged: dict[int, dict[int, list[str]]] = {id(line): dict(cells) for line, _, cells in rows}
    for line, label, cells in rows:
        if label or not cells:
            continue
        targets = [(abs((t.top + t.bottom) / 2 - (line.top + line.bottom) / 2), t)
                   for t, t_label, _ in rows
                   if t_label and t is not line and not (set(cells) & set(merged[id(t)]))]
        targets = [x for x in targets if x[0] <= 1.5 * height]
        if targets:
            _, target = min(targets, key=lambda x: x[0])
            merged[id(target)].update(cells)
            model[id(line)] = ""
    for line, label, _ in rows:
        if id(line) in model:
            continue
        cells = merged[id(line)]
        model[id(line)] = _format_row(" ".join(label), cells, headers) if cells else line.text
    return headers, titles, model, header_lines


def _value_phrase(phrase: list[dict[str, Any]]) -> bool:
    # Değer ifadesi rakamlı bir kelimeyle başlar: "26 Aralık 2026 – 03 Ocak 2027", "%45", "5 gün".
    return bool(re.search(r"\d", phrase[0]["text"]))


def _header_row(line: Line, gap: float, cfg: TablesConfig) -> list[list[dict[str, Any]]] | None:
    """Değer tablosu başlık satırı: rakamsız, en az iki geniş boşlukla ayrılmış parça (etiket sütununun
    başlığı + değer sütunlarının başlıkları), ör. "AKADEMİK FAALİYET   GÜZ YARIYILI   BAHAR YARIYILI"."""
    if line.column != "tam" or len(line.words) > cfg.max_header_words or re.search(r"\d", line.text):
        return None
    phrases = _phrases(line, gap)
    return phrases if len(phrases) >= 3 else None


def analyze_value_tables(lines: Sequence[Line], cfg: TablesConfig, skip: set[int] = frozenset()
                         ) -> list[TableResult]:
    """Hücreleri tek sayı değil değer ifadesi (tarih aralığı gibi) olan tabloları sütun başlıklarıyla yazar.

    E7'nin genellemesi; E7'nin tanıdığı satırlara (`skip`) dokunmaz. Sütunlar başlık satırındaki parçalardan
    gelir, sınırlar komşu başlık ortalarının orta noktalarıdır. Bir satırın her değer parçası tam olarak
    bir sütunun sınırları içinde kalmalıdır; kalmıyorsa o satır ham kalır. En az `min_data_rows` satır
    dönüşmezse tablo yok sayılır.

    Öneke tablonun bağlamı (birim, bölüm) eklenir; önek tablonun her parçasında tekrarlandığı için aynı adlı
    satırları taşıyan birçok tablo birbirinden ayrılır (5. aşama 3. düzeltme turu, B). Bağlam: sayfanın ilk
    tablosu için sayfanın baştaki başlık satırları; sonraki tablolar için sayfa başlığının ilk satırı ve
    tablonun başlık satırının hemen üstündeki başlık satırı. En çok `context_max_chars` karakter.
    """
    results: list[TableResult] = []
    label_headers: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        size = line.size or 10.0
        gap = CELL_GAP_RATIO * size
        phrases = None if id(line) in skip else _header_row(line, gap, cfg)
        if phrases is None:
            i += 1
            continue
        label_header = " ".join(w["text"] for w in phrases[0])
        headers = [" ".join(w["text"] for w in p) for p in phrases[1:]]
        centers = [(p[0]["x0"] + p[-1]["x1"]) / 2 for p in phrases]
        bounds = [(a + b) / 2 for a, b in zip(centers, centers[1:])] + [float("inf")]
        model: dict[int, str] = {}
        region: list[Line] = [line]
        j = i + 1
        while j < len(lines) and id(lines[j]) not in skip and _header_row(lines[j], gap, cfg) is None:
            row = lines[j]
            region.append(row)
            row_phrases = _phrases(row, CELL_GAP_RATIO * (row.size or size))
            label = row_phrases[0] if not _value_phrase(row_phrases[0]) else []
            values = row_phrases[1:] if label else row_phrases
            if label and values and all(_value_phrase(p) for p in values):
                cells: dict[int, list[str]] = {}
                for phrase in values:
                    col = next((k for k in range(len(headers))
                                if bounds[k] <= phrase[0]["x0"] and phrase[-1]["x1"] <= bounds[k + 1]), None)
                    if col is None or col in cells:
                        cells = {}
                        break
                    cells[col] = [w["text"] for w in phrase]
                if cells:
                    model[id(row)] = _format_row(" ".join(w["text"] for w in label), cells, headers)
            j += 1
        if len(model) >= cfg.min_data_rows:
            last = max(k for k, l in enumerate(region) if id(l) in model)
            region = region[: last + 1]
            prefix = f"Tablo: {label_header} | Sütunlar: " + " | ".join(headers)
            model[id(line)] = prefix
            results.append(TableResult(True, None, region, line, prefix, None, model, headers, carrier=id(line)))
            label_headers.append(label_header)
            i += len(region)
        else:
            i += 1
    _add_context(lines, results, label_headers, cfg, skip)
    return results


def _add_context(lines: Sequence[Line], tables: list[TableResult], label_headers: list[str], cfg: TablesConfig,
                 skip: set[int]) -> None:
    table_lines = {id(line) for table in tables for line in table.lines} | set(skip)
    page_title: list[str] = []
    for line in lines:
        if not line.is_heading or id(line) in table_lines:
            break
        page_title.append(line.text)
    position = {id(line): i for i, line in enumerate(lines)}
    for n, (table, label_header) in enumerate(zip(tables, label_headers)):
        if n == 0:
            parts = [" ".join(page_title)]
        else:
            above = lines[position[id(table.first_line)] - 1]
            local = above.text if above.is_heading and id(above) not in table_lines else ""
            parts = [page_title[0] if page_title else "", local]
        context = " / ".join(" ".join(p.split()) for p in parts if p.strip())[: cfg.context_max_chars].strip()
        if not context:
            continue
        table.prefix = f"Tablo: {context} / {label_header} | Sütunlar: " + " | ".join(table.headers)
        table.model_lines[table.carrier] = table.prefix
