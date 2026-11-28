"""Kaynak konumunu koruyan parçalama.

Parçalar sayfa sınırını aşmaz. Satırlar, satır aralığına, sütun değişimine ve başlıklara
göre bloklara ayrılır; "Tablo N" / "Table N" gibi başlık satırıyla başlayan blok, dikey
olarak daha yakın olan komşu blokla (üstteki ya da alttaki tablo satırları) birleştirilir:
başlık kimi belgede tablonun üstünde, kiminde altındadır. Bloklar token bütçesine kadar paketlenir;
bütçeyi aşan blok cümle (tablo/başlıklı blokta satır) sınırından bölünür ve parçalar
arasında örtüşme bırakılır. Token sayımı embedding modelinin tokenizer'ıyla yapılır.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from typing import Callable, Sequence

from backend.config import ChunkingConfig, ExtractionConfig, TablesConfig
from backend.rag.extract import DocumentContent, Line, PageContent
from backend.rag.tables import TableResult, analyze_tables, analyze_value_tables

TokenCounter = Callable[[str], int]

_CAPTION_WORDS = r"(tablo|table|şekil|sekil|figure|fig\.|grafik|chart|çizelge)"
_CAPTION_RE = re.compile(rf"^\s*(?:{_CAPTION_WORDS}\s*\d+|\d+\.\s*{_CAPTION_WORDS})", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…:;])\s+")
_HAS_CONTENT_RE = re.compile(r"\w")
MAX_TITLE_CHARS = 200
HEADER_TITLE = "Belge üst bilgisi"
SHORT_CAPTION_WORDS = 3
CAPTION_MAX_GAP_LINES = 3


@dataclass(frozen=True)
class Chunk:
    page_number: int
    page_label: str | None
    section_title: str | None
    text: str
    index_text: str
    token_count: int
    # Model ve aramanın gördüğü metin: tablolar dönüştürülmüş, tablo başlığı/birimi eklenmiş.
    model_text: str = ""
    # Parçanın satırlarının çoğunun ait olduğu tablo ("sayfa:sıra"); tablo değilse boş.
    table_key: str = ""


@dataclass
class _Block:
    lines: list[Line]
    caption: list[Line] = field(default_factory=list)

    @property
    def top(self) -> float:
        return min(line.top for line in self.lines)

    @property
    def bottom(self) -> float:
        return max(line.bottom for line in self.lines)

    @property
    def x0(self) -> float:
        return min(line.x0 for line in self.lines)

    @property
    def x1(self) -> float:
        return max(line.x1 for line in self.lines)

    @property
    def starts_with_heading(self) -> bool:
        return self.lines[0].is_heading

    @property
    def heading_text(self) -> str:
        return " ".join(line.text for line in self.lines if line.is_heading)


def join_for_index(lines: Sequence[str]) -> str:
    """Satır sonu tirelemesini kaldırıp tek boşlukla birleştirir (embedding ve FTS metni)."""
    out = ""
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if out.endswith("-") and line[:1].islower():
            out = out[:-1] + line
        else:
            out = f"{out} {line}" if out else line
    return out


def split_blocks(lines: Sequence[Line], gap_ratio: float) -> list[_Block]:
    if not lines:
        return []
    line_height = statistics.median(line.bottom - line.top for line in lines) or 1.0
    blocks: list[_Block] = [_Block([lines[0]])]
    for prev, cur in zip(lines, lines[1:]):
        if cur.is_heading and not prev.is_heading:
            new_block = True
        elif prev.is_heading:
            # Başlık izleyen metne bağlı kalır.
            new_block = False
        else:
            new_block = (
                cur.column != prev.column
                or cur.top < prev.top
                or cur.top - prev.bottom > gap_ratio * line_height
            )
        if new_block:
            blocks.append(_Block([cur]))
        else:
            blocks[-1].lines.append(cur)
    return _attach_captions(blocks, line_height)


def _is_caption(block: _Block) -> bool:
    return bool(_CAPTION_RE.match(block.lines[0].text))


def _attach_captions(blocks: list[_Block], line_height: float) -> list[_Block]:
    """Tablo/şekil başlığı bloğunu sayfada dikey olarak en yakın blokla birleştirir.

    Aday bloklar başlıkla yatayda örtüşen, hemen üstünde ya da altında duranlardır; okuma
    sırasındaki komşuluk yetmez (iki sütunlu sayfada başlıktan sonra sağ sütun gelebilir).
    Aradaki boşluk büyükse (ör. başlık ile metin arasında bir resim) başlık tek kalır.
    """
    result = list(blocks)
    max_gap = CAPTION_MAX_GAP_LINES * line_height
    for block in [b for b in blocks if _is_caption(b)]:
        candidates = [
            b
            for b in result
            if b is not block
            and not _is_caption(b)
            and not b.caption
            and not b.starts_with_heading
            and min(b.x1, block.x1) > max(b.x0, block.x0)
        ]
        options: list[tuple[float, bool, _Block]] = []
        for other in candidates:
            if other.bottom <= block.top:
                options.append((block.top - other.bottom, True, other))
            elif other.top >= block.bottom:
                options.append((other.top - block.bottom, False, other))
        caption_lines = block.lines[: _caption_length(block)]
        options = [o for o in options if o[0] <= max_gap]
        if not options:
            block.caption = caption_lines
            continue
        _, above, target = min(options, key=lambda o: o[0])
        target.lines = target.lines + block.lines if above else block.lines + target.lines
        target.caption = caption_lines
        result = [b for b in result if b is not block]
    return result


def _caption_length(block: _Block) -> int:
    # "Table 3" gibi yalnızca numaradan oluşan başlıkta ayırt edici açıklama sonraki satırdadır.
    first = block.lines[0]
    return 2 if len(first.words) <= SHORT_CAPTION_WORDS and len(block.lines) > 1 else 1


class Chunker:
    """Parçalar üç metin taşır: gösterilen (özgün satırlar), model metni (tablolar dönüştürülmüş,
    tablo başlığı/birimi eklenmiş) ve arama metni (model metninden, tire birleştirilmiş)."""

    def __init__(
        self,
        chunking: ChunkingConfig,
        extraction: ExtractionConfig,
        count_tokens: TokenCounter,
        tables: TablesConfig | None = None,
    ):
        self._cfg = chunking
        self._gap_ratio = extraction.block_gap_ratio
        self._count = count_tokens
        self._tables_cfg = tables
        self.tables: list[TableResult] = []

    def chunk_document(self, document: DocumentContent) -> list[Chunk]:
        self.tables = []
        chunks: list[Chunk] = self._header_chunks(document)
        title: str | None = None
        for page in document.pages:
            page_chunks, title = self._chunk_page(page, title, document.header_lines)
            chunks.extend(page_chunks)
        return chunks

    def _header_chunks(self, document: DocumentContent) -> list[Chunk]:
        """Gövdeden ayıklanan tekrar eden satırları belge başına bir kez indekslenen parça yapar."""
        if not document.header_lines or document.header_page is None:
            return []
        page = document.pages[document.header_page - 1]
        chunks: list[Chunk] = []
        for text, index_text in self._pack_units(list(document.header_lines), prefix=None, sep="\n", overlap=False):
            self._emit(chunks, page, HEADER_TITLE, text, text, join_for_index(text.split("\n")))
        return chunks

    def _chunk_page(
        self, page: PageContent, title: str | None, unit_hint: Sequence[str] = ()
    ) -> tuple[list[Chunk], str | None]:
        tables = analyze_tables(page.lines, self._tables_cfg, unit_hint) if self._tables_cfg else []
        if self._tables_cfg:
            claimed = {id(line) for table in tables for line in table.lines}
            tables += analyze_value_tables(page.lines, self._tables_cfg, claimed)
        self.tables.extend(tables)
        renderer = _Renderer(tables, page.page_number)
        chunks: list[Chunk] = []
        pending: list[_Block] = []
        pending_title = title

        def flush() -> None:
            nonlocal pending
            if pending:
                lines = [line for block in pending for line in block.lines]
                self._emit(chunks, page, pending_title, *renderer.render(lines))
                pending = []

        for block in split_blocks(page.lines, self._gap_ratio):
            if block.starts_with_heading:
                title = block.heading_text[:MAX_TITLE_CHARS] or title
            _, _, block_index, _ = renderer.render(block.lines)
            if not _HAS_CONTENT_RE.search(block_index):
                continue
            if self._count(block_index) > self._cfg.max_tokens:
                flush()
                for display, model_text, index_text, table_key in self._split_block(block, renderer):
                    self._emit(chunks, page, title, display, model_text, index_text, table_key)
                pending_title = title
                continue
            candidate = [line for b in pending for line in b.lines] + block.lines
            if pending and self._count(renderer.render(candidate)[2]) > self._cfg.max_tokens:
                flush()
            if not pending:
                pending_title = title
            pending.append(block)
        flush()
        return chunks, title

    def _emit(
        self, chunks: list[Chunk], page: PageContent, title: str | None, text: str, model_text: str,
        index_text: str, table_key: str = "",
    ) -> None:
        chunks.append(
            Chunk(
                page_number=page.page_number,
                page_label=page.page_label,
                section_title=title,
                text=text,
                index_text=index_text,
                token_count=self._count(index_text),
                model_text=model_text,
                table_key=table_key,
            )
        )

    def _split_block(self, block: _Block, renderer: "_Renderer") -> list[tuple[str, str, str, str]]:
        """Bütçeyi aşan bloğu böler. Tablo ya da başlıklı blokta satır, düz metinde cümle birimdir."""
        if block.caption or renderer.has_table(block.lines):
            caption_ids = {id(line) for line in block.caption}
            head = list(block.caption)
            units = [line for line in block.lines if id(line) not in caption_ids]
            return self._pack_lines(units, head, renderer)
        text = join_for_index([line.text for line in block.lines])
        units = [s for s in _SENTENCE_SPLIT_RE.split(text) if s]
        return [(t, t, i, "") for t, i in self._pack_units(units, prefix=None, sep=" ", overlap=True)]

    def _pack_lines(
        self, units: list[Line], head: list[Line], renderer: "_Renderer"
    ) -> list[tuple[str, str, str, str]]:
        """Satırları bütçeye kadar toplar; başlık (caption) satırları her parçada tekrarlanır."""
        budget = self._cfg.max_tokens
        out: list[tuple[str, str, str, str]] = []
        current: list[Line] = []
        for line in units:
            if current and self._count(renderer.render(head + current + [line])[2]) > budget:
                out.append(renderer.render(head + current))
                current = []
            if not current and self._count(renderer.render(head + [line])[2]) > budget:
                # Tek satır bütçeyi aşıyor: model metni kelime sınırından bölünür.
                for piece in self._fit_unit(renderer.model_text(line), None, " "):
                    out.append((piece, piece, piece, renderer.table_key([line])))
                continue
            current.append(line)
        if current:
            out.append(renderer.render(head + current))
        return out

    def _pack_units(
        self, units: list[str], prefix: str | None, sep: str, overlap: bool
    ) -> list[tuple[str, str]]:
        budget = self._cfg.max_tokens
        units = [piece for unit in units for piece in self._fit_unit(unit, prefix, sep)]
        pieces: list[list[str]] = []
        current: list[str] = []
        for unit in units:
            trial = ([prefix] if prefix else []) + current + [unit]
            if current and self._count(sep.join(trial)) > budget:
                pieces.append(current)
                current = self._overlap_tail(current, prefix, sep, unit) if overlap else []
            current.append(unit)
        if current:
            pieces.append(current)
        out = []
        for piece in pieces:
            parts = ([prefix] if prefix else []) + piece
            text = sep.join(parts)
            out.append((text, join_for_index(parts) if sep == "\n" else text))
        return out

    def _fit_unit(self, unit: str, prefix: str | None, sep: str) -> list[str]:
        """Tek başına bütçeyi aşan birimi kelime sınırından böler."""
        budget = self._cfg.max_tokens
        head = [prefix] if prefix else []
        if self._count(sep.join(head + [unit])) <= budget:
            return [unit]
        out: list[str] = []
        current: list[str] = []
        for word in unit.split():
            if current and self._count(sep.join(head + [" ".join(current + [word])])) > budget:
                out.append(" ".join(current))
                current = []
            current.append(word)
        if current:
            out.append(" ".join(current))
        return out

    def _overlap_tail(
        self, previous: list[str], prefix: str | None, sep: str, next_unit: str
    ) -> list[str]:
        """Önceki parçanın sonundan, örtüşme bütçesine ve bir sonraki birimle toplam bütçeye sığan birimler."""
        tail: list[str] = []
        for unit in reversed(previous):
            candidate = [unit] + tail
            if self._count(sep.join(candidate)) > self._cfg.overlap_tokens:
                break
            if self._count(sep.join(([prefix] if prefix else []) + candidate + [next_unit])) > self._cfg.max_tokens:
                break
            tail = candidate
        return tail


class _Renderer:
    """Satır listesinden (gösterilen, model, arama) metinlerini üretir.

    Tablo satırlarının model metni dönüştürülmüş haliyle kullanılır. Bir parça bir tablonun satırlarını
    içerip tablonun başlık satırını içermiyorsa, tablo başlığı ve birimi parçanın başına eklenir.
    """

    def __init__(self, tables: Sequence[TableResult], page_number: int = 0):
        self._tables = list(tables)
        self._page = page_number
        self._model: dict[int, str] = {}
        self._table_lines: list[set[int]] = []
        for table in self._tables:
            self._model.update(table.model_lines)
            self._table_lines.append({id(line) for line in table.lines})

    def has_table(self, lines: Sequence[Line]) -> bool:
        ids = {id(line) for line in lines}
        return any(ids & table_ids for table_ids in self._table_lines)

    def table_key(self, lines: Sequence[Line]) -> str:
        ids = {id(line) for line in lines}
        overlaps = [(len(ids & table_ids), i) for i, table_ids in enumerate(self._table_lines)]
        best = max(overlaps, default=(0, 0))
        return f"{self._page}:{best[1]}" if best[0] else ""

    def model_text(self, line: Line) -> str:
        return self._model.get(id(line), line.text)

    def render(self, lines: Sequence[Line]) -> tuple[str, str, str, str]:
        display = "\n".join(line.text for line in lines)
        ids = {id(line) for line in lines}
        prefixes = [
            table.prefix
            for table, table_ids in zip(self._tables, self._table_lines)
            if table.prefix and ids & table_ids and (table.carrier is None or table.carrier not in ids)
        ]
        model_lines = prefixes + [m for m in (self.model_text(line) for line in lines) if m]
        return display, "\n".join(model_lines), join_for_index(model_lines), self.table_key(lines)
