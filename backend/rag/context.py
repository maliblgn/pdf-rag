"""Arama sonuçlarından modele verilecek kaynak bloğunu token bütçesi içinde kurar.

Parçalar asla kesilmez. Önce bütçeye sığmayan en düşük sıradaki parçalar çıkarılır; sonra
bütçe kalırsa seçilen parçaların aynı belgedeki komşuları (önceki/sonraki parça) eklenir.
Böylece taşmada önce komşu bağlam, sonra en düşük sıradaki parça düşmüş olur. Her kaynak
(komşular dahil) kendi K kimliğini ve sayfa bilgisini taşır. Bir belgenin ilk kaynağının
başlığında, o belgenin üst bilgi satırları (her sayfada tekrar ettiği için gövdeden ayıklanan
belge adı, birim, tarih gibi bilgiler) belge başına token sınırıyla bir kez verilir; bu satırlar
da kaynak bütçesine dahildir.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from backend.rag.search import ChunkCaps, SearchHit
from backend.storage.db import ChunkRow, Database

TokenCounter = Callable[[str], int]


@dataclass(frozen=True)
class SourceItem:
    key: str
    chunk_id: int
    document_id: int
    file_name: str
    page_number: int
    page_label: str | None
    text: str
    neighbor: bool
    header: str | None = None
    model_text: str = ""


@dataclass(frozen=True)
class _Candidate:
    chunk_id: int
    document_id: int
    file_name: str
    page_number: int
    page_label: str | None
    text: str
    anchor: int  # bağlı olduğu birincil parçanın arama sırası
    offset: int  # -1 önceki komşu, 0 birincil, 1 sonraki komşu
    model_text: str = ""
    table_key: str = ""


def _format(key: str, item: _Candidate | SourceItem) -> str:
    page = f"Sayfa: {item.page_number}"
    if item.page_label and item.page_label != str(item.page_number):
        page += f" (basılı: {item.page_label})"
    header = getattr(item, "header", None)
    header_line = f"Belge üst bilgisi: {header}\n" if header else ""
    # Modele tablo satırları dönüştürülmüş haliyle (model metni) verilir; gösterimde özgün metin kalır.
    body = getattr(item, "model_text", "") or item.text
    return f"[{key}] Belge: {item.file_name} | {page}\n{header_line}{body}"


def render(items: Sequence[SourceItem]) -> str:
    body = "\n\n".join(_format(item.key, item) for item in items)
    return f"<kaynaklar>\n{body}\n</kaynaklar>"


def _ordered(candidates: Sequence[_Candidate]) -> list[_Candidate]:
    return sorted(candidates, key=lambda c: (c.anchor, c.offset))


def _to_items(candidates: Sequence[_Candidate], headers: dict[int, str] | None = None) -> list[SourceItem]:
    items, shown = [], set()
    for i, c in enumerate(_ordered(candidates), start=1):
        header = None
        if headers and c.document_id in headers and c.document_id not in shown:
            header = headers[c.document_id]
            shown.add(c.document_id)
        items.append(SourceItem(f"K{i}", c.chunk_id, c.document_id, c.file_name, c.page_number,
                                c.page_label, c.text, c.offset != 0, header, c.model_text))
    return items


def trim_header(text: str, count_tokens: TokenCounter, max_tokens: int) -> str | None:
    """Üst bilgi satırlarını sırayla, toplamı sınırı aşmayacak kadar alır; satır bölünmez."""
    kept: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if count_tokens(" | ".join(kept + [line])) > max_tokens:
            break
        kept.append(line)
    return " | ".join(kept) or None


def _from_row(row: ChunkRow, anchor: int, offset: int) -> _Candidate:
    return _Candidate(row.id, row.document_id, row.file_name, row.page_number, row.page_label,
                      row.text, anchor, offset, row.model_text, row.table_key)


def build_sources(
    hits: Sequence[SearchHit],
    count_tokens: TokenCounter,
    budget: int,
    db: Database | None = None,
    neighbors: bool = True,
    extra_text: str = "",
    header_max_tokens: int = 0,
    max_per_document: int = 0,
    max_per_table: int = 0,
) -> list[SourceItem]:
    """Bütçe (`extra_text`, ör. soru, dahil) içinde kalan kaynakları K1.. sırasıyla döndürür."""
    headers: dict[int, str] = {}
    if db is not None and header_max_tokens > 0:
        for doc_id, text in db.get_document_headers(sorted({h.document_id for h in hits})).items():
            trimmed = trim_header(text, count_tokens, header_max_tokens)
            if trimmed:
                headers[doc_id] = trimmed

    def cost(candidates: Sequence[_Candidate]) -> int:
        return count_tokens(render(_to_items(candidates, headers)) + extra_text)

    chosen = [
        _Candidate(h.chunk_id, h.document_id, h.file_name, h.page_number, h.page_label, h.text, rank, 0,
                   h.model_text, h.table_key)
        for rank, h in enumerate(hits)
    ]
    while chosen and cost(chosen) > budget:
        chosen.pop()  # en düşük sıradaki birincil parça
    if not chosen:
        return []

    if neighbors and db is not None:
        # Komşular da belge ve tablo sınırına uyar; birincil parçalar aramada zaten sınırlandı.
        caps = ChunkCaps(max_per_document, max_per_table)
        for c in chosen:
            caps.add(c.document_id, c.table_key)
        ords = {c.chunk_id: row.ord for c in chosen
                for row in db.get_chunks([c.chunk_id]).values()}
        taken = {c.chunk_id for c in chosen}
        for primary in list(chosen):
            ord_ = ords.get(primary.chunk_id)
            if ord_ is None:
                continue
            around = db.get_chunks_by_ord(primary.document_id, [ord_ - 1, ord_ + 1])
            for offset, neighbor_ord in ((-1, ord_ - 1), (1, ord_ + 1)):
                row = around.get(neighbor_ord)
                if row is None or row.id in taken or not caps.allows(row.document_id, row.table_key):
                    continue
                trial = chosen + [_from_row(row, primary.anchor, offset)]
                if cost(trial) <= budget:
                    chosen = trial
                    taken.add(row.id)
                    caps.add(row.document_id, row.table_key)
    return _to_items(chosen, headers)
