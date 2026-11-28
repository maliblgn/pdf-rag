"""Hibrit arama: anlamsal (vektör) + kelime (FTS5/BM25), RRF ile birleştirme."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Sequence

from backend.config import SearchConfig
from backend.rag.embedding import Embedder
from backend.rag.turkish import fts_match_query
from backend.rag.vector_index import VectorIndex
from backend.storage.db import Database

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchHit:
    chunk_id: int
    document_id: int
    file_name: str
    page_number: int
    page_label: str | None
    section_title: str | None
    text: str
    score: float
    vector_rank: int | None
    keyword_rank: int | None
    model_text: str = ""
    table_key: str = ""


@dataclass
class SearchResult:
    query: str
    hits: list[SearchHit]
    timings_ms: dict[str, float] = field(default_factory=dict)


def build_search_query(question: str, previous_question: str | None = None) -> str:
    """Takip sorusunda ek model çağrısı yapmadan önceki soruyla birleştirir (RAG-Plan.md)."""
    if previous_question and previous_question.strip():
        return f"{previous_question.strip()} {question.strip()}"
    return question.strip()


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], k: int
) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def _fingerprint(text: str) -> str:
    return " ".join(text.casefold().split())


class ChunkCaps:
    """Belge ve tablo başına parça sayısı sınırı (0: sınırsız). Tek bir belgenin ya da bir tablonun
    ardışık parçaları sınırlı bağlamı doldurup diğer kaynakları dışarıda bırakmasın diye kullanılır."""

    def __init__(self, per_document: int = 0, per_table: int = 0):
        self._per_document = per_document
        self._per_table = per_table
        self._documents: dict[int, int] = {}
        self._tables: dict[tuple[int, str], int] = {}

    def allows(self, document_id: int, table_key: str = "") -> bool:
        if self._per_document and self._documents.get(document_id, 0) >= self._per_document:
            return False
        if table_key and self._per_table and self._tables.get((document_id, table_key), 0) >= self._per_table:
            return False
        return True

    def add(self, document_id: int, table_key: str = "") -> None:
        self._documents[document_id] = self._documents.get(document_id, 0) + 1
        if table_key:
            self._tables[(document_id, table_key)] = self._tables.get((document_id, table_key), 0) + 1


class Searcher:
    def __init__(self, cfg: SearchConfig, db: Database, index: VectorIndex, embedder: Embedder):
        self._cfg = cfg
        self._db = db
        self._index = index
        self._embedder = embedder

    def search(
        self,
        question: str,
        doc_ids: Sequence[int] | None = None,
        previous_question: str | None = None,
    ) -> SearchResult:
        combined = self._search(build_search_query(question, previous_question), doc_ids)
        if not previous_question or not previous_question.strip():
            return combined
        # Takip sorusunda birleştirilmiş sorgunun ilk sonuçları korunur, kalan yerlere yalnızca mevcut
        # sorunun sonuçları girer: konu değiştiren soruda önceki sorunun belgesi bütün yerleri
        # doldurmasın, bağlama dayalı soruda ise önceki sorunun bulduğu sayfalar kaybolmasın
        # (RAG-Plan.md, ILERLEME.md 5. aşama).
        current = self._search(question, doc_ids)
        hits = combined.hits[: self._cfg.follow_up_keep_combined]
        seen = {_fingerprint(h.text) for h in hits}
        for hit in [*current.hits, *combined.hits[self._cfg.follow_up_keep_combined:]]:
            if len(hits) >= self._cfg.final_k:
                break
            if _fingerprint(hit.text) not in seen:
                seen.add(_fingerprint(hit.text))
                hits.append(hit)
        timings = {key: combined.timings_ms[key] + current.timings_ms[key] for key in combined.timings_ms}
        return SearchResult(query=combined.query, hits=hits, timings_ms=timings)

    def _search(self, query: str, doc_ids: Sequence[int] | None) -> SearchResult:
        timings: dict[str, float] = {}
        n = self._cfg.candidates_per_channel

        started = time.perf_counter()
        query_vector = self._embedder.embed_queries([query])[0]
        vector_hits = self._index.search(query_vector, n, doc_ids)
        timings["vektor_ms"] = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        match = fts_match_query(query)
        keyword_hits = self._db.keyword_search(match, n, doc_ids) if match else []
        timings["kelime_ms"] = (time.perf_counter() - started) * 1000

        vector_ranking = [chunk_id for chunk_id, _ in vector_hits]
        keyword_ranking = [chunk_id for chunk_id, _ in keyword_hits]
        fused = reciprocal_rank_fusion([vector_ranking, keyword_ranking], self._cfg.rrf_k)

        rows = self._db.get_chunks([chunk_id for chunk_id, _ in fused])
        vector_rank = {cid: i + 1 for i, cid in enumerate(vector_ranking)}
        keyword_rank = {cid: i + 1 for i, cid in enumerate(keyword_ranking)}
        hits: list[SearchHit] = []
        seen_texts: set[str] = set()
        caps = ChunkCaps(self._cfg.max_chunks_per_document, self._cfg.max_chunks_per_table)
        for chunk_id, score in fused:
            row = rows.get(chunk_id)
            if row is None:
                # Arama sırasında silinmiş belge.
                continue
            # Aynı metnin tekrarını tanımak için kök bulma gerekmez (ve aramanın en yavaş adımı olurdu).
            fingerprint = _fingerprint(row.text)
            if fingerprint in seen_texts:
                continue
            if not caps.allows(row.document_id, row.table_key):
                continue
            seen_texts.add(fingerprint)
            caps.add(row.document_id, row.table_key)
            hits.append(
                SearchHit(
                    chunk_id=chunk_id,
                    document_id=row.document_id,
                    file_name=row.file_name,
                    page_number=row.page_number,
                    page_label=row.page_label,
                    section_title=row.section_title,
                    text=row.text,
                    score=score,
                    vector_rank=vector_rank.get(chunk_id),
                    keyword_rank=keyword_rank.get(chunk_id),
                    model_text=row.model_text or row.text,
                    table_key=row.table_key,
                )
            )
            if len(hits) >= self._cfg.final_k:
                break
        timings["toplam_ms"] = timings["vektor_ms"] + timings["kelime_ms"]
        logger.info(
            "arama aday_vektor=%d aday_kelime=%d secilen=%d vektor_ms=%.1f kelime_ms=%.1f",
            len(vector_hits),
            len(keyword_hits),
            len(hits),
            timings["vektor_ms"],
            timings["kelime_ms"],
        )
        return SearchResult(query=query, hits=hits, timings_ms=timings)
