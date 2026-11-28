"""Belge hazırlama: kayıt, ön kontrol, çıkarım, parçalama, embedding ve tek transaction'da yazma.

Hazırlık tek bir arka plan işçisinde sırayla yürür; aynı içerik (sha256) tekrar indekslenmez.
"""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import shutil
import threading
import time
import unicodedata
from dataclasses import asdict
from pathlib import Path

import numpy as np

from backend.config import Config
from backend.rag.chunking import Chunker
from backend.rag.embedding import Embedder
from backend.rag.extract import extract_document
from backend.rag.pdf_check import check_pdf
from backend.rag.turkish import normalize_for_index
from backend.rag.vector_index import VectorIndex
from backend.storage.db import LOCAL, Database, DocumentRow, PageRecord

logger = logging.getLogger(__name__)

# Çıkarım veya normalizasyon kodu indeks içeriğini değiştirecek şekilde değişirse artırılır.
PIPELINE_VERSION = 8
INDEX_SIGNATURE_KEY = "index_signature"
MAX_FILE_NAME_CHARS = 200


def index_signature(config: Config) -> str:
    """İndeksi etkileyen ayarların özeti; değişirse yeniden indeksleme gerekir."""
    return json.dumps(
        {
            "pipeline_version": PIPELINE_VERSION,
            "embedding_model": config.embedding.model,
            "chunking": asdict(config.chunking),
            "tables": asdict(config.tables),
            "extraction": asdict(config.extraction),
        },
        sort_keys=True,
    )


def keyword_text(title: str | None, index_text: str) -> str:
    """Kelime araması (FTS) metni: belge başlığı + parça. Embedding metnine başlık eklenmez."""
    return f"{title}\n{index_text}" if title else index_text


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_file_name(name: str) -> str:
    # Yalnızca gösterim için; dosya diskte sha256 adıyla saklanır. Kontrol ve biçim karakterleri
    # (Cc/Cf: satır sonu, NUL, yön değiştirme) atılır; ad başlıkta ve listede sahte görünmesin.
    visible = "".join(ch for ch in name if unicodedata.category(ch) not in ("Cc", "Cf"))
    base = Path(visible.replace("\\", "/")).name.strip()
    if base in ("", ".", ".."):
        base = "belge.pdf"
    return base[:MAX_FILE_NAME_CHARS]


class IngestService:
    def __init__(self, config: Config, db: Database, embedder: Embedder, index: VectorIndex):
        self._config = config
        self._db = db
        self._embedder = embedder
        self._index = index
        self._chunker = Chunker(config.chunking, config.extraction, embedder.count_tokens, config.tables)
        config.paths.pdf_dir.mkdir(parents=True, exist_ok=True)

    def reindex_required(self) -> bool:
        stored = self._db.get_meta(INDEX_SIGNATURE_KEY)
        return stored is not None and stored != index_signature(self._config)

    def register(self, source: Path, file_name: str, session_id: str = LOCAL,
                 pdf_dir: Path | None = None) -> tuple[DocumentRow, bool]:
        """PDF'i depoya kopyalar ve kaydeder. Oturumda aynı içerik varsa mevcut kaydı döndürür (False).

        Her oturumun dosyaları kendi klasöründedir (`pdf_dir`); aynı PDF iki oturumda ayrı kayıttır.
        """
        digest = sha256_of(source)
        existing = self._db.find_by_sha256(digest, session_id)
        if existing is not None:
            return existing, False
        target_dir = pdf_dir or self._config.paths.pdf_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{digest}.pdf"
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        return self._db.create_document(clean_file_name(file_name), digest, str(target), session_id), True

    def process(self, doc_id: int) -> DocumentRow | None:
        document = self._db.get_document(doc_id)
        if document is None:
            return None
        started = time.perf_counter()
        try:
            self._db.set_status(doc_id, "isleniyor")
            path = Path(document.stored_path)
            check = check_pdf(path)
            if check.status != "ok":
                self._db.set_status(doc_id, check.status, error=check.error, page_count=check.page_count)
                return self._db.get_document(doc_id)

            content = extract_document(path, self._config.extraction, check.page_labels, self._config.tables)
            readable = bool(content.readable_pages)
            chunks = self._chunker.chunk_document(content) if readable else []
            if not readable or not chunks:
                status = "okunamadi"
                chunks = []
            elif content.unreadable_pages:
                status = "kismi"
            else:
                status = "hazir"

            # Belge başlığı: PDF meta verisi, yoksa ilk sayfadaki en büyük puntolu satır. Yalnızca
            # kelime aramasına eklenir; embedding ve gösterilen metin değişmez.
            title = check.title or content.title_line
            vectors = self._embedder.embed_passages([c.index_text for c in chunks]) if chunks else []
            normalized = [normalize_for_index(keyword_text(title, c.index_text)) for c in chunks]
            pages = [PageRecord(p.page_number, p.page_label, p.status, p.raw_text) for p in content.pages]
            chunk_ids = self._db.save_document_content(
                doc_id,
                status,
                pages,
                chunks,
                normalized,
                vectors if chunks else np.empty((0, 0), dtype=np.float32),
                content.unreadable_pages,
                content.blank_pages,
                header_text="\n".join(content.header_lines),
                title=title or "",
            )
            if self._db.get_meta(INDEX_SIGNATURE_KEY) is None:
                self._db.set_meta(INDEX_SIGNATURE_KEY, index_signature(self._config))
            self._index.remove_document(doc_id)
            if status in ("hazir", "kismi"):
                self._index.add(chunk_ids, doc_id, vectors)
            # Çok kullanıcılı modda dosya adı kişisel veri içerebilir; loglanmaz.
            logger.info(
                "belge hazır id=%d dosya=%s durum=%s sayfa=%d parca=%d sure_s=%.2f",
                doc_id,
                "-" if self._config.sessions.multi else document.file_name,
                status,
                len(pages),
                len(chunk_ids),
                time.perf_counter() - started,
            )
        except Exception as exc:
            logger.exception("belge hazırlanamadı id=%d", doc_id)
            if self._db.get_document(doc_id) is not None:
                self._db.set_status(doc_id, "hata", error=str(exc)[:500])
        return self._db.get_document(doc_id)

    def delete(self, doc_id: int) -> DocumentRow | None:
        document = self._db.delete_document(doc_id)
        if document is None:
            return None
        self._index.remove_document(doc_id)
        try:
            Path(document.stored_path).unlink(missing_ok=True)
        except OSError:
            logger.warning("PDF dosyası silinemedi: %s", document.stored_path)
        return document


class IngestWorker:
    """Belgeleri tek iş parçacığında sırayla hazırlar; arayüzü bekletmez."""

    def __init__(self, service: IngestService):
        self._service = service
        self._queue: queue.Queue[int | None] = queue.Queue()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="ingest-worker", daemon=True)
            self._thread.start()

    def submit(self, doc_id: int) -> None:
        self._queue.put(doc_id)

    def stop(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout)
            self._thread = None

    def wait_idle(self) -> None:
        self._queue.join()

    def _run(self) -> None:
        while True:
            doc_id = self._queue.get()
            try:
                if doc_id is None:
                    return
                self._service.process(doc_id)
            finally:
                self._queue.task_done()
