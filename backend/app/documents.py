"""Belge yönetimi ve geliştirme amaçlı arama uçları.

Yükleme, gövdesi doğrudan PDF olan bir POST isteğiyle yapılır (`?file_name=`); böylece
multipart ayrıştırma için ek paket gerekmez. Bütün uçlar oturumu sunucu tarafında doğrular;
başka oturumun belgesi 404 döner. Çok kullanıcılı modda yükleme sınırları ([sessions]) uygulanır.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse

from backend.app.sessions import Session, SessionManager, copy_cookies
from backend.config import Config
from backend.rag.ingest import IngestService, IngestWorker, sha256_of
from backend.rag.pdf_check import check_pdf
from backend.rag.search import Searcher
from backend.storage.db import Database, DocumentRow

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"
BUSY_STATUSES = ("isleniyor",)


def document_json(document: DocumentRow) -> dict[str, Any]:
    data = asdict(document)
    data.pop("stored_path")
    data["searchable"] = document.searchable
    return data


def upload_limit_mb(config: Config) -> int:
    return config.sessions.max_upload_mb if config.sessions.multi else config.documents.max_upload_mb


def build_router(
    config: Config, db: Database, service: IngestService, worker: IngestWorker, searcher: Searcher,
    sessions: SessionManager,
) -> APIRouter:
    router = APIRouter(prefix="/api")
    limits = config.sessions
    max_mb = upload_limit_mb(config)
    max_bytes = max_mb * 1024 * 1024
    too_large = f"Dosya çok büyük (en fazla {max_mb} MB)"

    def require(doc_id: int, session: Session) -> DocumentRow:
        document = db.get_document(doc_id, session.id)
        if document is None:
            raise HTTPException(status_code=404, detail="Belge bulunamadı")
        return document

    def check_upload(path: Path, session: Session) -> None:
        """Çok kullanıcılı mod: sayfa ve belge sayısı sınırı. Aynı PDF'in yeniden yüklenmesi sayılmaz."""
        page_count = check_pdf(path).page_count
        if page_count > limits.max_pages:
            raise HTTPException(status_code=413, detail=f"PDF çok uzun (en fazla {limits.max_pages} sayfa)")
        if db.find_by_sha256(sha256_of(path), session.id) is None and \
                len(db.list_documents(session.id)) >= limits.max_documents:
            raise HTTPException(
                status_code=409,
                detail=f"En fazla {limits.max_documents} belge yükleyebilirsin. Yeni belge için birini sil.")

    @router.get("/documents")
    def list_documents(session: Session = Depends(sessions.resolve)) -> list[dict[str, Any]]:
        return [document_json(d) for d in db.list_documents(session.id)]

    @router.get("/documents/{doc_id}")
    def get_document(doc_id: int, session: Session = Depends(sessions.resolve)) -> dict[str, Any]:
        return document_json(require(doc_id, session))

    @router.post("/documents", status_code=202)
    async def upload_document(
        request: Request, response: Response, file_name: str = Query(..., min_length=1),
        session: Session = Depends(sessions.resolve),
    ) -> dict[str, Any]:
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > max_bytes:
            raise HTTPException(status_code=413, detail=too_large)
        day = sessions.day()
        if sessions.multi and session.ip_hash and \
                db.ip_uploads(session.ip_hash, day) >= limits.max_uploads_per_ip_per_day:
            raise HTTPException(status_code=429, detail="Bugünkü yükleme hakkın doldu. Yarın yeniden dene.")
        pdf_dir = sessions.pdf_dir(session.id)
        pdf_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=pdf_dir, suffix=".yukleniyor", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            size = 0
            head = b""
            async for chunk in request.stream():
                size += len(chunk)
                if size > max_bytes:
                    # Gövdenin kalanı okunmaz; yarım dosya diskte kalmaz.
                    tmp.close()
                    tmp_path.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail=too_large)
                if len(head) < len(PDF_MAGIC):
                    head += chunk[: len(PDF_MAGIC)]
                tmp.write(chunk)
        try:
            if not head.startswith(PDF_MAGIC):
                raise HTTPException(status_code=415, detail="Dosya PDF değil")
            if sessions.multi:
                await asyncio.to_thread(check_upload, tmp_path, session)
                sessions.ensure(session)
            document, created = await asyncio.to_thread(
                service.register, tmp_path, file_name, session.id, pdf_dir)
        finally:
            tmp_path.unlink(missing_ok=True)
        if created and sessions.multi and session.ip_hash:
            db.add_ip_upload(session.ip_hash, day)
        if created or document.status == "hata":
            worker.submit(document.id)
        else:
            response.status_code = 200
        return {"document": document_json(document), "created": created}

    @router.delete("/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: int, response: Response,
                        session: Session = Depends(sessions.resolve)) -> Response:
        document = require(doc_id, session)
        if document.status in BUSY_STATUSES:
            raise HTTPException(status_code=409, detail="Belge şu an hazırlanıyor; bitince silin")
        service.delete(doc_id)
        return copy_cookies(response, Response(status_code=204))

    @router.get("/documents/{doc_id}/file")
    def document_file(doc_id: int, response: Response,
                      session: Session = Depends(sessions.resolve)) -> FileResponse:
        document = require(doc_id, session)
        path = Path(document.stored_path)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="PDF dosyası bulunamadı")
        return copy_cookies(response, FileResponse(path, media_type="application/pdf", filename=document.file_name))

    @router.get("/search")
    def search(
        q: str = Query(..., min_length=1),
        doc_ids: list[int] | None = Query(None),
        previous: str | None = None,
    ) -> dict[str, Any]:
        # Geliştirme ucu; çok kullanıcılı modda kapalı (oturum kapsamı dışında arardı).
        if sessions.multi:
            raise HTTPException(status_code=404, detail="Not Found")
        result = searcher.search(q, doc_ids, previous)
        return {
            "query": result.query,
            "timings_ms": result.timings_ms,
            "hits": [asdict(hit) for hit in result.hits],
        }

    return router
