"""FastAPI uygulaması. `create_app` uvicorn'a fabrika olarak verilir."""

from __future__ import annotations

import asyncio
import logging
import mimetypes
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from backend.app.chat import build_router as build_chat_router
from backend.app.documents import build_router, upload_limit_mb
from backend.app.logging_setup import setup_logging
from backend.app.sessions import Session, SessionCleaner, SessionManager
from backend.config import Config, load_config
from backend.rag.answer import AnswerService
from backend.rag.embedding import Embedder
from backend.rag.ingest import IngestService, IngestWorker
from backend.rag.limits import UsageLimits
from backend.rag.llm import LLMClient, LLMError, make_llm_client
from backend.rag.qwen_tokens import QwenTokenCounter
from backend.rag.search import Searcher
from backend.rag.vector_index import VectorIndex
from backend.storage.db import Database

logger = logging.getLogger(__name__)

# Uygulama kapanırken yarıda kalmış belgeler açılışta yeniden kuyruğa alınır.
RESUME_STATUSES = ("kuyrukta", "isleniyor")


def warm_up_model(llm: LLMClient) -> None:
    """Modeli belleğe yükler; Ollama'ya ulaşılamazsa yalnızca uyarı loglar."""
    try:
        seconds = llm.warmup()
        logger.info("model ısıtıldı sure_s=%.1f", seconds)
    except LLMError as exc:
        logger.warning("model ısıtılamadı: %s", exc)


def create_app(
    config: Config | None = None,
    llm: LLMClient | None = None,
    embedder: Embedder | None = None,
    tokens: QwenTokenCounter | None = None,
) -> FastAPI:
    config = config or load_config()
    setup_logging(config)
    llm = llm or make_llm_client(config)
    embedder = embedder or Embedder(config.embedding)
    db = Database(config.paths.db_path)
    index = VectorIndex()
    service = IngestService(config, db, embedder, index)
    worker = IngestWorker(service)
    searcher = Searcher(config.search, db, index, embedder)
    tokens = tokens or QwenTokenCounter(config.answer)
    sessions = SessionManager(config, db)
    limits = UsageLimits(config.sessions, db, sessions.day) if sessions.multi else None
    cleaner = SessionCleaner(config, db, index, sessions) if sessions.multi else None
    answers = AnswerService(config, db, searcher, llm, tokens, limits)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            await asyncio.to_thread(embedder.load)
        except Exception:
            # Sunucu yine açılır; durum /api/health üzerinden görünür.
            logger.exception("embedding modeli yüklenemedi")
        try:
            await asyncio.to_thread(tokens.load)
        except Exception:
            logger.exception("Qwen tokenizer yüklenemedi")
        if config.answer.warmup_on_start and config.llm.provider == "ollama":
            threading.Thread(target=warm_up_model, args=(llm,), name="model-warmup", daemon=True).start()
        if cleaner is not None:
            # Açılışta süresi dolan oturumlar silinir; sonra periyodik olarak.
            await asyncio.to_thread(cleaner.run_once)
            cleaner.start()
        await asyncio.to_thread(index.load, db.iter_vectors())
        if service.reindex_required():
            logger.warning("indeks ayarları değişmiş; belgeler yeniden indekslenmeli")
        worker.start()
        for document in db.documents_with_status(RESUME_STATUSES):
            worker.submit(document.id)
        yield
        if cleaner is not None:
            cleaner.stop()
        worker.stop(timeout=30)
        llm.close()

    app = FastAPI(title="Yerel PDF RAG", lifespan=lifespan)
    app.state.config = config
    app.state.llm = llm
    app.state.embedder = embedder
    app.state.db = db
    app.state.index = index
    app.state.worker = worker
    app.state.sessions = sessions
    app.state.limits = limits
    app.state.cleaner = cleaner
    app.include_router(build_router(config, db, service, worker, searcher, sessions))
    app.include_router(build_chat_router(db, answers, sessions))

    @app.get("/api/oturum")
    def session_info(session: Session = Depends(sessions.resolve)) -> dict[str, Any]:
        """Oturumun sınırları ve bugünkü kullanımı (arayüz için, C3)."""
        s = config.sessions
        if not sessions.multi:
            return {"mod": "single"}
        used = db.questions_used(session.id, sessions.day())
        return {
            "mod": "multi",
            "belge_sayisi": len(db.list_documents(session.id)),
            "belge_siniri": s.max_documents,
            "kalan_soru": max(0, s.max_questions_per_day - used),
            "soru_siniri": s.max_questions_per_day,
            "max_upload_mb": s.max_upload_mb,
            "max_sayfa": s.max_pages,
            "silinme_saat": s.retention_hours,
            "site_kotasi_doldu": limits.tokens_used_today() >= s.daily_token_budget,
        }

    @app.delete("/api/oturum", status_code=204)
    def delete_session(session: Session = Depends(sessions.resolve)) -> Response:
        """Oturumun bütün verisini hemen siler ve çerezi geçersiz kılar ("Belgelerimi şimdi sil")."""
        if cleaner is None:
            raise HTTPException(status_code=404, detail="Not Found")
        removed = cleaner.purge(session.id, revoke=True)
        logger.info("oturum kullanıcı isteğiyle silindi belge=%d", removed)
        return sessions.expire_cookie(Response(status_code=204))

    @app.get("/api/health")
    def health(session: Session = Depends(sessions.resolve)) -> dict[str, Any]:
        # Anahtar arayüz değişmesin diye "ollama" kalır; sağlayıcı "provider" alanında.
        ollama: dict[str, Any] = {
            "provider": config.llm.provider,
            "reachable": False,
            "version": None,
            "model": config.model_name,
            "model_available": False,
            "error": None,
        }
        try:
            if config.llm.provider == "ollama":
                ollama["version"] = llm.version()
            ollama["model_available"] = llm.has_model()
            ollama["reachable"] = True
            if not ollama["model_available"]:
                missing = "Model kurulu değil" if config.llm.provider == "ollama" else "Model sağlayıcıda bulunamadı"
                ollama["error"] = f"{missing}: {config.model_name}"
        except LLMError as exc:
            ollama["error"] = str(exc)

        embedding = {"model": config.embedding.model, "loaded": embedder.is_loaded}
        tokenizer = {"repo": config.answer.tokenizer_repo, "loaded": tokens.is_loaded}
        # Çok kullanıcılı modda sayılar yalnızca bu oturumun belgelerinden; diğer oturumlar görünmez.
        documents = db.list_documents(session.id)
        index_info = {
            "documents": len(documents),
            "searchable_documents": sum(d.searchable for d in documents),
            "chunks": sum(d.chunk_count for d in documents) if sessions.multi else len(index),
            "reindex_required": service.reindex_required(),
        }
        ok = ollama["reachable"] and ollama["model_available"] and embedding["loaded"] and tokenizer["loaded"]
        return {
            "status": "ok" if ok else "degraded",
            "ollama": ollama,
            "embedding": embedding,
            "tokenizer": tokenizer,
            "index": index_info,
            "documents": {"max_upload_mb": upload_limit_mb(config)},
        }

    mount_frontend(app, config.paths.frontend_dist)
    return app


MISSING_FRONTEND_HTML = """<!doctype html><html lang="tr"><meta charset="utf-8">
<title>Yerel PDF Soru-Cevap</title>
<p>Arayüz derlenmemiş. Proje kökünde şu komutları çalıştırın:</p>
<pre>npm --prefix frontend install
npm --prefix frontend run build</pre>
<p>Sunucu çalışıyor: <a href="/api/health">/api/health</a></p></html>"""


def mount_frontend(app: FastAPI, dist: Path) -> None:
    """Derlenmiş arayüzü "/" altında sunar; API yolları önce kayıtlı olduğu için öncelikli kalır."""
    # Windows'un MIME tablosu .mjs'yi tanımıyor; text/plain gelen PDF.js modül worker'ını
    # tarayıcı reddeder. wasm doğru tiple gelirse akışla derlenir.
    mimetypes.add_type("text/javascript", ".mjs")
    mimetypes.add_type("application/wasm", ".wasm")
    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
        return
    logger.warning("arayüz derlenmemiş: %s bulunamadı", dist / "index.html")

    @app.get("/", include_in_schema=False)
    def missing_frontend() -> HTMLResponse:
        return HTMLResponse(MISSING_FRONTEND_HTML)
