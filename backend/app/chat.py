"""Sohbet ve konuşma uçları: tek seferlik cevap, SSE ile akışlı cevap, konuşma geçmişi."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from dataclasses import asdict
from typing import Any, AsyncIterator, Generator, Iterator

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.app.sessions import Session, SessionManager, copy_cookies
from backend.rag.answer import AnswerResult, AnswerService, ConversationNotFound
from backend.storage.db import Database

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 2000


class ChatRequest(BaseModel):
    soru: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    konusma_id: int | None = None
    belge_idleri: list[int] | None = None


class ConversationRequest(BaseModel):
    baslik: str = Field(default="Yeni konuşma", min_length=1, max_length=200)


def _event_json(event: dict[str, Any]) -> dict[str, Any]:
    if event["tip"] == "son":
        return {"tip": "son", "sonuc": event["sonuc"].to_json()}
    return event


def sse(events: Iterator[dict[str, Any]]) -> Iterator[str]:
    for event in events:
        data = json.dumps(_event_json(event), ensure_ascii=False)
        yield f"event: {event['tip']}\ndata: {data}\n\n"


async def stream_events(events: Generator[dict[str, Any], None, None]) -> AsyncIterator[str]:
    """Olayları tek bir iş parçacığında üretir; istemci ayrılınca üreticiyi açıkça kapatır.

    Starlette eşzamanlı üreticiyi bağlantı kopunca kapatmaz, çöp toplamaya bırakır; o sürede
    Ollama akışı açık kalıp üretmeye devam eder ve konuşmaya kayıt düşmez. Burada kapatma,
    üreticinin bir sonraki olayında (model akarken milisaniyeler içinde) yapılır.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    stop = threading.Event()

    def put(item: str | None) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:
            pass  # Olay döngüsü kapanmış; okuyan kalmadı.

    def produce() -> None:
        chunks = sse(events)
        try:
            for chunk in chunks:
                if stop.is_set():
                    break
                put(chunk)
        except Exception:
            logger.exception("akış üretilemedi")
        finally:
            chunks.close()
            events.close()
            put(None)

    threading.Thread(target=produce, name="chat-stream", daemon=True).start()
    try:
        while (chunk := await queue.get()) is not None:
            yield chunk
    finally:
        stop.set()


def build_router(db: Database, answers: AnswerService, sessions: SessionManager) -> APIRouter:
    """Bütün uçlar oturumu sunucu tarafında doğrular; başka oturumun konuşması 404 döner."""
    router = APIRouter(prefix="/api")

    def require_conversation(conv_id: int | None, session: Session) -> None:
        if conv_id is not None and db.get_conversation(conv_id, session.id) is None:
            raise HTTPException(status_code=404, detail="Konuşma bulunamadı")

    @router.post("/chat")
    def chat(request: ChatRequest, session: Session = Depends(sessions.resolve)) -> dict[str, Any]:
        require_conversation(request.konusma_id, session)
        try:
            result: AnswerResult = answers.ask(request.soru, request.konusma_id, request.belge_idleri, session)
        except ConversationNotFound:
            raise HTTPException(status_code=404, detail="Konuşma bulunamadı")
        return result.to_json()

    @router.post("/chat/stream")
    def chat_stream(request: ChatRequest, response: Response,
                    session: Session = Depends(sessions.resolve)) -> StreamingResponse:
        require_conversation(request.konusma_id, session)
        events = answers.ask_events(request.soru, request.konusma_id, request.belge_idleri, session)
        return copy_cookies(response, StreamingResponse(
            stream_events(events),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        ))

    @router.post("/conversations", status_code=201)
    def create_conversation(request: ConversationRequest,
                            session: Session = Depends(sessions.resolve)) -> dict[str, Any]:
        sessions.ensure(session)
        return asdict(db.create_conversation(request.baslik, session.id))

    @router.get("/conversations")
    def list_conversations(session: Session = Depends(sessions.resolve)) -> list[dict[str, Any]]:
        return [asdict(c) for c in db.list_conversations(session.id)]

    @router.get("/conversations/{conv_id}")
    def get_conversation(conv_id: int, session: Session = Depends(sessions.resolve)) -> dict[str, Any]:
        conversation = db.get_conversation(conv_id, session.id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Konuşma bulunamadı")
        return {**asdict(conversation), "mesajlar": [asdict(m) for m in db.get_messages(conv_id)]}

    @router.delete("/conversations/{conv_id}", status_code=204)
    def delete_conversation(conv_id: int, response: Response,
                            session: Session = Depends(sessions.resolve)) -> Response:
        if not db.delete_conversation(conv_id, session.id):
            raise HTTPException(status_code=404, detail="Konuşma bulunamadı")
        return copy_cookies(response, Response(status_code=204))

    return router
