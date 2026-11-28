"""Anonim oturum (çok kullanıcılı mod): imzalı çerez, IP özeti ve süresi dolan oturumların silinmesi.

Çerez değeri `kimlik.imza`; imza HMAC-SHA256 ile `[sessions].secret_env` değişkenindeki anahtardan
üretilir. Oturum satırı yalnızca ilk yüklemede ya da ilk soruda oluşur; salt okuma istekleri satır
oluşturmaz. IP yalnızca HMAC özetiyle saklanır; ham IP, oturum kimliği ve belge içeriği loglanmaz.
Tek kullanıcı modunda (yerel) çerez verilmez, oturum her zaman `LOCAL`'dır.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from fastapi import Request, Response

from backend.config import MIN_SECRET_CHARS, Config, ConfigError
from backend.rag.vector_index import VectorIndex
from backend.storage.db import LOCAL, Database

logger = logging.getLogger(__name__)

Clock = Callable[[], datetime]


def utc_clock() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class Session:
    id: str
    ip_hash: str | None = None


LOCAL_SESSION = Session(LOCAL)


def copy_cookies(source: Response, target: Response) -> Response:
    """Doğrudan döndürülen yanıtlara (akış, dosya) dependency'nin koyduğu çerezi taşır."""
    for key, value in source.raw_headers:
        if key == b"set-cookie":
            target.raw_headers.append((key, value))
    return target


class SessionManager:
    def __init__(self, config: Config, db: Database, clock: Clock = utc_clock):
        self._config = config
        self._cfg = config.sessions
        self._db = db
        self._clock = clock
        self.multi = self._cfg.multi
        self._secret = b""
        if self.multi:
            secret = os.environ.get(self._cfg.secret_env, "")
            if len(secret) < MIN_SECRET_CHARS:
                raise ConfigError(
                    f"[sessions] mode = \"multi\" için {self._cfg.secret_env} ortam değişkeni en az "
                    f"{MIN_SECRET_CHARS} karakter olmalı")
            self._secret = secret.encode("utf-8")

    def _mac(self, message: str) -> str:
        return hmac.new(self._secret, message.encode("utf-8"), hashlib.sha256).hexdigest()

    def sign(self, session_id: str) -> str:
        return f"{session_id}.{self._mac('oturum:' + session_id)}"

    def verify(self, value: str | None) -> str | None:
        if not value or value.count(".") != 1:
            return None
        session_id, signature = value.split(".")
        if not session_id or not hmac.compare_digest(signature, self._mac("oturum:" + session_id)):
            return None
        return session_id

    @staticmethod
    def _forwarded(request: Request) -> list[str]:
        forwarded = request.headers.get("x-forwarded-for", "")
        return [p.strip() for p in forwarded.split(",") if p.strip()]

    def client_ip(self, request: Request) -> str | None:
        if self._cfg.trust_proxy:
            # Güvenilen proxy'ler kendi gördükleri adresi listenin sonuna ekler; soldaki girdileri
            # istemci kendisi yazabilir. `proxy_hops` arkadaki proxy sayısı kadar sağdan atlar.
            parts = self._forwarded(request)
            if parts:
                return parts[max(0, len(parts) - 1 - self._cfg.proxy_hops)]
        return request.client.host if request.client else None

    def log_proxy_diagnostics(self, request: Request) -> None:
        """Geçici tanı: hangi X-Forwarded-For girdisinin istemciyi gösterdiğini bulmak için girdi sayısı
        ve her girdinin kısa HMAC özeti. Ham IP yazılmaz."""
        parts = self._forwarded(request)
        client = request.client.host if request.client else ""
        logger.info("proxy tanı xff_sayisi=%d xff_ozetleri=%s istemci_ozeti=%s secilen_ozet=%s",
                    len(parts), ",".join(self._mac("ip:" + p)[:10] for p in parts) or "-",
                    self._mac("ip:" + client)[:10] if client else "-",
                    (self.ip_hash(request) or "-")[:10])

    def ip_hash(self, request: Request) -> str | None:
        ip = self.client_ip(request)
        return self._mac("ip:" + ip) if ip else None

    def day(self) -> str:
        return self._clock().date().isoformat()

    def now(self) -> str:
        return self._clock().isoformat(timespec="seconds")

    def resolve(self, request: Request, response: Response) -> Session:
        """Dependency: isteğin oturumu. Çok kullanıcılı modda çerez her yanıtta yenilenir."""
        if not self.multi:
            return LOCAL_SESSION
        if self._cfg.proxy_diagnostics:
            self.log_proxy_diagnostics(request)
        session_id = self.verify(request.cookies.get(self._cfg.cookie_name))
        if session_id is not None and self._db.is_revoked(session_id):
            session_id = None
        if session_id is None:
            session_id = secrets.token_urlsafe(32)
        else:
            self._db.touch_session(session_id, self.now())
        response.set_cookie(
            self._cfg.cookie_name,
            self.sign(session_id),
            max_age=int(self._cfg.retention_hours * 3600),
            path="/",
            secure=self._cfg.cookie_secure,
            httponly=True,
            samesite=self._cfg.cookie_samesite,
        )
        if self._cfg.cookie_partitioned:
            # Starlette `partitioned`'ı yalnızca Python 3.14+'ta destekliyor; öznitelik elle eklenir.
            index = max(i for i, (key, _) in enumerate(response.raw_headers) if key == b"set-cookie")
            key, value = response.raw_headers[index]
            response.raw_headers[index] = (key, value + b"; Partitioned")
        return Session(session_id, self.ip_hash(request))

    def expire_cookie(self, response: Response) -> Response:
        """Çerezi tarayıcıdan siler (süresi geçmiş Set-Cookie); sonraki istek yeni oturum alır."""
        response.delete_cookie(self._cfg.cookie_name, path="/", secure=self._cfg.cookie_secure, httponly=True,
                               samesite=self._cfg.cookie_samesite)
        if self._cfg.cookie_partitioned:
            key, value = response.raw_headers[-1]
            response.raw_headers[-1] = (key, value + b"; Partitioned")
        return response

    def ensure(self, session: Session) -> None:
        """Yükleme ve soruda oturum satırını oluşturur; tek kullanıcı modunda bir şey yapmaz."""
        if self.multi:
            self._db.ensure_session(session.id, self.now())

    def pdf_dir(self, session_id: str) -> Path:
        if not self.multi or session_id == LOCAL:
            return self._config.paths.pdf_dir
        # Klasör adı kimliğin kendisi değil özetidir; kimlik diskte ve loglarda görünmez.
        return self._config.paths.pdf_dir / hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def log_key(session_id: str) -> str:
        return hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:8]


class SessionCleaner:
    """Son etkinliği `retention_hours`'tan eski oturumların bütün verisini ve dosyalarını siler.

    Açılışta bir kez, sonra her `cleanup_interval_minutes` dakikada bir çalışır.
    """

    def __init__(self, config: Config, db: Database, index: VectorIndex, sessions: SessionManager,
                 clock: Clock = utc_clock):
        self._cfg = config.sessions
        self._db = db
        self._index = index
        self._sessions = sessions
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def purge(self, session_id: str, revoke: bool = False) -> int:
        """Oturumun bütün verisini siler: veritabanı (transaction), vektörler, PDF klasörü.
        Silinen belge sayısını döndürür."""
        documents = self._db.delete_session(session_id, revoke=revoke)
        for document in documents:
            self._index.remove_document(document.id)
        shutil.rmtree(self._sessions.pdf_dir(session_id), ignore_errors=True)
        return len(documents)

    def run_once(self) -> int:
        now = self._clock()
        before = (now - timedelta(hours=self._cfg.retention_hours)).isoformat(timespec="seconds")
        expired = self._db.expired_sessions(before)
        for session_id in expired:
            self.purge(session_id)
        # Günlük sayaçlar yalnızca bugün ve dün için gerekir.
        self._db.delete_old_usage((now - timedelta(days=2)).date().isoformat(), revoked_before=before)
        if expired:
            logger.info("süresi dolan oturum silindi sayi=%d", len(expired))
        return len(expired)

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="session-cleaner", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None

    def _run(self) -> None:
        while not self._stop.wait(self._cfg.cleanup_interval_minutes * 60):
            try:
                self.run_once()
            except Exception:
                logger.exception("oturum temizliği başarısız")
