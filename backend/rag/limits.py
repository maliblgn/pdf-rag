"""Çok kullanıcılı modun kullanım sınırları: oturum/IP başına günlük soru hakkı, site geneli günlük
token bütçesi ve model çağrı kuyruğu (dakikalık token sınırı).

Sayaçlar SQLite'ta tutulur ve UTC günüyle sıfırlanır; harcama sağlayıcının bildirdiği token'la
sayılır. Disk kalıcı değilse yeniden başlatmada sıfırlanabilirler; son koruma sağlayıcının kotasıdır.
"""

from __future__ import annotations

import collections
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator

from backend.config import SessionsConfig
from backend.storage.db import Database

WINDOW_SECONDS = 60.0


class LimitReached(Exception):
    """Sınır doldu; `status` kullanıcıya gösterilecek sistem durumu."""

    def __init__(self, status: str):
        super().__init__(status)
        self.status = status


@dataclass
class Usage:
    """Model çağrısının gerçek harcaması (sağlayıcının bildirdiği istem + cevap token'ı)."""
    tokens: int = 0


class UsageLimits:
    def __init__(self, cfg: SessionsConfig, db: Database, day: Callable[[], str],
                 monotonic: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self._cfg = cfg
        self._db = db
        self._day = day
        self._monotonic = monotonic
        self._sleep = sleep
        self._lock = threading.Lock()
        self._window: collections.deque[tuple[float, int]] = collections.deque()

    def take_question(self, session_id: str, ip_hash: str | None) -> tuple[bool, str]:
        """Bir soru hakkı düşer; (alındı mı, gün) döner. Gün, iade için saklanır."""
        day = self._day()
        reason = self._db.consume_question(session_id, ip_hash, day, self._cfg.max_questions_per_day,
                                           self._cfg.max_questions_per_ip_per_day)
        return reason is None, day

    def refund_question(self, session_id: str, ip_hash: str | None, day: str) -> None:
        self._db.refund_question(session_id, ip_hash, day)

    def _window_tokens(self, now: float) -> int:
        while self._window and now - self._window[0][0] >= WINDOW_SECONDS:
            self._window.popleft()
        return sum(tokens for _, tokens in self._window)

    @contextmanager
    def model_call(self, estimate: int) -> Iterator[Usage]:
        """Model çağrılarını tek sırada yürütür.

        Sıra `model_queue_timeout_seconds` içinde gelmezse ya da dakika penceresi bu süre içinde
        açılmazsa `yogun`; günlük bütçe tahmini karşılamıyorsa `kota_doldu`. Çıkışta gerçek harcama
        (bilinmiyorsa tahmin) günlük sayaca ve dakika penceresine yazılır.
        """
        started = self._monotonic()
        timeout = self._cfg.model_queue_timeout_seconds
        if not self._lock.acquire(timeout=timeout):
            raise LimitReached("yogun")
        try:
            day = self._day()
            if self._db.tokens_used(day) + estimate > self._cfg.daily_token_budget:
                raise LimitReached("kota_doldu")
            while True:
                now = self._monotonic()
                if self._window_tokens(now) + estimate <= self._cfg.tokens_per_minute or not self._window:
                    break
                wait = self._window[0][0] + WINDOW_SECONDS - now
                if now - started + wait > timeout:
                    raise LimitReached("yogun")
                self._sleep(wait)
            usage = Usage()
            try:
                yield usage
            finally:
                spent = usage.tokens or estimate
                self._window.append((self._monotonic(), spent))
                self._db.add_tokens(day, spent)
        finally:
            self._lock.release()

    def tokens_used_today(self) -> int:
        return self._db.tokens_used(self._day())
