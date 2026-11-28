"""SQLite deposu: belgeler, sayfalar, parçalar (vektörler dahil), FTS5 ve indeks bilgisi.

Belge içeriğinin yazılması, belge silme ve oturum silme tek transaction içinde yapılır. Her işlem
kısa ömürlü kendi bağlantısını açar; WAL kipi arka plan işçisi yazarken okumaya izin verir.

Belgeler ve konuşmalar bir oturuma (`session_id`) bağlıdır; yerel tek kullanıcı modunda oturum
`LOCAL` (boş dize). Sorgu metotlarında `session_id=None` kapsamsızdır (işçi, CLI, değerlendirme);
uçlar her zaman oturumu açıkça verir.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from backend.rag.chunking import Chunk

STATUSES = ("kuyrukta", "isleniyor", "hazir", "kismi", "okunamadi", "sifreli", "bozuk", "hata")
SEARCHABLE_STATUSES = ("hazir", "kismi")
LOCAL = ""

DOCUMENT_COLUMNS = ("id", "session_id", "file_name", "sha256", "stored_path", "status", "page_count",
                    "unreadable_pages", "blank_pages", "chunk_count", "header_text", "title", "error",
                    "created_at", "updated_at")

DOCUMENTS_TABLE = """
CREATE TABLE IF NOT EXISTS {name} (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL DEFAULT '',
    file_name TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    status TEXT NOT NULL,
    page_count INTEGER NOT NULL DEFAULT 0,
    unreadable_pages TEXT NOT NULL DEFAULT '[]',
    blank_pages TEXT NOT NULL DEFAULT '[]',
    chunk_count INTEGER NOT NULL DEFAULT 0,
    header_text TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (session_id, sha256)
);
"""

SCHEMA = DOCUMENTS_TABLE.format(name="documents") + """
CREATE TABLE IF NOT EXISTS pages (
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    page_label TEXT,
    status TEXT NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (document_id, page_number)
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ord INTEGER NOT NULL,
    page_number INTEGER NOT NULL,
    page_label TEXT,
    section_title TEXT,
    text TEXT NOT NULL,
    model_text TEXT NOT NULL DEFAULT '',
    table_key TEXT NOT NULL DEFAULT '',
    index_text TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks(document_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    norm_text, tokenize = 'unicode61 remove_diacritics 0'
);
CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    status TEXT,
    payload TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation_id, id);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    question_day TEXT NOT NULL DEFAULT '',
    question_count INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS ip_usage (
    ip_hash TEXT NOT NULL,
    day TEXT NOT NULL,
    questions INTEGER NOT NULL DEFAULT 0,
    uploads INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (ip_hash, day)
);
CREATE TABLE IF NOT EXISTS token_usage (
    day TEXT PRIMARY KEY,
    tokens INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS revoked_sessions (
    id TEXT PRIMARY KEY,
    revoked_at TEXT NOT NULL
);
"""

# Eski veritabanında oturum sütunları göçten sonra eklendiği için indeksler ayrıca kurulur.
INDEXES = """
CREATE INDEX IF NOT EXISTS documents_session ON documents(session_id);
CREATE INDEX IF NOT EXISTS conversations_session ON conversations(session_id);
CREATE INDEX IF NOT EXISTS sessions_last_seen ON sessions(last_seen_at);
"""


@dataclass(frozen=True)
class DocumentRow:
    id: int
    file_name: str
    sha256: str
    stored_path: str
    status: str
    page_count: int
    unreadable_pages: list[int]
    blank_pages: list[int]
    chunk_count: int
    error: str | None
    created_at: str
    updated_at: str

    @property
    def searchable(self) -> bool:
        return self.status in SEARCHABLE_STATUSES


@dataclass(frozen=True)
class ChunkRow:
    id: int
    document_id: int
    file_name: str
    ord: int
    page_number: int
    page_label: str | None
    section_title: str | None
    text: str
    model_text: str = ""
    table_key: str = ""


@dataclass(frozen=True)
class ConversationRow:
    id: int
    title: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class SessionRow:
    id: str
    created_at: str
    last_seen_at: str
    question_day: str
    question_count: int


@dataclass(frozen=True)
class MessageRow:
    id: int
    conversation_id: int
    role: str
    content: str
    status: str | None
    payload: dict
    created_at: str


@dataclass(frozen=True)
class PageRecord:
    page_number: int
    page_label: str | None
    status: str
    text: str


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _scope(session_id: str | None, column: str = "session_id") -> tuple[str, tuple]:
    """`session_id=None` kapsamsız; aksi halde yalnızca o oturumun kayıtları."""
    if session_id is None:
        return "", ()
    return f" AND {column} = ?", (session_id,)


def _document(row: sqlite3.Row) -> DocumentRow:
    return DocumentRow(
        id=row["id"],
        file_name=row["file_name"],
        sha256=row["sha256"],
        stored_path=row["stored_path"],
        status=row["status"],
        page_count=row["page_count"],
        unreadable_pages=json.loads(row["unreadable_pages"]),
        blank_pages=json.loads(row["blank_pages"]),
        chunk_count=row["chunk_count"],
        error=row["error"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class Database:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(documents)")}
            # Eski veritabanı: eksik sütunlar eklenir; içerik yeniden indekslemede dolar.
            for column in ("header_text", "title"):
                if column not in columns:
                    conn.execute(f"ALTER TABLE documents ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
            chunk_columns = {row["name"] for row in conn.execute("PRAGMA table_info(chunks)")}
            for column in ("model_text", "table_key"):
                if column not in chunk_columns:
                    conn.execute(f"ALTER TABLE chunks ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
            if "session_id" not in columns:
                self._migrate_documents(conn)
            conversation_columns = {row["name"] for row in conn.execute("PRAGMA table_info(conversations)")}
            if "session_id" not in conversation_columns:
                conn.execute("ALTER TABLE conversations ADD COLUMN session_id TEXT NOT NULL DEFAULT ''")
            conn.executescript(INDEXES)

    @staticmethod
    def _migrate_documents(conn: sqlite3.Connection) -> None:
        """Eski şema: sha256 tüm veritabanında tekil. SQLite kısıtı değiştirmeye izin vermediği için
        tablo yeniden kurulur; satırlar yerel oturuma (`LOCAL`) geçer, kimlikler korunur."""
        old = [c for c in DOCUMENT_COLUMNS if c != "session_id"]
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(DOCUMENTS_TABLE.format(name="documents_yeni"))
            conn.execute(f"INSERT INTO documents_yeni ({', '.join(old)}) SELECT {', '.join(old)} FROM documents")
            conn.execute("DROP TABLE documents")
            conn.execute("ALTER TABLE documents_yeni RENAME TO documents")
            if conn.execute("PRAGMA foreign_key_check").fetchall():
                raise sqlite3.IntegrityError("göç sonrası yabancı anahtar hatası")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
        conn.execute("PRAGMA foreign_keys=ON")

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    # Belgeler

    def create_document(self, file_name: str, sha256: str, stored_path: str,
                        session_id: str = LOCAL) -> DocumentRow:
        now = _now()
        with self._transaction() as conn:
            cur = conn.execute(
                "INSERT INTO documents (session_id, file_name, sha256, stored_path, status, created_at,"
                " updated_at) VALUES (?, ?, ?, ?, 'kuyrukta', ?, ?)",
                (session_id, file_name, sha256, stored_path, now, now),
            )
            doc_id = cur.lastrowid
        document = self.get_document(doc_id)
        assert document is not None
        return document

    def get_document(self, doc_id: int, session_id: str | None = None) -> DocumentRow | None:
        where, params = _scope(session_id)
        with self._connection() as conn:
            row = conn.execute(f"SELECT * FROM documents WHERE id = ?{where}", (doc_id, *params)).fetchone()
        return _document(row) if row else None

    def find_by_sha256(self, sha256: str, session_id: str = LOCAL) -> DocumentRow | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE sha256 = ? AND session_id = ?", (sha256, session_id)
            ).fetchone()
        return _document(row) if row else None

    def list_documents(self, session_id: str | None = None) -> list[DocumentRow]:
        where, params = _scope(session_id)
        with self._connection() as conn:
            rows = conn.execute(f"SELECT * FROM documents WHERE 1 = 1{where} ORDER BY id", params).fetchall()
        return [_document(r) for r in rows]

    def documents_with_status(self, statuses: Sequence[str]) -> list[DocumentRow]:
        marks = ",".join("?" * len(statuses))
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM documents WHERE status IN ({marks}) ORDER BY id", tuple(statuses)
            ).fetchall()
        return [_document(r) for r in rows]

    def set_status(
        self, doc_id: int, status: str, error: str | None = None, page_count: int | None = None
    ) -> None:
        if status not in STATUSES:
            raise ValueError(f"bilinmeyen durum: {status}")
        with self._transaction() as conn:
            conn.execute(
                "UPDATE documents SET status = ?, error = ?, page_count = COALESCE(?, page_count),"
                " updated_at = ? WHERE id = ?",
                (status, error, page_count, _now(), doc_id),
            )

    def save_document_content(
        self,
        doc_id: int,
        status: str,
        pages: Sequence[PageRecord],
        chunks: Sequence[Chunk],
        normalized_texts: Sequence[str],
        vectors: np.ndarray,
        unreadable_pages: Sequence[int],
        blank_pages: Sequence[int],
        header_text: str = "",
        title: str = "",
    ) -> list[int]:
        """Sayfaları, parçaları, vektörleri ve FTS kayıtlarını tek transaction'da yazar.

        Belgenin önceki içeriği (yeniden işleme) aynı transaction içinde silinir.
        Yeni parça kimliklerini sırasıyla döndürür.
        """
        if status not in STATUSES:
            raise ValueError(f"bilinmeyen durum: {status}")
        if not (len(chunks) == len(normalized_texts) == len(vectors)):
            raise ValueError("parça, normalize metin ve vektör sayıları eşit olmalı")
        chunk_ids: list[int] = []
        with self._transaction() as conn:
            if conn.execute("SELECT 1 FROM documents WHERE id = ?", (doc_id,)).fetchone() is None:
                raise LookupError(f"belge yok: {doc_id}")
            self._delete_content(conn, doc_id)
            conn.executemany(
                "INSERT INTO pages (document_id, page_number, page_label, status, text) VALUES (?, ?, ?, ?, ?)",
                [(doc_id, p.page_number, p.page_label, p.status, p.text) for p in pages],
            )
            for ord_, (chunk, norm, vector) in enumerate(zip(chunks, normalized_texts, vectors)):
                cur = conn.execute(
                    "INSERT INTO chunks (document_id, ord, page_number, page_label, section_title,"
                    " text, model_text, table_key, index_text, token_count, embedding)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        doc_id,
                        ord_,
                        chunk.page_number,
                        chunk.page_label,
                        chunk.section_title,
                        chunk.text,
                        chunk.model_text or chunk.text,
                        chunk.table_key,
                        chunk.index_text,
                        chunk.token_count,
                        np.asarray(vector, dtype=np.float32).tobytes(),
                    ),
                )
                chunk_id = cur.lastrowid
                conn.execute("INSERT INTO chunks_fts (rowid, norm_text) VALUES (?, ?)", (chunk_id, norm))
                chunk_ids.append(chunk_id)
            conn.execute(
                "UPDATE documents SET status = ?, error = NULL, page_count = ?, unreadable_pages = ?,"
                " blank_pages = ?, chunk_count = ?, header_text = ?, title = ?, updated_at = ? WHERE id = ?",
                (
                    status,
                    len(pages),
                    json.dumps(list(unreadable_pages)),
                    json.dumps(list(blank_pages)),
                    len(chunk_ids),
                    header_text,
                    title,
                    _now(),
                    doc_id,
                ),
            )
        return chunk_ids

    @staticmethod
    def _delete_content(conn: sqlite3.Connection, doc_id: int) -> None:
        conn.execute(
            "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE document_id = ?)",
            (doc_id,),
        )
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
        conn.execute("DELETE FROM pages WHERE document_id = ?", (doc_id,))

    def delete_document(self, doc_id: int) -> DocumentRow | None:
        document = self.get_document(doc_id)
        if document is None:
            return None
        with self._transaction() as conn:
            self._delete_content(conn, doc_id)
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return document

    # Parçalar ve arama

    def iter_vectors(self) -> Iterator[tuple[int, int, bytes]]:
        """Aranabilir belgelerin (chunk_id, document_id, vektör) kayıtları."""
        marks = ",".join("?" * len(SEARCHABLE_STATUSES))
        with self._connection() as conn:
            yield from conn.execute(
                "SELECT c.id, c.document_id, c.embedding FROM chunks c JOIN documents d"
                f" ON d.id = c.document_id WHERE d.status IN ({marks}) ORDER BY c.id",
                SEARCHABLE_STATUSES,
            )

    def keyword_search(
        self, match_query: str, limit: int, doc_ids: Sequence[int] | None = None
    ) -> list[tuple[int, float]]:
        """FTS5 BM25 araması; (chunk_id, bm25) — küçük skor daha iyi."""
        params: list[object] = [match_query, *SEARCHABLE_STATUSES]
        doc_filter = ""
        if doc_ids is not None:
            if not doc_ids:
                return []
            doc_filter = f" AND c.document_id IN ({','.join('?' * len(doc_ids))})"
            params.extend(doc_ids)
        params.append(limit)
        status_marks = ",".join("?" * len(SEARCHABLE_STATUSES))
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT f.rowid AS id, bm25(chunks_fts) AS score FROM chunks_fts f"
                " JOIN chunks c ON c.id = f.rowid JOIN documents d ON d.id = c.document_id"
                f" WHERE chunks_fts MATCH ? AND d.status IN ({status_marks}){doc_filter}"
                " ORDER BY score LIMIT ?",
                params,
            ).fetchall()
        return [(r["id"], r["score"]) for r in rows]

    def get_chunks(self, chunk_ids: Sequence[int]) -> dict[int, ChunkRow]:
        if not chunk_ids:
            return {}
        marks = ",".join("?" * len(chunk_ids))
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT c.id, c.document_id, d.file_name, c.ord, c.page_number, c.page_label,"
                " c.section_title, c.text, c.model_text, c.table_key"
                " FROM chunks c JOIN documents d ON d.id = c.document_id"
                f" WHERE c.id IN ({marks})",
                tuple(chunk_ids),
            ).fetchall()
        return {
            r["id"]: ChunkRow(
                id=r["id"],
                document_id=r["document_id"],
                file_name=r["file_name"],
                ord=r["ord"],
                page_number=r["page_number"],
                page_label=r["page_label"],
                section_title=r["section_title"],
                text=r["text"],
                model_text=r["model_text"] or r["text"],
                table_key=r["table_key"],
            )
            for r in rows
        }

    def get_chunks_by_ord(self, doc_id: int, ords: Sequence[int]) -> dict[int, ChunkRow]:
        """Belgedeki verilen sıra numaralarındaki parçalar (komşu bağlam için); anahtar: ord."""
        if not ords:
            return {}
        marks = ",".join("?" * len(ords))
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT c.id FROM chunks c WHERE c.document_id = ?"
                f" AND c.ord IN ({marks})",
                (doc_id, *ords),
            ).fetchall()
        chunks = self.get_chunks([r["id"] for r in rows])
        return {c.ord: c for c in chunks.values()}

    def get_document_headers(self, doc_ids: Sequence[int]) -> dict[int, str]:
        """Belgelerin üst bilgi satırları (gövdeden ayıklanan tekrar eden satırlar)."""
        if not doc_ids:
            return {}
        marks = ",".join("?" * len(doc_ids))
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT id, header_text FROM documents WHERE id IN ({marks})", tuple(doc_ids)
            ).fetchall()
        return {r["id"]: r["header_text"] for r in rows if r["header_text"]}

    def get_pages(self, doc_id: int) -> list[PageRecord]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT page_number, page_label, status, text FROM pages WHERE document_id = ?"
                " ORDER BY page_number",
                (doc_id,),
            ).fetchall()
        return [PageRecord(r["page_number"], r["page_label"], r["status"], r["text"]) for r in rows]

    def count_fts_rows(self) -> int:
        with self._connection() as conn:
            return conn.execute("SELECT count(*) FROM chunks_fts").fetchone()[0]

    # İndeks bilgisi

    def get_meta(self, key: str) -> str | None:
        with self._connection() as conn:
            row = conn.execute("SELECT value FROM index_meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._transaction() as conn:
            conn.execute(
                "INSERT INTO index_meta (key, value) VALUES (?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # Sohbet geçmişi

    def create_conversation(self, title: str, session_id: str = LOCAL) -> ConversationRow:
        now = _now()
        with self._transaction() as conn:
            cur = conn.execute(
                "INSERT INTO conversations (session_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (session_id, title, now, now),
            )
            conv_id = cur.lastrowid
        conversation = self.get_conversation(conv_id)
        assert conversation is not None
        return conversation

    def get_conversation(self, conv_id: int, session_id: str | None = None) -> ConversationRow | None:
        where, params = _scope(session_id)
        with self._connection() as conn:
            row = conn.execute(
                f"SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?{where}",
                (conv_id, *params),
            ).fetchone()
        return ConversationRow(**dict(row)) if row else None

    def list_conversations(self, session_id: str | None = None) -> list[ConversationRow]:
        where, params = _scope(session_id)
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT id, title, created_at, updated_at FROM conversations WHERE 1 = 1{where}"
                " ORDER BY updated_at DESC, id DESC",
                params,
            ).fetchall()
        return [ConversationRow(**dict(r)) for r in rows]

    def delete_conversation(self, conv_id: int, session_id: str | None = None) -> bool:
        where, params = _scope(session_id)
        with self._transaction() as conn:
            cur = conn.execute(f"DELETE FROM conversations WHERE id = ?{where}", (conv_id, *params))
        return cur.rowcount > 0

    def add_message(
        self, conv_id: int, role: str, content: str, status: str | None = None, payload: dict | None = None
    ) -> MessageRow:
        now = _now()
        with self._transaction() as conn:
            cur = conn.execute(
                "INSERT INTO messages (conversation_id, role, content, status, payload, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (conv_id, role, content, status, json.dumps(payload or {}, ensure_ascii=False), now),
            )
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id))
            message_id = cur.lastrowid
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
        return _message(row)

    def get_messages(self, conv_id: int, last: int | None = None) -> list[MessageRow]:
        """Konuşmanın mesajları eskiden yeniye; `last` verilirse yalnızca son o kadarı."""
        with self._connection() as conn:
            if last is None:
                rows = conn.execute(
                    "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (conv_id,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM (SELECT * FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?)"
                    " ORDER BY id",
                    (conv_id, last),
                ).fetchall()
        return [_message(r) for r in rows]

    # Oturumlar ve sayaçlar (çok kullanıcılı mod). Zamanlar UTC; günler "YYYY-MM-DD" (UTC).

    def get_session(self, session_id: str) -> SessionRow | None:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return SessionRow(**dict(row)) if row else None

    def ensure_session(self, session_id: str, now: str | None = None) -> None:
        """Oturum satırını oluşturur (yoksa) ve son etkinliği günceller."""
        now = now or utc_now()
        with self._transaction() as conn:
            conn.execute(
                "INSERT INTO sessions (id, created_at, last_seen_at) VALUES (?, ?, ?)"
                " ON CONFLICT(id) DO UPDATE SET last_seen_at = excluded.last_seen_at",
                (session_id, now, now),
            )

    def touch_session(self, session_id: str, now: str | None = None) -> None:
        """Var olan oturumun son etkinliğini günceller; satır oluşturmaz."""
        with self._transaction() as conn:
            conn.execute("UPDATE sessions SET last_seen_at = ? WHERE id = ?", (now or utc_now(), session_id))

    def consume_question(self, session_id: str, ip_hash: str | None, day: str,
                         per_session: int, per_ip: int) -> str | None:
        """Oturum ve IP sayacından bir soru hakkı düşer (tek transaction). Hak yoksa sebebi döner
        ("oturum" / "ip") ve hiçbir sayaç değişmez."""
        now = utc_now()
        with self._transaction() as conn:
            conn.execute("INSERT OR IGNORE INTO sessions (id, created_at, last_seen_at) VALUES (?, ?, ?)",
                         (session_id, now, now))
            row = conn.execute("SELECT question_day, question_count FROM sessions WHERE id = ?",
                               (session_id,)).fetchone()
            used = row["question_count"] if row["question_day"] == day else 0
            if used >= per_session:
                return "oturum"
            if ip_hash is not None:
                ip_row = conn.execute("SELECT questions FROM ip_usage WHERE ip_hash = ? AND day = ?",
                                      (ip_hash, day)).fetchone()
                if ip_row is not None and ip_row["questions"] >= per_ip:
                    return "ip"
                conn.execute(
                    "INSERT INTO ip_usage (ip_hash, day, questions) VALUES (?, ?, 1)"
                    " ON CONFLICT(ip_hash, day) DO UPDATE SET questions = questions + 1",
                    (ip_hash, day),
                )
            conn.execute("UPDATE sessions SET question_day = ?, question_count = ?, last_seen_at = ? WHERE id = ?",
                         (day, used + 1, now, session_id))
        return None

    def refund_question(self, session_id: str, ip_hash: str | None, day: str) -> None:
        with self._transaction() as conn:
            conn.execute(
                "UPDATE sessions SET question_count = question_count - 1"
                " WHERE id = ? AND question_day = ? AND question_count > 0",
                (session_id, day),
            )
            if ip_hash is not None:
                conn.execute(
                    "UPDATE ip_usage SET questions = questions - 1 WHERE ip_hash = ? AND day = ? AND questions > 0",
                    (ip_hash, day),
                )

    def questions_used(self, session_id: str, day: str) -> int:
        row = self.get_session(session_id)
        return row.question_count if row and row.question_day == day else 0

    def ip_uploads(self, ip_hash: str, day: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT uploads FROM ip_usage WHERE ip_hash = ? AND day = ?", (ip_hash, day)).fetchone()
        return row["uploads"] if row else 0

    def add_ip_upload(self, ip_hash: str, day: str) -> None:
        with self._transaction() as conn:
            conn.execute(
                "INSERT INTO ip_usage (ip_hash, day, uploads) VALUES (?, ?, 1)"
                " ON CONFLICT(ip_hash, day) DO UPDATE SET uploads = uploads + 1",
                (ip_hash, day),
            )

    def tokens_used(self, day: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT tokens FROM token_usage WHERE day = ?", (day,)).fetchone()
        return row["tokens"] if row else 0

    def add_tokens(self, day: str, tokens: int) -> None:
        with self._transaction() as conn:
            conn.execute(
                "INSERT INTO token_usage (day, tokens) VALUES (?, ?)"
                " ON CONFLICT(day) DO UPDATE SET tokens = tokens + excluded.tokens",
                (day, tokens),
            )

    def expired_sessions(self, before: str) -> list[str]:
        """Son etkinliği `before`'dan eski oturumlar."""
        with self._connection() as conn:
            rows = conn.execute("SELECT id FROM sessions WHERE last_seen_at < ?", (before,)).fetchall()
        return [r["id"] for r in rows]

    def delete_session(self, session_id: str, revoke: bool = False) -> list[DocumentRow]:
        """Oturumun belgeleri (sayfa, parça, FTS dahil), konuşmaları ve oturum satırı tek
        transaction'da silinir; silinen belgeler döner (dosyalar ve vektörler çağıranda).

        `revoke`: kullanıcı kendi verisini sildi; bu kimlik bir daha kabul edilmez.
        """
        with self._transaction() as conn:
            if revoke:
                conn.execute("INSERT OR IGNORE INTO revoked_sessions (id, revoked_at) VALUES (?, ?)",
                             (session_id, utc_now()))
            rows = conn.execute("SELECT * FROM documents WHERE session_id = ?", (session_id,)).fetchall()
            documents = [_document(r) for r in rows]
            for document in documents:
                self._delete_content(conn, document.id)
            conn.execute("DELETE FROM documents WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return documents

    def is_revoked(self, session_id: str) -> bool:
        with self._connection() as conn:
            return conn.execute("SELECT 1 FROM revoked_sessions WHERE id = ?", (session_id,)).fetchone() is not None

    def delete_old_usage(self, before_day: str, revoked_before: str | None = None) -> None:
        with self._transaction() as conn:
            conn.execute("DELETE FROM ip_usage WHERE day < ?", (before_day,))
            conn.execute("DELETE FROM token_usage WHERE day < ?", (before_day,))
            # Çerez en çok saklama süresi kadar yaşar; ondan eski geri çağırma kaydı gereksizdir.
            if revoked_before is not None:
                conn.execute("DELETE FROM revoked_sessions WHERE revoked_at < ?", (revoked_before,))


def _message(row: sqlite3.Row) -> MessageRow:
    return MessageRow(
        id=row["id"],
        conversation_id=row["conversation_id"],
        role=row["role"],
        content=row["content"],
        status=row["status"],
        payload=json.loads(row["payload"]),
        created_at=row["created_at"],
    )
