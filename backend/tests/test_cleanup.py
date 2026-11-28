"""Otomatik silme ve eski veritabanı göçü."""

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.sessions import SessionCleaner
from backend.storage.db import Database
from backend.tests.multi import OTHER_WORDS, make_app, multi_config, pdf_bytes, second_client, session_id, upload

OLD = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat(timespec="seconds")


def counts(db_path: Path) -> dict[str, int]:
    conn = sqlite3.connect(db_path)
    try:
        return {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                for t in ("documents", "pages", "chunks", "chunks_fts", "conversations", "messages", "sessions")}
    finally:
        conn.close()


@pytest.fixture
def two_sessions(write_config, monkeypatch, hashing_embedder, fake_tokens, tmp_path):
    config = multi_config(write_config, monkeypatch)
    app, _ = make_app(config, hashing_embedder, fake_tokens)
    with TestClient(app) as a:
        b = second_client(app)
        upload(a, pdf_bytes(tmp_path))
        upload(b, pdf_bytes(tmp_path, OTHER_WORDS, name="b.pdf"), name="b.pdf")
        app.state.worker.wait_idle()
        a.post("/api/chat", json={"soru": "Rapor ne zaman?"})
        b.post("/api/chat", json={"soru": "Staj ne zaman?"})
        yield app, config, a, b


def test_expired_session_is_fully_deleted_and_active_kept(two_sessions):
    app, config, a, b = two_sessions
    db, index, sessions = app.state.db, app.state.index, app.state.sessions
    sid_a, sid_b = session_id(a, config), session_id(b, config)
    docs_a = db.list_documents(sid_a)
    doc_b = db.list_documents(sid_b)[0]
    dir_a = sessions.pdf_dir(sid_a)
    assert dir_a.is_dir() and len(index) == sum(d.chunk_count for d in db.list_documents())
    before = counts(config.paths.db_path)

    db.touch_session(sid_a, OLD)
    assert app.state.cleaner.run_once() == 1

    after = counts(config.paths.db_path)
    assert after["documents"] == before["documents"] - len(docs_a) == 1
    assert after["chunks"] == after["chunks_fts"] == doc_b.chunk_count
    assert after["pages"] == doc_b.page_count
    assert after["conversations"] == 1 and after["messages"] == 2 and after["sessions"] == 1
    assert not dir_a.exists() and Path(doc_b.stored_path).is_file()
    assert len(index) == doc_b.chunk_count
    assert a.get("/api/documents").json() == [] and a.get("/api/conversations").json() == []
    assert len(b.get("/api/documents").json()) == 1


def test_failed_delete_rolls_back(two_sessions, monkeypatch):
    app, config, a, _ = two_sessions
    db = app.state.db
    db.touch_session(session_id(a, config), OLD)
    before = counts(config.paths.db_path)

    def broken(conn, doc_id):
        conn.execute("DELETE FROM pages WHERE document_id = ?", (doc_id,))
        raise RuntimeError("disk hatası")

    monkeypatch.setattr(Database, "_delete_content", staticmethod(broken))
    with pytest.raises(RuntimeError):
        app.state.cleaner.run_once()
    assert counts(config.paths.db_path) == before


def test_cleanup_runs_at_startup(write_config, monkeypatch, hashing_embedder, fake_tokens, tmp_path):
    config = multi_config(write_config, monkeypatch)
    db = Database(config.paths.db_path)
    db.ensure_session("eski-oturum", OLD)
    db.create_conversation("Eski", "eski-oturum")
    app, _ = make_app(config, hashing_embedder, fake_tokens)
    with TestClient(app):
        assert db.get_session("eski-oturum") is None
        assert db.list_conversations("eski-oturum") == []
        assert isinstance(app.state.cleaner, SessionCleaner)


def test_single_mode_has_no_cleaner(config, hashing_embedder, fake_tokens):
    app, _ = make_app(config, hashing_embedder, fake_tokens)
    with TestClient(app):
        assert app.state.cleaner is None and app.state.limits is None


OLD_SCHEMA = """
CREATE TABLE documents (id INTEGER PRIMARY KEY, file_name TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE,
    stored_path TEXT NOT NULL, status TEXT NOT NULL, page_count INTEGER NOT NULL DEFAULT 0,
    unreadable_pages TEXT NOT NULL DEFAULT '[]', blank_pages TEXT NOT NULL DEFAULT '[]',
    chunk_count INTEGER NOT NULL DEFAULT 0, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE pages (document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL, page_label TEXT, status TEXT NOT NULL, text TEXT NOT NULL,
    PRIMARY KEY (document_id, page_number));
CREATE TABLE conversations (id INTEGER PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL);
INSERT INTO documents (id, file_name, sha256, stored_path, status, page_count, created_at, updated_at)
    VALUES (7, 'eski.pdf', 'abc', 'data/pdfs/abc.pdf', 'hazir', 1, 't', 't');
INSERT INTO pages VALUES (7, 1, NULL, 'ok', 'metin');
INSERT INTO conversations VALUES (3, 'Eski konuşma', 't', 't');
"""


def test_old_database_migrates_without_loss(tmp_path):
    path = tmp_path / "eski.sqlite3"
    conn = sqlite3.connect(path)
    conn.executescript(OLD_SCHEMA)
    conn.close()

    db = Database(path)
    document = db.get_document(7, "")
    assert document is not None and document.file_name == "eski.pdf" and document.status == "hazir"
    assert [p.text for p in db.get_pages(7)] == ["metin"]
    assert db.get_conversation(3, "").title == "Eski konuşma"
    assert db.find_by_sha256("abc") is not None

    # Oturum başına tekillik: aynı içerik başka oturumda ayrı kayıt, aynı oturumda reddedilir.
    other = db.create_document("eski.pdf", "abc", "x", session_id="baska")
    assert other.id != 7 and db.get_document(other.id, "") is None
    with pytest.raises(sqlite3.IntegrityError):
        db.create_document("eski.pdf", "abc", "y")
    Database(path)  # ikinci açılış göçü tekrarlamaz
    assert db.get_document(7, "").file_name == "eski.pdf"


def test_delete_own_session_now(two_sessions):
    app, config, a, b = two_sessions
    db, index = app.state.db, app.state.index
    sid_a = session_id(a, config)
    old_cookie = a.cookies[config.sessions.cookie_name]
    doc_b = db.list_documents(session_id(b, config))[0]
    dir_a = app.state.sessions.pdf_dir(sid_a)

    response = a.delete("/api/oturum")
    assert response.status_code == 204
    cookie = response.headers["set-cookie"]
    assert cookie.startswith(f"{config.sessions.cookie_name}=") and "Max-Age=0" in cookie
    after = counts(config.paths.db_path)
    assert after["documents"] == 1 and after["chunks"] == after["chunks_fts"] == doc_b.chunk_count
    assert after["conversations"] == 1 and after["sessions"] == 1
    assert not dir_a.exists() and len(index) == doc_b.chunk_count
    assert len(b.get("/api/documents").json()) == 1

    # Tarayıcı çerezi sildi: sonraki istek yeni bir oturum alır ve yükleme çalışır.
    assert config.sessions.cookie_name not in a.cookies
    assert a.get("/api/documents").json() == []
    assert session_id(a, config) != sid_a
    assert upload(a, pdf_bytes(app.state.config.paths.data_dir, name="yeni.pdf")).status_code == 202

    # Eski çerez değeri elle gönderilse bile geri çağrılmış kimlik kabul edilmez.
    replay = second_client(app).get("/api/documents", headers={"cookie": f"{config.sessions.cookie_name}={old_cookie}"})
    assert replay.json() == []
    assert replay.headers["set-cookie"].split("=", 1)[1].split(".")[0] != sid_a
    assert db.get_session(sid_a) is None


def test_delete_session_endpoint_is_absent_in_single_mode(config, hashing_embedder, fake_tokens):
    app, _ = make_app(config, hashing_embedder, fake_tokens)
    with TestClient(app) as client:
        assert client.delete("/api/oturum").status_code == 404
