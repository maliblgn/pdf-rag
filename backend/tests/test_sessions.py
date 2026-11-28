"""Anonim oturum: imzalı çerez, çerez bayrakları, IP özeti; tek kullanıcı modunda değişiklik yok."""

import dataclasses

import pytest
from fastapi.testclient import TestClient

from backend.app.sessions import SessionManager
from backend.config import ConfigError, load_config
from backend.storage.db import Database
from backend.tests.multi import SECRET, make_app, multi_config, second_client, session_id


@pytest.fixture
def mconfig(write_config, monkeypatch):
    return multi_config(write_config, monkeypatch)


@pytest.fixture
def app(mconfig, hashing_embedder, fake_tokens):
    app, _ = make_app(mconfig, hashing_embedder, fake_tokens)
    return app


def test_signature_round_trip_and_tampering(mconfig, tmp_path):
    manager = SessionManager(mconfig, Database(tmp_path / "s.sqlite3"))
    value = manager.sign("abc123")
    assert manager.verify(value) == "abc123"
    for bad in ["abc123.00", "abc124." + value.split(".")[1], "abc123", "", None, "a.b.c", "." + value.split(".")[1]]:
        assert manager.verify(bad) is None


def test_other_secret_does_not_verify(mconfig, tmp_path, monkeypatch):
    value = SessionManager(mconfig, Database(tmp_path / "s.sqlite3")).sign("abc123")
    monkeypatch.setenv("SESSION_SECRET", "baska-" + "y" * 40)
    assert SessionManager(mconfig, Database(tmp_path / "s.sqlite3")).verify(value) is None


def test_multi_mode_requires_long_secret(mconfig, monkeypatch, hashing_embedder, fake_tokens):
    monkeypatch.setenv("SESSION_SECRET", "kisa")
    with pytest.raises(ConfigError, match="SESSION_SECRET"):
        make_app(mconfig, hashing_embedder, fake_tokens)
    monkeypatch.delenv("SESSION_SECRET")
    with pytest.raises(ConfigError, match="SESSION_SECRET"):
        make_app(mconfig, hashing_embedder, fake_tokens)


def test_cookie_flags_and_read_only_requests_create_no_session_row(app, mconfig):
    with TestClient(app) as client:
        response = client.get("/api/documents")
        cookie = response.headers["set-cookie"]
        assert f"{mconfig.sessions.cookie_name}=" in cookie
        assert "HttpOnly" in cookie and "SameSite=lax" in cookie and "Path=/" in cookie
        assert "Max-Age=86400" in cookie and "Secure" not in cookie
        sid = session_id(client, mconfig)
        assert app.state.db.get_session(sid) is None

        client.get("/api/conversations")
        assert session_id(client, mconfig) == sid and app.state.db.get_session(sid) is None

        client.post("/api/conversations", json={"baslik": "Deneme"})
        assert app.state.db.get_session(sid) is not None


def test_tampered_cookie_gets_new_session(app, mconfig):
    with TestClient(app) as client:
        client.get("/api/documents")
        sid = session_id(client, mconfig)
        name = mconfig.sessions.cookie_name
        for forged in (sid + ".sahte", sid + "." + "0" * 64):
            response = second_client(app).get("/api/documents", headers={"cookie": f"{name}={forged}"})
            issued = response.headers["set-cookie"].split(";")[0].split("=", 1)[1]
            assert issued.split(".")[0] != sid


def test_samesite_none_requires_secure(write_config):
    with pytest.raises(ConfigError, match="cookie_secure"):
        load_config(write_config({'cookie_samesite = "lax"': 'cookie_samesite = "none"',
                                  'cookie_secure = true': 'cookie_secure = false'}))


def test_samesite_none_and_partitioned_cookie(write_config, monkeypatch, hashing_embedder, fake_tokens):
    monkeypatch.setenv("SESSION_SECRET", SECRET)
    config = load_config(write_config({'mode = "single"': 'mode = "multi"',
                                       'cookie_samesite = "lax"': 'cookie_samesite = "none"',
                                       'cookie_partitioned = false': 'cookie_partitioned = true'}))
    app, _ = make_app(config, hashing_embedder, fake_tokens)
    with TestClient(app, base_url="https://testserver") as client:
        cookie = client.get("/api/documents").headers["set-cookie"]
    assert "SameSite=none" in cookie and "Partitioned" in cookie and "Secure" in cookie


def test_ip_from_proxy_header_only_when_trusted(mconfig, hashing_embedder, fake_tokens):
    trusted = dataclasses.replace(mconfig, sessions=dataclasses.replace(mconfig.sessions, trust_proxy=True))
    for config, expected_same in ((mconfig, True), (trusted, False)):
        app, _ = make_app(config, hashing_embedder, fake_tokens)
        with TestClient(app):
            manager = app.state.sessions

            class Req:
                def __init__(self, xff):
                    self.headers = {"x-forwarded-for": xff}
                    self.client = type("C", (), {"host": "10.0.0.1"})()

            a = manager.ip_hash(Req("1.1.1.1, 203.0.113.5"))
            b = manager.ip_hash(Req("9.9.9.9, 203.0.113.6"))
            assert (a == b) is expected_same
            if not expected_same:
                assert manager.client_ip(Req("1.1.1.1, 203.0.113.5")) == "203.0.113.5"
            assert "203.0.113.5" not in a and "10.0.0.1" not in a


def test_raw_ip_is_never_stored(mconfig, hashing_embedder, fake_tokens, tmp_path):
    trusted = dataclasses.replace(mconfig, sessions=dataclasses.replace(mconfig.sessions, trust_proxy=True))
    app, _ = make_app(trusted, hashing_embedder, fake_tokens)
    with TestClient(app):
        client = second_client(app, ip="203.0.113.77")
        from backend.tests.multi import pdf_bytes, upload

        assert upload(client, pdf_bytes(tmp_path)).status_code == 202
        app.state.worker.wait_idle()
    raw = trusted.paths.db_path.read_bytes() + b"".join(
        p.read_bytes() for p in trusted.paths.db_path.parent.glob("*.sqlite3-wal"))
    assert b"203.0.113.77" not in raw


def test_single_mode_sets_no_cookie_and_reports_mode(config, hashing_embedder, fake_tokens):
    app, _ = make_app(config, hashing_embedder, fake_tokens)
    with TestClient(app) as client:
        for path in ("/api/documents", "/api/conversations", "/api/health", "/api/oturum"):
            assert "set-cookie" not in client.get(path).headers
        assert client.get("/api/oturum").json() == {"mod": "single"}
        assert client.get("/api/health").json()["documents"]["max_upload_mb"] == config.documents.max_upload_mb


class _Req:
    def __init__(self, xff, client="10.0.0.1"):
        self.headers = {"x-forwarded-for": xff} if xff is not None else {}
        self.client = type("C", (), {"host": client})()
        self.cookies = {}


@pytest.mark.parametrize("hops, expected", [(0, "203.0.113.3"), (1, "198.51.100.2"), (2, "192.0.2.1"), (5, "192.0.2.1")])
def test_proxy_hops_pick_entry_from_the_right(mconfig, tmp_path, hops, expected):
    config = dataclasses.replace(mconfig, sessions=dataclasses.replace(mconfig.sessions, trust_proxy=True, proxy_hops=hops))
    manager = SessionManager(config, Database(tmp_path / "s.sqlite3"))
    assert manager.client_ip(_Req("192.0.2.1, 198.51.100.2, 203.0.113.3")) == expected
    assert manager.client_ip(_Req(None)) == "10.0.0.1"


def test_proxy_diagnostics_log_hashes_only(mconfig, tmp_path, caplog):
    import logging

    from fastapi import Response

    caplog.set_level(logging.INFO)
    raw = ["192.0.2.1", "198.51.100.2", "203.0.113.3"]
    off = SessionManager(dataclasses.replace(mconfig, sessions=dataclasses.replace(mconfig.sessions, trust_proxy=True)),
                         Database(tmp_path / "s.sqlite3"))
    off.resolve(_Req(", ".join(raw)), Response())
    assert "proxy tanı" not in caplog.text

    on = SessionManager(dataclasses.replace(mconfig, sessions=dataclasses.replace(
        mconfig.sessions, trust_proxy=True, proxy_diagnostics=True)), Database(tmp_path / "s.sqlite3"))
    on.resolve(_Req(", ".join(raw)), Response())
    line = next(r.getMessage() for r in caplog.records if "proxy tanı" in r.getMessage())
    assert "xff_sayisi=3" in line and line.count(",") == 2
    assert all(ip not in caplog.text for ip in [*raw, "10.0.0.1"])
