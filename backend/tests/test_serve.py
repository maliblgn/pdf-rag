"""Konteyner girişi: gizli bilgi denetimi, erişim logunun kapalı olması, loglarda dosya adı olmaması."""

import logging

from fastapi.testclient import TestClient

from backend.app import serve
from backend.tests.multi import SECRET, make_app, multi_config, pdf_bytes, upload


def test_missing_secrets_are_named_without_values(monkeypatch, capsys):
    # The container has no .env; the developer's local .env must not fill the gap here.
    monkeypatch.setattr("backend.config.load_env_file", lambda path: None)
    monkeypatch.setenv("RAG_CONFIG_OVERLAY", "config.canli.toml")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("SESSION_SECRET", "kisa-deger")
    called = []
    monkeypatch.setattr(serve.uvicorn, "run", lambda *a, **k: called.append(k))
    assert serve.main() == 2
    err = capsys.readouterr().err
    assert "GROQ_API_KEY" in err and "SESSION_SECRET" in err and "kisa-deger" not in err
    assert called == []


def test_starts_uvicorn_without_access_log(monkeypatch):
    monkeypatch.setenv("RAG_CONFIG_OVERLAY", "config.canli.toml")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_value")
    monkeypatch.setenv("SESSION_SECRET", SECRET)
    called = []
    monkeypatch.setattr(serve.uvicorn, "run", lambda app, **kwargs: called.append((app, kwargs)))
    assert serve.main() == 0
    app, kwargs = called[0]
    assert app == "backend.app.main:create_app" and kwargs["factory"] is True
    assert (kwargs["host"], kwargs["port"], kwargs["access_log"]) == ("0.0.0.0", 7860, False)


def test_local_config_needs_no_secrets(monkeypatch):
    monkeypatch.delenv("RAG_CONFIG_OVERLAY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("SESSION_SECRET", raising=False)
    from backend.config import load_config

    assert serve.missing_secrets(load_config()) == []


def test_upload_and_question_leave_no_names_or_text_in_logs(write_config, monkeypatch, hashing_embedder, fake_tokens,
                                                            tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    config = multi_config(write_config, monkeypatch)
    app, _ = make_app(config, hashing_embedder, fake_tokens)
    question = "Gizli rapor ne zaman teslim edilecek?"
    with TestClient(app) as client:
        logging.getLogger("httpx").setLevel(logging.WARNING)  # the test client's own request log
        assert upload(client, pdf_bytes(tmp_path), name="maas-bordrosu-ahmet.pdf").status_code == 202
        app.state.worker.wait_idle()
        client.post("/api/chat", json={"soru": question})
        sid = client.cookies[config.sessions.cookie_name].split(".")[0]
    text = caplog.text
    assert "maas-bordrosu" not in text and question not in text and sid not in text and SECRET not in text
