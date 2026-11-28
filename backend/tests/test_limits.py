"""Çok kullanıcılı mod sınırları: yükleme (boyut, sayfa, belge, IP), soru hakkı (oturum, IP, iade),
günlük token bütçesi ve UTC sıfırlaması, model kuyruğu ve dakikalık token penceresi."""

import dataclasses
import threading
import time

import pytest
from fastapi.testclient import TestClient

from backend.rag.answer import AnswerService
from backend.rag.ingest import IngestService
from backend.rag.limits import LimitReached, UsageLimits
from backend.rag.llm import LLMError, LLMTimeoutError
from backend.rag.search import Searcher
from backend.rag.vector_index import VectorIndex
from backend.app.sessions import Session
from backend.storage.db import Database
from backend.tests.multi import make_app, multi_config, pdf_bytes, second_client, session_id, upload
from backend.tests.test_answer import FakeLLM, text_pages


@pytest.fixture
def build(write_config, monkeypatch, hashing_embedder, fake_tokens):
    def _build(**limits):
        config = multi_config(write_config, monkeypatch, trust_proxy=True, **limits)
        app, calls = make_app(config, hashing_embedder, fake_tokens)
        return config, app, calls
    return _build


def leftover_uploads(config):
    return list(config.paths.pdf_dir.rglob("*.yukleniyor"))


def test_declared_size_over_limit_is_rejected_without_reading(build, tmp_path):
    config, app, _ = build(max_upload_mb=1)
    with TestClient(app) as client:
        response = client.post("/api/documents", params={"file_name": "b.pdf"}, content=b"%PDF-" + b"0" * 10,
                               headers={"content-length": str(2 * 1024 * 1024)})
        assert response.status_code == 413 and "1 MB" in response.json()["detail"]
        assert leftover_uploads(config) == []


def test_streamed_body_over_limit_is_cut_and_temp_file_removed(build):
    config, app, _ = build(max_upload_mb=1)
    sent = []

    def body():
        for _ in range(64):
            sent.append(1)
            yield b"%PDF-" + b"0" * 65536

    with TestClient(app) as client:
        response = client.post("/api/documents", params={"file_name": "b.pdf"}, content=body())
        assert response.status_code == 413
        assert leftover_uploads(config) == []
        assert client.get("/api/documents").json() == []


def test_page_limit(build, tmp_path):
    config, app, _ = build(max_pages=2)
    with TestClient(app) as client:
        response = upload(client, pdf_bytes(tmp_path, pages=3))
        assert response.status_code == 413 and "2 sayfa" in response.json()["detail"]
        assert upload(client, pdf_bytes(tmp_path, pages=2, name="iki.pdf")).status_code == 202
        assert leftover_uploads(config) == []


def test_document_limit_counts_only_new_documents(build, tmp_path):
    _, app, _ = build(max_documents=2)
    with TestClient(app) as client:
        first = pdf_bytes(tmp_path, words=["bir", "iki", "uc"] * 10, name="a.pdf")
        assert upload(client, first).status_code == 202
        assert upload(client, pdf_bytes(tmp_path, words=["dort", "bes"] * 10, name="b.pdf")).status_code == 202
        app.state.worker.wait_idle()
        assert upload(client, first).status_code == 200  # aynı PDF yeniden: sayılmaz
        third = upload(client, pdf_bytes(tmp_path, words=["alti", "yedi"] * 10, name="c.pdf"))
        assert third.status_code == 409 and "En fazla 2 belge" in third.json()["detail"]


def test_uploads_per_ip_across_sessions(build, tmp_path):
    _, app, _ = build(max_uploads_per_ip_per_day=2)
    with TestClient(app):
        same_ip = [second_client(app, ip="203.0.113.9") for _ in range(3)]
        for i, client in enumerate(same_ip[:2]):
            assert upload(client, pdf_bytes(tmp_path, words=[f"kelime{i}"] * 30, name=f"{i}.pdf")).status_code == 202
        response = upload(same_ip[2], pdf_bytes(tmp_path, words=["baska"] * 30, name="3.pdf"))
        assert response.status_code == 429 and "yükleme hakkı" in response.json()["detail"]
        other_ip = second_client(app, ip="198.51.100.1")
        assert upload(other_ip, pdf_bytes(tmp_path, words=["baska"] * 30, name="3.pdf")).status_code == 202
        app.state.worker.wait_idle()


def ask(client, question="Rapor ne zamana kadar hazırlanmalı?"):
    return client.post("/api/chat", json={"soru": question}).json()


def test_question_limit_per_session_does_not_call_model(build, tmp_path):
    config, app, calls = build(max_questions_per_day=2)
    with TestClient(app) as client:
        upload(client, pdf_bytes(tmp_path))
        app.state.worker.wait_idle()
        assert [ask(client)["durum"] for _ in range(2)] == ["cevaplandi", "cevaplandi"]
        model_calls = len([c for c in calls if c[0] == "chat"])
        third = ask(client)
        assert third["durum"] == "soru_siniri" and "Yarın" in third["cevap"] and "UTC" not in third["cevap"]
        assert len([c for c in calls if c[0] == "chat"]) == model_calls
        assert client.get("/api/oturum").json()["kalan_soru"] == 0


def test_question_limit_per_ip_across_sessions(build, tmp_path):
    _, app, _ = build(max_questions_per_day=5, max_questions_per_ip_per_day=2)
    with TestClient(app):
        clients = [second_client(app, ip="203.0.113.20") for _ in range(3)]
        for client in clients:
            upload(client, pdf_bytes(tmp_path))
        app.state.worker.wait_idle()
        assert ask(clients[0])["durum"] == "cevaplandi"
        assert ask(clients[1])["durum"] == "cevaplandi"
        assert ask(clients[2])["durum"] == "soru_siniri"


def test_token_budget_blocks_model_and_counts_provider_tokens(build, tmp_path):
    config, app, calls = build()
    with TestClient(app) as client:
        upload(client, pdf_bytes(tmp_path))
        app.state.worker.wait_idle()
        assert ask(client)["durum"] == "cevaplandi"
        db, day = app.state.db, app.state.sessions.day()
        # Sahte Ollama: istem 10 + cevap 5 token bildiriyor; sayaç Qwen tahmini değil bunu tutar.
        assert db.tokens_used(day) == 15

        db.add_tokens(day, config.sessions.daily_token_budget)
        model_calls = len([c for c in calls if c[0] == "chat"])
        blocked = ask(client)
        assert blocked["durum"] == "kota_doldu" and len([c for c in calls if c[0] == "chat"]) == model_calls
        assert client.get("/api/oturum").json()["site_kotasi_doldu"] is True
        # Sistem kaynaklı: soru hakkı geri verildi (yalnızca ilk soru sayıldı).
        assert db.questions_used(session_id(client, config), day) == 1


@pytest.fixture
def service_setup(tmp_path, write_config, monkeypatch, hashing_embedder, fake_tokens):
    config = multi_config(write_config, monkeypatch, max_questions_per_day=3)
    db = Database(config.paths.db_path)
    index = VectorIndex()
    ingest = IngestService(config, db, hashing_embedder, index)
    day = {"value": "2026-10-19"}
    limits = UsageLimits(config.sessions, db, lambda: day["value"])
    llm = FakeLLM()
    llm.reply = {"durum": "cevaplandi", "cevap": "Temmuz sonu.", "kaynak_kimlikleri": ["K1"]}
    service = AnswerService(config, db, Searcher(config.search, db, index, hashing_embedder), llm, fake_tokens, limits)
    session = Session("oturum-a", "iphash-a")
    document, _ = ingest.register(_pdf(tmp_path), "butce.pdf", session.id)
    ingest.process(document.id)
    return db, llm, service, session, day, limits


def _pdf(tmp_path):
    from backend.tests.pdf_factory import make_pdf
    return make_pdf(tmp_path / "butce.pdf", text_pages())


@pytest.mark.parametrize("error, status", [(LLMError("x"), "model_hatasi"), (LLMTimeoutError("x"), "sure_asimi")])
def test_system_failure_refunds_question(service_setup, error, status):
    db, llm, service, session, day, _ = service_setup
    llm.error = error
    assert service.ask("Rapor ne zaman?", session=session).durum == status
    assert db.questions_used(session.id, day["value"]) == 0
    llm.error = None
    assert service.ask("Rapor ne zaman?", session=session).durum == "cevaplandi"
    assert db.questions_used(session.id, day["value"]) == 1


def test_stopped_answer_is_not_refunded(service_setup):
    db, _, service, session, day, _ = service_setup
    events = service.ask_events("Rapor ne zaman?", session=session)
    for event in events:
        if event["tip"] == "parca":
            events.close()
            break
    assert db.questions_used(session.id, day["value"]) == 1


def test_counters_reset_on_new_utc_day(service_setup):
    db, _, service, session, day, limits = service_setup
    for _ in range(3):
        assert service.ask("Rapor ne zaman?", session=session).durum == "cevaplandi"
    assert service.ask("Rapor ne zaman?", session=session).durum == "soru_siniri"
    spent = db.tokens_used(day["value"])
    assert spent == 3 * (123 + 45)
    day["value"] = "2026-10-20"
    assert limits.tokens_used_today() == 0
    assert service.ask("Rapor ne zaman?", session=session).durum == "cevaplandi"
    assert db.questions_used(session.id, "2026-10-20") == 1


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def gate(tmp_path, clock, **cfg):
    from backend.config import load_config
    from backend.config import DEFAULT_CONFIG_PATH

    base = load_config(DEFAULT_CONFIG_PATH).sessions
    cfg = dataclasses.replace(base, **cfg)
    db = Database(tmp_path / "g.sqlite3")
    return UsageLimits(cfg, db, lambda: "2026-10-19", monotonic=clock.monotonic, sleep=clock.sleep), db


def test_minute_window_waits_before_next_call(tmp_path):
    clock = FakeClock()
    limits, db = gate(tmp_path, clock, tokens_per_minute=100, model_queue_timeout_seconds=90)
    with limits.model_call(60) as usage:
        usage.tokens = 70
    clock.now += 10
    with limits.model_call(60):
        pass
    assert clock.sleeps == [50.0]
    assert db.tokens_used("2026-10-19") == 70 + 60


def test_minute_window_too_long_is_busy(tmp_path):
    clock = FakeClock()
    limits, _ = gate(tmp_path, clock, tokens_per_minute=100, model_queue_timeout_seconds=20)
    with limits.model_call(80):
        pass
    with pytest.raises(LimitReached) as exc:
        with limits.model_call(80):
            pass
    assert exc.value.status == "yogun" and clock.sleeps == []


def test_daily_budget_is_checked_before_the_call(tmp_path):
    limits, db = gate(tmp_path, FakeClock(), daily_token_budget=1000)
    db.add_tokens("2026-10-19", 900)
    with pytest.raises(LimitReached) as exc:
        with limits.model_call(200):
            pytest.fail("model çağrılmamalı")
    assert exc.value.status == "kota_doldu" and db.tokens_used("2026-10-19") == 900


def test_model_calls_are_serialized(tmp_path):
    limits, _ = gate(tmp_path, FakeClock(), model_queue_timeout_seconds=5)
    order, inside = [], threading.Event()

    def first():
        with limits.model_call(10):
            order.append("bir-basladi")
            inside.set()
            time.sleep(0.2)
            order.append("bir-bitti")

    thread = threading.Thread(target=first)
    thread.start()
    inside.wait(2)
    with limits.model_call(10):
        order.append("iki")
    thread.join()
    assert order == ["bir-basladi", "bir-bitti", "iki"]


def test_queue_timeout_is_busy(tmp_path):
    limits, _ = gate(tmp_path, FakeClock(), model_queue_timeout_seconds=0.1)
    release, inside = threading.Event(), threading.Event()

    def holder():
        with limits.model_call(10):
            inside.set()
            release.wait(2)

    thread = threading.Thread(target=holder)
    thread.start()
    inside.wait(2)
    with pytest.raises(LimitReached) as exc:
        with limits.model_call(10):
            pass
    release.set()
    thread.join()
    assert exc.value.status == "yogun"
