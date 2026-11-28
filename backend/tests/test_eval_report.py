"""eval/cevap_degerlendir.py: sorular arası bekleme, kota dolunca durma, token ve süre raporu."""

import json

import pytest

import eval.cevap_degerlendir as ev
from backend.rag.answer import AnswerResult
from backend.rag.llm import QUOTA_MESSAGE

QUESTIONS = [
    {"id": "Q1", "tur": "normal", "soru": "Birinci?", "beklenen_cevap": "temmuz",
     "beklenen_kaynak": [{"belge": "a.pdf", "sayfalar": [1]}]},
    {"id": "Q2", "tur": "cevapsiz", "soru": "İkinci?"},
    {"id": "Q3", "tur": "cevapsiz", "soru": "Üçüncü?"},
]


def result(question, hata=None, durum="bilgi_yok"):
    return AnswerResult(1, 2, question, durum, "Cevap temmuz.", [], False, None, hata,
                        {"toplam_ms": 2500, "ilk_token_ms": 800}, {"ollama_istem": 1000, "cevap": 40})


@pytest.fixture
def fake_service(monkeypatch):
    replies = {}

    class FakeAnswerService:
        def __init__(self, *args):
            pass

        def ask(self, question, conversation_id=None):
            return replies.get(question) or result(question)

    monkeypatch.setattr("backend.rag.answer.AnswerService", FakeAnswerService)
    monkeypatch.setattr(ev, "expected_status", lambda q: "bilgi_yok")
    monkeypatch.setattr(ev, "expected_pages", lambda q: {})
    return replies


def test_waits_between_questions_but_not_before_first(config, fake_service):
    waits = []
    rows, stopped = ev.run_once(config, QUESTIONS, None, None, None, "t", wait_s=35, sleep=waits.append)
    assert not stopped and [r["id"] for r in rows] == ["Q1", "Q2", "Q3"]
    assert waits == [35, 35]


def test_quota_error_stops_the_set_and_drops_that_question(config, fake_service):
    fake_service["İkinci?"] = result("İkinci?", hata=f"{QUOTA_MESSAGE} (HTTP 429, yeniden deneme 3600 sn sonra)",
                                     durum="model_hatasi")
    rows, stopped = ev.run_once(config, QUESTIONS, None, None, None, "t", sleep=lambda s: None)
    assert stopped and [r["id"] for r in rows] == ["Q1"]


def test_summary_reports_provider_token_usage(config, fake_service):
    rows, _ = ev.run_once(config, QUESTIONS, None, None, None, "t")
    assert ev.token_usage(rows) == (3000, 120)
    assert "Harcanan token (sağlayıcı sayımı): istem 3000, cevap 120, toplam 3120" in ev.summarize(rows, None)
    assert ev.summarize([], None) == ["Hiç soru koşulmadı"]


def row(qid, answer, total_ms):
    return {"id": qid, "tur": "normal", "soru": f"{qid} sorusu", "beklenen": "b", "durum": "cevaplandi",
            "cevap": answer, "kaynaklar": ["K1 a.pdf s.1"], "sure_ms": {"toplam_ms": total_ms, "ilk_token_ms": 500}}


def write_report(path, rows, extra_summary=()):
    path.write_text(json.dumps({"ozet": ["Set: s.jsonl, model: m", *extra_summary,
                                         "Harcanan token (sağlayıcı sayımı): istem 1, cevap 1, toplam 2"],
                                "kosular": [rows]}, ensure_ascii=False), encoding="utf-8")
    return path


def test_comparison_shows_times_and_can_list_all_questions(tmp_path):
    before = write_report(tmp_path / "qwen.json", [row("Q1", "aynı", 3800), row("Q2", "eski", 4100)])
    after = write_report(tmp_path / "groq.json", [row("Q1", "aynı", 1200)],
                         ["EKSİK: model kotası doldu; 1. koşuda 1/2 soru koşuldu"])

    table, summary = ev.compare_reports(before, after)
    assert "| Q1 |" not in table and "| Q2 |" not in table
    assert "Durumu ya da cevabı değişen soru: 0/1" in summary
    assert any("EKSİK" in line for line in summary) and any("Harcanan token" in line for line in summary)

    table, _ = ev.compare_reports(before, after, all_questions=True)
    assert "# Cevap karşılaştırması: tüm sorular" in table
    q1 = next(line for line in table.splitlines() if line.startswith("| Q1 |"))
    assert "(3,8 sn, ilk kelime 0,5 sn)" in q1 and "(1,2 sn, ilk kelime 0,5 sn)" in q1
    q2 = next(line for line in table.splitlines() if line.startswith("| Q2 |"))
    assert "koşulmadı" in q2 and q2.endswith("| |")


def test_model_line_names_provider_settings(config):
    import dataclasses

    assert ev.model_line(config).startswith("sağlayıcı ollama, model: qwen3.5:4b-q4_K_M")
    compat = dataclasses.replace(config, llm=dataclasses.replace(config.llm, provider="openai_compat"))
    line = ev.model_line(compat)
    assert config.openai_compat.model in line and "response_format json_object" in line
