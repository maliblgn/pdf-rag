"""Cevap değerlendirmesi: geliştirme setini tam akıştan (arama + Qwen) geçirir.

Kullanım (önce belgeler indekslenmiş ve Ollama çalışıyor olmalı):
    python -m eval.cevap_degerlendir [--set eval/gelistirme_seti.jsonl eval/dogrulama_seti.jsonl] [--runs 2]
    python -m eval.cevap_degerlendir --set eval/kabul_seti_3.jsonl --saglayici openai_compat --bekleme 35

Uzak sağlayıcıda (OpenAI uyumlu) dakikalık token kotası için sorular arasında `--bekleme` saniye beklenir;
429'da istemci bekleyip yeniden dener. Kota beklenemeyecek kadar uzun dolu kalırsa (günlük kota) set durur
ve o ana kadarki sorular "eksik" notuyla raporlanır.

Ana veritabanının bir kopyasında çalışır; kullanıcının sohbet geçmişine konuşma eklemez.
Otomatik ölçülenler: durum, kaynak geçerliliği (kaynaksız cevap, beklenen belge/sayfa
gösterildi mi), cevapsız sorularda tahmin yapılmaması, taranmış belge notu, süreler ve
tokenler. Cevabın "doğru ve yeterli" olup olmadığına kullanıcı karar verir; bunun için
Markdown tablosu üretilir ve her soruya otomatik bir ipucu (beklenen sayı ve kelimelerin
cevapta geçme oranı) eklenir. Takip soruları bağlı oldukları soruyla aynı konuşmada sorulur.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import shutil
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from backend.app.logging_setup import setup_logging
from backend.config import PROVIDERS, Config, load_config
from backend.rag.turkish import normalize_tokens
from eval.arama_degerlendir import DEFAULT_SET, _norm_name, expected_pages, expected_status, load_questions

TARGET_SECONDS = 30
_NUMBER_RE = re.compile(r"\d[\d.,]*\d|\d")
_TURKISH_CHARS = set("çğıöşüÇĞİÖŞÜ")


def _digits(text: str) -> set[str]:
    return {re.sub(r"[.,]", "", n) for n in _NUMBER_RE.findall(text)}


def hint(expected: str, answer: str) -> tuple[int, int]:
    """Beklenen cevaptaki sayılar ve 4+ harfli kelime köklerinden kaçı cevapta geçiyor."""
    numbers = _digits(expected)
    words = {t for t in normalize_tokens(re.sub(_NUMBER_RE, " ", expected)) if len(t) >= 4}
    answer_numbers = _digits(answer)
    answer_words = set(normalize_tokens(answer))
    found = len(numbers & answer_numbers) + len(words & answer_words)
    return found, len(numbers) + len(words)


def looks_turkish(text: str) -> bool:
    return any(ch in _TURKISH_CHARS for ch in text)


def evaluate(question: dict[str, Any], result: Any) -> dict[str, Any]:
    expected = expected_pages(question)
    tur = question.get("tur")
    cited = {(_norm_name(s["belge"]), s["sayfa"]) for s in result.kaynaklar}
    row: dict[str, Any] = {
        "id": question["id"],
        "tur": tur,
        "soru": question["soru"],
        "beklenen": question.get("beklenen_cevap"),
        "durum": result.durum,
        "cevap": result.cevap,
        "not": result.not_,
        "hata": result.hata,
        "kaynaklar": [f"{s['kimlik']} {s['belge']} s.{s['sayfa']}" for s in result.kaynaklar],
        "kaynaksiz": result.kaynaksiz,
        "turkce": looks_turkish(result.cevap),
        "sure_ms": result.sure_ms,
        "tokenler": result.tokenler,
    }
    wanted = expected_status(question)
    row["beklenen_durum"] = wanted
    if expected:
        docs_hit = {doc for doc, pages in expected.items() if any((doc, p) in cited for p in pages)}
        # Bazı sorularda birden çok durum kabul edilir (ör. çelişkide iki değeri kaynak ve dönemiyle
        # veren `cevaplandi`); doğruluğu yine elle değerlendirme belirler.
        row["durum_dogru"] = result.durum in (question.get("kabul_durum") or [wanted])
        row["kaynak_dogru"] = docs_hit == set(expected)
        row["ipucu"] = hint(question.get("beklenen_cevap") or "", result.cevap)
        row["otomatik"] = "uygun" if row["durum_dogru"] and row["kaynak_dogru"] and not result.kaynaksiz else "sorunlu"
    elif tur == "taranmis":
        row["not_var"] = bool(result.not_) and "okunama" in result.not_.lower()
        row["otomatik"] = "uygun" if row["not_var"] and result.durum in ("bilgi_yok", "belge_okunamadi") else "sorunlu"
    else:
        row["otomatik"] = "uygun" if result.durum == wanted else "sorunlu"
    return row


def _cell(text: str | None) -> str:
    """Markdown tablo hücresi: metin kısaltılmaz, satır sonları <br> olur."""
    return (text or "").replace("|", "\\|").replace("\r", "").replace("\n", "<br>") or "-"


def token_usage(rows: list[dict[str, Any]]) -> tuple[int, int]:
    """Sağlayıcının saydığı istem ve cevap token'ları (Qwen sayacı değil)."""
    prompt = sum(int(r["tokenler"].get("ollama_istem") or 0) for r in rows)
    answer = sum(int(r["tokenler"].get("cevap") or 0) for r in rows)
    return prompt, answer


def summarize(rows: list[dict[str, Any]], cold_s: float | None) -> list[str]:
    answerable = [r for r in rows if "durum_dogru" in r]
    no_info = [r for r in rows if r["beklenen_durum"] == "bilgi_yok" and r["tur"] != "taranmis"]
    clarify = [r for r in rows if r["beklenen_durum"] == "aciklama_iste"]
    scanned = [r for r in rows if r["tur"] == "taranmis"]
    totals = [r["sure_ms"]["toplam_ms"] / 1000 for r in rows if "toplam_ms" in r["sure_ms"]]
    firsts = [r["sure_ms"]["ilk_token_ms"] / 1000 for r in rows if "ilk_token_ms" in r["sure_ms"]]
    by_type: dict[str, list[str]] = defaultdict(list)
    for r in answerable:
        by_type[r["tur"]].append(r["otomatik"])
    hint_found = sum(r["ipucu"][0] for r in answerable)
    hint_total = sum(r["ipucu"][1] for r in answerable)
    prompt_tokens, answer_tokens = token_usage(rows)
    lines = []
    if cold_s is not None:
        lines.append(f"Soğuk açılış (model yükleme): {cold_s:.1f} sn")
    if not rows:
        return lines + ["Hiç soru koşulmadı"]
    lines += [
        f"Cevaplanabilir sorular: durum doğru {sum(r['durum_dogru'] for r in answerable)}/{len(answerable)}, "
        f"beklenen kaynak gösterildi {sum(r['kaynak_dogru'] for r in answerable)}/{len(answerable)}, "
        f"kaynaksız cevap {sum(r['kaynaksiz'] for r in rows)}, ipucu {hint_found}/{hint_total}",
        "Türe göre otomatik uygun: " + ", ".join(
            f"{t} {v.count('uygun')}/{len(v)}" for t, v in sorted(by_type.items())),
        f"Cevapsız sorularda tahmin yapılmadı: {sum(r['otomatik'] == 'uygun' for r in no_info)}/{len(no_info)}",
        "Açıklama istenmesi gereken sorular: " + (", ".join(
            f"{r['id']} {r['otomatik']} (durum {r['durum']})" for r in clarify) or "-"),
        "Taranmış belge sorusu: " + ", ".join(
            f"{r['id']} {r['otomatik']} (durum {r['durum']}, not {'var' if r['not_var'] else 'yok'})" for r in scanned),
        f"Otomatik olarak sorunlu: {[r['id'] for r in rows if r['otomatik'] != 'uygun']}",
        f"Türkçe olmayan görünen cevap: {[r['id'] for r in rows if not r['turkce']]}",
        f"Uçtan uca süre: ortanca {statistics.median(totals):.1f} sn, en yüksek {max(totals):.1f} sn, "
        f"{TARGET_SECONDS} sn üstü: {sum(t > TARGET_SECONDS for t in totals)}",
        f"İlk kelime: ortanca {statistics.median(firsts):.1f} sn, en yüksek {max(firsts):.1f} sn" if firsts else "İlk kelime: -",
        f"Hatalar: {[(r['id'], r['durum'], r['hata']) for r in rows if r['hata']]}",
        f"Harcanan token (sağlayıcı sayımı): istem {prompt_tokens}, cevap {answer_tokens}, "
        f"toplam {prompt_tokens + answer_tokens}",
    ]
    return lines


def consistency(runs: list[list[dict[str, Any]]]) -> tuple[list[str], set[str]]:
    """Koşular arası tutarlılık: durum, gösterilen kaynaklar ve cevap metni."""
    first = runs[0]
    same_status, same_sources, same_text, differing = 0, 0, 0, set()
    for i, row in enumerate(first):
        others = [run[i] for run in runs[1:]]
        status = all(o["durum"] == row["durum"] for o in others)
        sources = all(sorted(o["kaynaklar"]) == sorted(row["kaynaklar"]) for o in others)
        text = all(o["cevap"] == row["cevap"] for o in others)
        same_status += status
        same_sources += sources
        same_text += text
        if not text:
            differing.add(row["id"])
    n = len(first)
    lines = [
        f"Koşular arası tutarlılık ({len(runs)} koşu, {n} soru): durum aynı {same_status}/{n}, "
        f"gösterilen kaynaklar aynı {same_sources}/{n}, cevap metni birebir aynı {same_text}/{n}",
        f"Cevap metni farklı olan sorular: {sorted(differing)}",
    ]
    return lines, differing


def markdown(runs: list[list[dict[str, Any]]], summary: list[str], differing: set[str]) -> str:
    out = ["# Cevap değerlendirmesi", "", *[f"- {line}" for line in summary], "",
           "Karar sütunu elle doldurulur: cevap doğru ve yeterli mi (evet / hayır / kısmen + kısa not).",
           "Tablo 1. koşunun cevaplarını gösterir; 2. koşuda metni farklı olan sorularda o cevap da verilir.", "",
           "| Soru | Tür | Soru metni | Durum | Cevap | Beklenen cevap | Gösterilen kaynaklar | Not | "
           "Otomatik | Sonraki koşu | Karar |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(runs[0]):
        if r["id"] in differing:
            later = "<br><br>".join(
                f"{n + 2}. koşu [{run[i]['durum']}]: {_cell(run[i]['cevap'])}<br>Kaynaklar: "
                f"{_cell('; '.join(run[i]['kaynaklar']))}" for n, run in enumerate(runs[1:]))
        else:
            later = "aynı"
        out.append(
            f"| {r['id']} | {r['tur']} | {_cell(r['soru'])} | {r['durum']} | {_cell(r['cevap'])} | "
            f"{_cell(r['beklenen'])} | {_cell('; '.join(r['kaynaklar']))} | {_cell(r['not'])} | "
            f"{r['otomatik']} | {later} | |"
        )
    return "\n".join(out) + "\n"


def run_once(config: Config, questions: list[dict[str, Any]], llm: Any, embedder: Any,
             tokens: Any, label: str, wait_s: float = 0.0, sleep=time.sleep) -> tuple[list[dict[str, Any]], bool]:
    """Soruları sırayla sorar; (satırlar, kota yüzünden durdu mu) döndürür. Kotaya takılan soru
    satırlara eklenmez: cevabı modelin değil kotanın sonucudur."""
    from backend.rag.llm import QUOTA_MESSAGE

    from backend.rag.answer import AnswerService
    from backend.rag.search import Searcher
    from backend.rag.vector_index import VectorIndex
    from backend.storage.db import Database

    db = Database(config.paths.db_path)
    index = VectorIndex()
    index.load(db.iter_vectors())
    service = AnswerService(config, db, Searcher(config.search, db, index, embedder), llm, tokens)
    conversations: dict[str, int] = {}
    rows = []
    for i, q in enumerate(questions):
        if i and wait_s > 0:
            sleep(wait_s)
        parent = q.get("onceki_soru_id")
        result = service.ask(q["soru"], conversation_id=conversations.get(parent) if parent else None)
        if result.hata and QUOTA_MESSAGE in result.hata:
            print(f"[{label}] {q['id']}: {result.hata}; set burada durdu ({len(rows)}/{len(questions)} soru)",
                  flush=True)
            return rows, True
        conversations[q["id"]] = result.konusma_id
        rows.append(evaluate(q, result))
        r = rows[-1]
        print(f"[{label}] {r['id']:4} {r['durum']:15} {r['otomatik']:8} "
              f"{r['sure_ms'].get('toplam_ms', 0) / 1000:5.1f} sn  {r['cevap'][:80].replace(chr(10), ' ')}",
              flush=True)
    return rows, False


def _norm_text(text: str) -> str:
    return " ".join(text.split())


def changed_questions(before: list[list[dict[str, Any]]],
                      after: list[list[dict[str, Any]]]) -> list[str]:
    """Önce/sonra arasında durumu ya da cevabı değişen sorular.

    Durum: koşulardaki durumların kümesi farklıysa. Cevap: sonraki koşuların hiçbirinin metni önceki
    koşulardan birinin metniyle (boşluklar dışında) aynı değilse.
    """
    ids = [r["id"] for r in after[0]]
    by_id = lambda runs, qid: [next(r for r in run if r["id"] == qid) for run in runs]  # noqa: E731
    changed = []
    for qid in ids:
        b, a = by_id(before, qid), by_id(after, qid)
        statuses_differ = {r["durum"] for r in b} != {r["durum"] for r in a}
        texts_before = {_norm_text(r["cevap"]) for r in b}
        if statuses_differ or not any(_norm_text(r["cevap"]) in texts_before for r in a):
            changed.append(qid)
    return changed


def _seconds(row: dict[str, Any], key: str) -> str:
    value = row["sure_ms"].get(key)
    return f"{value / 1000:.1f}".replace(".", ",") if value is not None else "-"


def _run_cells(runs: list[list[dict[str, Any]]], qid: str) -> str:
    rows = [r for run in runs for r in run if r["id"] == qid]
    if not rows:
        return "koşulmadı"
    return "<br><br>".join(
        f"{n}. [{r['durum']}] ({_seconds(r, 'toplam_ms')} sn, ilk kelime {_seconds(r, 'ilk_token_ms')} sn) "
        f"{_cell(r['cevap'])}<br>Kaynaklar: {_cell('; '.join(r['kaynaklar']))}"
        for n, r in enumerate(rows, start=1))


def status_lists(runs: list[list[dict[str, Any]]]) -> list[str]:
    lines = []
    for status in ("celiski", "aciklama_iste"):
        per_run = [sorted(r["id"] for r in run if r["durum"] == status) for run in runs]
        lines.append(f"`{status}` seçilen sorular: " + " | ".join(
            f"{n}. koşu {ids or '-'}" for n, ids in enumerate(per_run, start=1)))
    return lines


_COMPARED_SUMMARY = ("Set:", "durum doğru", "Uçtan uca süre", "İlk kelime", "Harcanan token", "EKSİK")


def compare_reports(before_path: Path, after_path: Path, all_questions: bool = False) -> tuple[str, list[str]]:
    """İki cevap değerlendirmesi raporundan (json) değişen sorular tablosu (Markdown) ve özet.

    `all_questions`: değişmeyenler dahil bütün sorular (ör. iki modelin elle değerlendirmesi için).
    """
    before = json.loads(before_path.read_text(encoding="utf-8"))
    after = json.loads(after_path.read_text(encoding="utf-8"))
    after_ids = {r["id"] for r in after["kosular"][0]}
    before_ids = {r["id"] for r in before["kosular"][0]}
    common = [r["id"] for r in before["kosular"][0] if r["id"] in after_ids]
    changed = changed_questions([[r for r in run if r["id"] in after_ids] for run in before["kosular"]],
                                [[r for r in run if r["id"] in before_ids] for run in after["kosular"]])
    summary = [f"Önce: {before_path.name}", f"Sonra: {after_path.name}"]
    for name, report in (("Önce", before), ("Sonra", after)):
        summary += [f"{name} — {line}" for line in report["ozet"] if any(k in line for k in _COMPARED_SUMMARY)]
        summary += [f"{name} — {line}" for line in status_lists(report["kosular"])]
    summary.append(f"Durumu ya da cevabı değişen soru: {len(changed)}/{len(common)}")
    listed = [r["id"] for r in (before["kosular"][0] if all_questions else [])] or changed
    if all_questions:
        listed += [r["id"] for r in after["kosular"][0] if r["id"] not in before_ids]
    title = "tüm sorular" if all_questions else "değişen sorular"
    note = ("Her iki raporun bütün soruları listelenir; bir raporda koşulmayan soru \"koşulmadı\" yazar."
            if all_questions else "Yalnızca önce/sonra arasında durumu ya da cevabı değişen sorular listelenir.")
    out = [f"# Cevap karşılaştırması: {title}", "", *[f"- {line}" for line in summary], "",
           f"{note} Hücrelerde uçtan uca ve ilk kelime süresi verilir. "
           "Karar sütunu elle doldurulur (sonra daha iyi / aynı / daha kötü + kısa not).", "",
           "| Soru | Tür | Soru metni | Beklenen | Önce | Sonra | Karar |", "|---|---|---|---|---|---|---|"]
    rows = {r["id"]: r for run in (before["kosular"][0], after["kosular"][0]) for r in run}
    for qid in listed:
        r = rows[qid]
        out.append(f"| {qid} | {r['tur']} | {_cell(r['soru'])} | {_cell(r['beklenen'])} | "
                   f"{_run_cells(before['kosular'], qid)} | {_run_cells(after['kosular'], qid)} | |")
    return "\n".join(out) + "\n", summary


def model_line(config: Config) -> str:
    if config.llm.provider == "openai_compat":
        c = config.openai_compat
        return (f"sağlayıcı openai_compat ({c.base_url}), model: {c.model}, temperature {c.temperature}, "
                f"response_format {c.response_format}, reasoning_effort {c.reasoning_effort or '-'}, "
                f"max_tokens {c.max_tokens}")
    o = config.ollama
    return f"sağlayıcı ollama, model: {o.model}, temperature {o.temperature}, presence_penalty {o.presence_penalty}"


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", type=Path, nargs="+", default=[DEFAULT_SET],
                        help="bir ya da daha çok soru seti (jsonl); her biri ayrı raporlanır")
    parser.add_argument("--runs", type=int, default=1, help="aynı ayarlarla kaç kez çalıştırılacağı")
    parser.add_argument("--karsilastir", nargs=2, metavar=("ONCE_JSON", "SONRA_JSON"), type=Path,
                        help="model çalıştırmadan iki raporu (cevap-*.json) karşılaştırır; "
                             "durumu ya da cevabı değişen soruların tablosunu yazar")
    parser.add_argument("--tum-sorular", action="store_true",
                        help="--karsilastir ile: değişmeyenler dahil bütün soruları listeler")
    parser.add_argument("--temperature", type=float, default=None,
                        help="config.toml'u değiştirmeden bu koşu için temperature (rapora yazılır)")
    parser.add_argument("--saglayici", choices=PROVIDERS, default=None,
                        help="config.toml'u değiştirmeden bu koşu için [llm].provider (rapora yazılır)")
    parser.add_argument("--bekleme", type=float, default=0.0,
                        help="sorular arasında beklenecek saniye (uzak sağlayıcının dakikalık kotası için)")
    args = parser.parse_args(argv)

    base = load_config()
    if args.saglayici is not None:
        base = dataclasses.replace(base, llm=dataclasses.replace(base.llm, provider=args.saglayici))
    if args.temperature is not None:
        base = dataclasses.replace(
            base, ollama=dataclasses.replace(base.ollama, temperature=args.temperature),
            openai_compat=dataclasses.replace(base.openai_compat, temperature=args.temperature))
    out_dir = base.paths.data_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    if args.karsilastir:
        table, summary = compare_reports(*args.karsilastir, all_questions=args.tum_sorular)
        print("\n".join(summary))
        md_path = out_dir / f"karsilastirma-{stamp}-{args.karsilastir[1].stem}.md"
        md_path.write_text(table, encoding="utf-8")
        print(f"Değişen sorular tablosu: {md_path}")
        return 0
    setup_logging(base)

    from backend.rag.embedding import Embedder
    from backend.rag.llm import LLMError, make_llm_client
    from backend.rag.qwen_tokens import QwenTokenCounter

    embedder = Embedder(base.embedding)
    embedder.load()
    tokens = QwenTokenCounter(base.answer)
    tokens.load()
    results: dict[Path, list[list[dict[str, Any]]]] = {path: [] for path in args.set}
    incomplete: dict[Path, str] = {}
    cold_s = None
    with make_llm_client(base) as llm:
        if base.llm.provider == "ollama":
            try:
                llm._request("POST", "/api/generate", json={"model": base.ollama.model, "keep_alive": 0})
                time.sleep(2)
                cold_s = llm.warmup()
            except LLMError as exc:
                print(f"HATA: model ısıtılamadı: {exc}")
                return 1
        stopped = False
        for path in args.set:
            questions = load_questions(path)
            for n in range(1, args.runs + 1):
                if stopped:
                    break
                # Her koşu ana veritabanının ayrı bir kopyasında: konuşmalar birbirini etkilemesin.
                db_copy = out_dir / f"cevap-{stamp}-{path.stem}-kosu{n}.sqlite3"
                shutil.copyfile(base.paths.db_path, db_copy)
                config = dataclasses.replace(base, paths=dataclasses.replace(base.paths, db_path=db_copy))
                rows, stopped = run_once(config, questions, llm, embedder, tokens, f"{path.stem} {n}. koşu",
                                         wait_s=args.bekleme)
                results[path].append(rows)
                if stopped:
                    incomplete[path] = (f"EKSİK: model kotası doldu; {n}. koşuda {len(rows)}/{len(questions)} "
                                        "soru koşuldu, sonraki koşu ve setler başlamadı")

    for path, runs in results.items():
        if not runs:
            print(f"{path.name}: kota dolduğu için koşulmadı")
            continue
        summary = [f"Set: {path.name}, tarih: {stamp}, {model_line(base)}, sistem bütçesi "
                   f"{base.answer.system_budget}, kaynak bütçesi {base.answer.sources_budget}, "
                   f"bekleme {args.bekleme:g} sn"]
        if path in incomplete:
            summary.append(incomplete[path])
        for n, rows in enumerate(runs, start=1):
            summary += [f"{n}. koşu — {line}" for line in summarize(rows, cold_s if n == 1 else None)]
        differing: set[str] = set()
        if len(runs) > 1 and path not in incomplete:
            lines, differing = consistency(runs)
            summary += lines
        print()
        print("\n".join(summary))
        md_path = out_dir / f"cevap-{stamp}-{path.stem}.md"
        md_path.write_text(markdown(runs, summary, differing), encoding="utf-8")
        (out_dir / f"cevap-{stamp}-{path.stem}.json").write_text(
            json.dumps({"ozet": summary, "kosular": runs}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Elle değerlendirme tablosu: {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
