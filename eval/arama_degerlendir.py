"""Arama değerlendirmesi: beklenen belge + sayfa, aramanın seçtiği ilk k parça içinde mi?

Kullanım (önce belgeler indekslenmiş olmalı: python -m backend.cli ingest TEST-PDFLER):
    python -m eval.arama_degerlendir [--set eval/gelistirme_seti.jsonl eval/dogrulama_seti.jsonl]

- Beklenen belgesi olmayan sorular (cevapsız / taranmış) arama ölçümüne girmez.
- Birden çok belgeye dayanan sorularda (ör. çelişki) her belgenin beklenen sayfalarından
  biri ilk k içindeyse "başarılı", yalnızca bir kısmı varsa "kısmi" sayılır.
- Takip sorularında arama sorgusu önceki soruyla birleştirilir (uygulamadaki gibi).
- Taranmış belge sorularında ilgili belgenin "okunamadı" durumunda olduğu ayrıca raporlanır.
- --konu-degisimi: bağımsız soruların önüne, aynı setten beklenen belgeleri kesişmeyen bir
  soru önceki soru olarak verilir (konu değiştiren takip sorusu senaryosu). Seçim belirlenimli:
  dosya sırasında sorudan sonra gelen (döngüsel) ilk uygun soru.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from backend.app.logging_setup import setup_logging
from backend.config import PROJECT_ROOT, load_config

DEFAULT_SET = PROJECT_ROOT / "eval" / "gelistirme_seti.jsonl"


def _norm_name(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()


def expected_pages(question: dict[str, Any]) -> dict[str, set[int]]:
    """{belge_adı: {sayfalar}}; beklenen belge yoksa boş sözlük."""
    docs = question.get("beklenen_belge")
    pages = question.get("beklenen_sayfa") or []
    if not docs:
        return {}
    if isinstance(docs, str):
        return {_norm_name(docs): set(pages)}
    if isinstance(pages, dict):
        return {_norm_name(d): set(pages.get(d, [])) for d in docs}
    return {_norm_name(d): set(pages) for d in docs}


def judge(expected: dict[str, set[int]], hits: list[tuple[str, int]]) -> tuple[str, int | None]:
    """('basarili' | 'kismi' | 'basarisiz', ilk doğru isabetin sırası)."""
    found: set[str] = set()
    first_rank: int | None = None
    for rank, (doc, page) in enumerate(hits, start=1):
        doc = _norm_name(doc)
        if doc in expected and page in expected[doc]:
            found.add(doc)
            first_rank = first_rank or rank
    if found == set(expected):
        return "basarili", first_rank
    return ("kismi" if found else "basarisiz"), first_rank


def load_questions(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def expected_status(question: dict[str, Any]) -> str:
    """Sorunun beklenen cevap durumu; belgesiz sorularda beklenen_cevap alanında yazılıdır."""
    if not expected_pages(question):
        answer = (question.get("beklenen_cevap") or "").strip()
        return answer if answer in ("bilgi_yok", "aciklama_iste") else "bilgi_yok"
    return "celiski" if question.get("tur") == "celiski" else "cevaplandi"


def topic_change_previous(questions: list[dict[str, Any]]) -> dict[str, str]:
    """{soru kimliği: önceki soru metni}; yalnızca bağımsız, beklenen belgesi olan sorular için."""
    answerable = [q for q in questions if expected_pages(q)]
    chosen: dict[str, str] = {}
    for i, q in enumerate(answerable):
        if q.get("onceki_soru_id"):
            continue
        docs = set(expected_pages(q))
        for j in range(1, len(answerable)):
            other = answerable[(i + j) % len(answerable)]
            if not docs & set(expected_pages(other)):
                chosen[q["id"]] = other["soru"]
                break
    return chosen


def evaluate_set(path: Path, searcher: Any, documents: dict[str, Any],
                 topic_change: bool = False) -> dict[str, Any]:
    questions = load_questions(path)
    by_id = {q["id"]: q for q in questions}
    forced = topic_change_previous(questions) if topic_change else {}
    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    for q in questions:
        expected = expected_pages(q)
        if not expected or (topic_change and q["id"] not in forced):
            continue
        missing = [d for d in expected if d not in documents]
        previous = forced.get(q["id"]) or by_id.get(q.get("onceki_soru_id") or "", {}).get("soru")
        result = searcher.search(q["soru"], previous_question=previous)
        latencies.append(result.timings_ms["toplam_ms"])
        hits = [(h.file_name, h.page_number) for h in result.hits]
        verdict, rank = judge(expected, hits)
        results.append({
            "id": q["id"],
            "tur": q.get("tur"),
            "sonuc": verdict,
            "ilk_dogru_sira": rank,
            "eksik_belge": missing,
            "sorgu": result.query,
            "isabetler": [f"{h.file_name} s.{h.page_number}" for h in result.hits],
        })
    scanned = [{"id": q["id"], "okunamadi_belgeler": [d.file_name for d in documents.values()
                                                      if d.status == "okunamadi"]}
               for q in questions if q.get("tur") == "taranmis"]
    return {"set": path.name, "senaryo": "konu_degisimi" if topic_change else "normal",
            "sonuclar": results, "taranmis": [] if topic_change else scanned, "sure_ms": latencies}


def print_set(report: dict[str, Any], k: int) -> None:
    results = report["sonuclar"]
    total = len(results)
    ok = sum(r["sonuc"] == "basarili" for r in results)
    partial = sum(r["sonuc"] == "kismi" for r in results)
    print(f"\n=== Soru seti: {report['set']}  senaryo: {report['senaryo']}  ölçülen soru: {total}  k={k}")
    print(f"Başarılı: {ok}/{total}   kısmi: {partial}   başarısız: {total - ok - partial}")
    by_type: dict[str, list[str]] = defaultdict(list)
    for r in results:
        by_type[r["tur"]].append(r["sonuc"])
    print("Türe göre:")
    for tur, verdicts in sorted(by_type.items()):
        print(f"  {tur:16s} {verdicts.count('basarili')}/{len(verdicts)}"
              + (f" (kısmi {verdicts.count('kismi')})" if "kismi" in verdicts else ""))
    print("Soru bazında:")
    for r in results:
        mark = {"basarili": "OK ", "kismi": "KIS", "basarisiz": "YOK"}[r["sonuc"]]
        print(f"  {mark} {r['id']} [{r['tur']}] ilk doğru sıra={r['ilk_dogru_sira'] or '-'}"
              + (f" EKSİK BELGE {r['eksik_belge']}" if r["eksik_belge"] else ""))
        if r["sonuc"] != "basarili":
            for h in r["isabetler"]:
                print(f"        {h}")
    for s in report["taranmis"]:
        print(f"  Taranmış belge kontrolü {s['id']}: okunamadı durumundaki belgeler = {s['okunamadi_belgeler']}")
    if report["sure_ms"]:
        print(f"Arama süresi (ms): ortanca {statistics.median(report['sure_ms']):.0f}, "
              f"en yüksek {max(report['sure_ms']):.0f}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", type=Path, nargs="+", default=[DEFAULT_SET],
                        help="bir ya da daha çok soru seti (jsonl); her biri ayrı raporlanır")
    parser.add_argument("--konu-degisimi", action="store_true",
                        help="normal ölçüme ek olarak konu değiştiren takip sorusu senaryosu")
    args = parser.parse_args(argv)

    config = load_config()
    setup_logging(config)
    from backend.cli import _services

    db, embedder, index, _, searcher = _services(config)
    embedder.load()
    documents = {_norm_name(d.file_name): d for d in db.list_documents()}
    reports = [evaluate_set(path, searcher, documents) for path in args.set]
    if args.konu_degisimi:
        reports += [evaluate_set(path, searcher, documents, topic_change=True) for path in args.set]
    for report in reports:
        print_set(report, config.search.final_k)

    out_dir = config.paths.data_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"arama-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRapor: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
