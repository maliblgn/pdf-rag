"""Embedding modeli karşılaştırması (yalnızca ölçüm; config'deki varsayılan değişmez).

Kullanım:
    python -m eval.embedding_karsilastir [--models intfloat/multilingual-e5-small intfloat/multilingual-e5-base]

Her model ayrı bir süreçte, `data/karsilastirma/<model>/` altında ayrı bir veritabanıyla
geliştirme PDF'lerini indeksler. Model adı dışında bütün ayarlar config.toml'dakiyle aynıdır.
Raporlananlar: G sorularında doğru parçanın anlamsal, kelime ve birleşik sıradaki yeri;
türe göre başarı; indeksleme süresi; sorgu başına embedding süresi; model yükleme süresi; RAM.
Modeller yalnızca yerel önbellekten yüklenir; önce indirilmiş olmaları gerekir.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import json
import shutil
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from backend.config import PROJECT_ROOT, Config, load_config

DEFAULT_MODELS = ["intfloat/multilingual-e5-small", "intfloat/multilingual-e5-base"]
PDF_DIR = PROJECT_ROOT / "TEST-PDFLER"
QUERY_REPEATS = 3


class _MemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def memory_mb() -> tuple[float, float]:
    """(çalışma kümesi, tepe çalışma kümesi) MB; yalnızca Windows."""
    counters = _MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    # Tipler açıkça verilmezse 64 bit işlem tanıtıcısı 32 bit int'e kırpılır ve çağrı başarısız olur.
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = ctypes.c_void_p
    get_info = ctypes.windll.psapi.GetProcessMemoryInfo
    get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MemoryCounters), ctypes.c_ulong]
    get_info.restype = ctypes.c_int
    if not get_info(get_process(), ctypes.byref(counters), counters.cb):
        raise OSError("GetProcessMemoryInfo başarısız")
    return counters.WorkingSetSize / 2**20, counters.PeakWorkingSetSize / 2**20


def model_slug(model: str) -> str:
    return model.split("/")[-1]


def comparison_config(config: Config, model: str) -> Config:
    base = config.paths.data_dir / "karsilastirma" / model_slug(model)
    return dataclasses.replace(
        config,
        embedding=dataclasses.replace(config.embedding, model=model),
        paths=dataclasses.replace(config.paths, db_path=base / "rag.sqlite3", pdf_dir=base / "pdfs"),
    )


def _rank_per_document(
    ranked_chunk_ids: list[int], chunk_rows: dict[int, Any], expected: dict[str, set[int]]
) -> dict[str, int | None]:
    from eval.arama_degerlendir import _norm_name

    ranks: dict[str, int | None] = {doc: None for doc in expected}
    for rank, chunk_id in enumerate(ranked_chunk_ids, start=1):
        row = chunk_rows.get(chunk_id)
        if row is None:
            continue
        doc = _norm_name(row.file_name)
        if doc in ranks and ranks[doc] is None and row.page_number in expected[doc]:
            ranks[doc] = rank
    return ranks


def run_worker(model: str, out: Path) -> None:
    started = time.perf_counter()
    import sentence_transformers  # noqa: F401  (torch içe aktarma süresi ayrı ölçülür)

    import_s = time.perf_counter() - started
    mem_after_import, _ = memory_mb()

    from backend.app.logging_setup import setup_logging
    from backend.rag.embedding import Embedder
    from backend.rag.ingest import IngestService
    from backend.rag.search import Searcher, build_search_query, reciprocal_rank_fusion
    from backend.rag.turkish import fts_match_query
    from backend.rag.vector_index import VectorIndex
    from backend.storage.db import Database
    from eval.arama_degerlendir import DEFAULT_SET, expected_pages, judge, load_questions

    config = comparison_config(load_config(), model)
    setup_logging(config)
    shutil.rmtree(config.paths.db_path.parent, ignore_errors=True)

    embedder = Embedder(config.embedding)
    started = time.perf_counter()
    embedder.load()
    load_s = time.perf_counter() - started
    mem_after_load, _ = memory_mb()

    db = Database(config.paths.db_path)
    index = VectorIndex()
    service = IngestService(config, db, embedder, index)
    searcher = Searcher(config.search, db, index, embedder)

    documents = []
    started = time.perf_counter()
    for pdf in sorted(PDF_DIR.glob("*.pdf")):
        t = time.perf_counter()
        document, _ = service.register(pdf, pdf.name)
        document = service.process(document.id)
        documents.append({"file": pdf.name, "status": document.status, "chunks": document.chunk_count,
                          "seconds": round(time.perf_counter() - t, 2)})
    ingest_s = time.perf_counter() - started
    mem_after_ingest, peak_mem = memory_mb()

    questions = load_questions(DEFAULT_SET)
    by_id = {q["id"]: q for q in questions}
    all_chunk_ids = [cid for cid, _, _ in db.iter_vectors()]
    all_rows = db.get_chunks(all_chunk_ids)
    n = config.search.candidates_per_channel

    results = []
    query_times: list[float] = []
    for q in questions:
        expected = expected_pages(q)
        if not expected:
            continue
        previous = by_id.get(q.get("onceki_soru_id") or "", {}).get("soru")
        query = build_search_query(q["soru"], previous)

        embedder.embed_queries([query])  # ısınma
        timings = []
        for _ in range(QUERY_REPEATS):
            t = time.perf_counter()
            vector = embedder.embed_queries([query])[0]
            timings.append((time.perf_counter() - t) * 1000)
        query_times.append(statistics.median(timings))

        vector_all = [cid for cid, _ in index.search(vector, len(index))]
        match = fts_match_query(query)
        keyword_all = [cid for cid, _ in db.keyword_search(match, 100000)] if match else []
        fused = [cid for cid, _ in reciprocal_rank_fusion([vector_all[:n], keyword_all[:n]], config.search.rrf_k)]

        hits = searcher.search(q["soru"], previous_question=previous).hits
        verdict, top_rank = judge(expected, [(h.file_name, h.page_number) for h in hits])
        results.append({
            "id": q["id"],
            "tur": q.get("tur"),
            "sonuc": verdict,
            "ilk5_sira": top_rank,
            "vektor_sira": _rank_per_document(vector_all, all_rows, expected),
            "kelime_sira": _rank_per_document(keyword_all, all_rows, expected),
            "birlesik_sira": _rank_per_document(fused, all_rows, expected),
        })

    out.write_text(json.dumps({
        "model": model,
        "import_s": round(import_s, 2),
        "load_s": round(load_s, 2),
        "ingest_s": round(ingest_s, 1),
        "chunks": len(index),
        "dim": int(embedder.embed_queries(["boyut"]).shape[1]),
        "query_embed_ms_median": round(statistics.median(query_times), 1),
        "query_embed_ms_max": round(max(query_times), 1),
        "ram_mb": {"ice_aktarma_sonrasi": round(mem_after_import), "model_sonrasi": round(mem_after_load),
                   "indeksleme_sonrasi": round(mem_after_ingest), "tepe": round(peak_mem)},
        "documents": documents,
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def _fmt(ranks: dict[str, int | None]) -> str:
    return "/".join(str(r) if r else "-" for r in ranks.values())


def report(runs: list[dict[str, Any]]) -> None:
    names = [model_slug(r["model"]) for r in runs]
    print("Doğru parçanın sırası (anlamsal / kelime / birleşik; birleşik sıra iki kanalın ilk 20'si üzerinden RRF).")
    print("Çok belgeli soruda belge başına sıralar '/' ile ayrılır. '-' = bulunamadı.\n")
    header = f"{'Soru':5} {'Tür':16}" + "".join(f" | {n:^30}" for n in names)
    print(header)
    print("-" * len(header))
    by_id = [{r["id"]: r for r in run["results"]} for run in runs]
    for qid in by_id[0]:
        row = f"{qid:5} {by_id[0][qid]['tur']:16}"
        for results in by_id:
            r = results[qid]
            mark = {"basarili": "OK", "kismi": "KIS", "basarisiz": "YOK"}[r["sonuc"]]
            row += f" | {_fmt(r['vektor_sira']):>7} {_fmt(r['kelime_sira']):>7} {_fmt(r['birlesik_sira']):>6} {mark:>4}"
        print(row)

    print("\nTüre göre başarı (ilk 5):")
    for run, name in zip(runs, names):
        by_type: dict[str, list[str]] = defaultdict(list)
        for r in run["results"]:
            by_type[r["tur"]].append(r["sonuc"])
        total = sum(v.count("basarili") for v in by_type.values())
        parts = ", ".join(f"{t} {v.count('basarili')}/{len(v)}" for t, v in sorted(by_type.items()))
        print(f"  {name}: toplam {total}/{len(run['results'])} — {parts}")

    print("\nKaynak ve süre:")
    rows = [
        ("Vektör boyutu", "dim"),
        ("Parça sayısı", "chunks"),
        ("İçe aktarma (sn)", "import_s"),
        ("Model yükleme (sn)", "load_s"),
        ("İndeksleme, 8 PDF (sn)", "ingest_s"),
        ("Sorgu embedding ortanca (ms)", "query_embed_ms_median"),
        ("Sorgu embedding en yüksek (ms)", "query_embed_ms_max"),
    ]
    for label, key in rows:
        print(f"  {label:32}" + "".join(f" {str(run[key]):>12}" for run in runs))
    for key in ("ice_aktarma_sonrasi", "model_sonrasi", "indeksleme_sonrasi", "tepe"):
        print(f"  {'RAM ' + key + ' (MB)':32}" + "".join(f" {run['ram_mb'][key]:>12}" for run in runs))


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--worker")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    if args.worker:
        run_worker(args.worker, args.out)
        return 0

    config = load_config()
    out_dir = config.paths.data_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for model in args.models:
        out = out_dir / f"embedding-{model_slug(model)}.json"
        print(f"Ölçülüyor: {model} ...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "eval.embedding_karsilastir", "--worker", model, "--out", str(out)],
            cwd=PROJECT_ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        runs.append(json.loads(out.read_text(encoding="utf-8")))
    print()
    report(runs)
    combined = out_dir / f"embedding-karsilastirma-{datetime.now():%Y%m%d-%H%M%S}.json"
    combined.write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRapor: {combined}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
