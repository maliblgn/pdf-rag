"""Komut satırı: python -m backend.cli <komut>

  ingest <pdf|klasör>...      PDF'leri indeksler (eşzamanlı) ve rapor verir
  list                        belgeleri listeler
  delete <id>                 belgeyi siler
  search "<soru>" [--docs 1,2] [--previous "<önceki soru>"]
  profile <pdf|klasör>...     yalnızca çıkarım profili (indekslemez)
  ask "<soru>" [--conversation N] [--docs 1,2]   cevabı akışlı yazar (Ollama gerekir)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from backend.app.logging_setup import setup_logging
from backend.config import Config, load_config


def _pdfs(paths: list[str]) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        path = Path(raw)
        found.extend(sorted(path.glob("*.pdf")) if path.is_dir() else [path])
    return found


def _services(config: Config):
    from backend.rag.embedding import Embedder
    from backend.rag.ingest import IngestService
    from backend.rag.search import Searcher
    from backend.rag.vector_index import VectorIndex
    from backend.storage.db import Database

    db = Database(config.paths.db_path)
    embedder = Embedder(config.embedding)
    index = VectorIndex()
    index.load(db.iter_vectors())
    return db, embedder, index, IngestService(config, db, embedder, index), Searcher(
        config.search, db, index, embedder
    )


def cmd_ingest(config: Config, args: argparse.Namespace) -> int:
    db, _, _, service, _ = _services(config)
    if service.reindex_required():
        print("UYARI: indeks ayarları değişmiş; mevcut belgeler yeniden indekslenmeli.")
    for pdf in _pdfs(args.paths):
        started = time.perf_counter()
        document, created = service.register(pdf, pdf.name)
        if created or document.status in ("hata", "kuyrukta", "isleniyor"):
            document = service.process(document.id)
        assert document is not None
        note = "" if created else " (zaten vardı)"
        print(
            f"[{document.id:3d}] {document.status:9s} sayfa={document.page_count:3d} "
            f"parça={document.chunk_count:4d} okunamayan={document.unreadable_pages or '-'} "
            f"boş={document.blank_pages or '-'} {time.perf_counter() - started:5.1f} sn  "
            f"{document.file_name}{note}" + (f"  HATA: {document.error}" if document.error else "")
        )
    return 0


def cmd_list(config: Config, args: argparse.Namespace) -> int:
    from backend.storage.db import Database

    for d in Database(config.paths.db_path).list_documents():
        print(f"[{d.id:3d}] {d.status:9s} sayfa={d.page_count:3d} parça={d.chunk_count:4d} {d.file_name}")
    return 0


def cmd_delete(config: Config, args: argparse.Namespace) -> int:
    _, _, _, service, _ = _services(config)
    document = service.delete(args.id)
    print(f"silindi: {document.file_name}" if document else f"belge yok: {args.id}")
    return 0 if document else 1


def cmd_search(config: Config, args: argparse.Namespace) -> int:
    _, _, _, _, searcher = _services(config)
    doc_ids = [int(x) for x in args.docs.split(",")] if args.docs else None
    result = searcher.search(args.question, doc_ids, args.previous)
    print(f"sorgu: {result.query}  ({', '.join(f'{k}={v:.0f}' for k, v in result.timings_ms.items())})")
    for i, hit in enumerate(result.hits, 1):
        print(
            f"{i}. {hit.file_name} s.{hit.page_number} rrf={hit.score:.4f} "
            f"vektör#{hit.vector_rank or '-'} kelime#{hit.keyword_rank or '-'}"
        )
        print("   " + hit.text[:300].replace("\n", " ") + ("…" if len(hit.text) > 300 else ""))
    return 0


def cmd_ask(config: Config, args: argparse.Namespace) -> int:
    from backend.rag.answer import AnswerService
    from backend.rag.llm import make_llm_client
    from backend.rag.qwen_tokens import QwenTokenCounter

    db, embedder, _, _, searcher = _services(config)
    doc_ids = [int(x) for x in args.docs.split(",")] if args.docs else None
    tokens = QwenTokenCounter(config.answer)
    # Süreler uygulamadaki gibi ölçülsün: modeller açılışta yüklenir, ilk soruda değil.
    embedder.load()
    tokens.load()
    with make_llm_client(config) as llm:
        service = AnswerService(config, db, searcher, llm, tokens)
        for event in service.ask_events(args.question, args.conversation, doc_ids):
            if event["tip"] == "baslangic":
                print(f"[konuşma {event['konusma_id']}]")
            elif event["tip"] == "durum":
                print(f"[durum: {event['durum']}]")
            elif event["tip"] == "parca":
                print(event["metin"], end="", flush=True)
            elif event["tip"] == "son":
                result = event["sonuc"]
                print()
                if result.not_:
                    print(result.not_)
                for source in result.kaynaklar:
                    print(f"  [{source['kimlik']}] {source['belge']} s.{source['sayfa']}")
                if result.kaynaksiz:
                    print("  UYARI: cevap kaynaksız")
                if result.hata:
                    print(f"  HATA: {result.hata}")
                print(f"  durum={result.durum} süre={result.sure_ms} token={result.tokenler}")
    return 0


def cmd_models(config: Config, args: argparse.Namespace) -> int:
    """Etkin sağlayıcıdaki modeller; config'teki model * ile işaretlenir."""
    from backend.rag.llm import make_llm_client

    with make_llm_client(config) as llm:
        for name in llm.list_models():
            print(f"{'*' if name == config.model_name else ' '} {name}")
    return 0


def cmd_profile(config: Config, args: argparse.Namespace) -> int:
    from backend.rag.extract import extract_document
    from backend.rag.pdf_check import check_pdf

    for pdf in _pdfs(args.paths):
        started = time.perf_counter()
        check = check_pdf(pdf)
        if check.status != "ok":
            print(f"{pdf.name}: {check.status} ({check.error})")
            continue
        content = extract_document(pdf, config.extraction, check.page_labels, config.tables)
        isolated = content.isolated_turkish_letters()
        words = sum(len(line.words) for p in content.pages for line in p.lines)
        print(
            f"{pdf.name}: sayfa={len(content.pages)} iki_sütun={[p.page_number for p in content.pages if p.two_column]} "
            f"okunamayan={content.unreadable_pages} boş={content.blank_pages} "
            f"ayıklanan_tekrar_satır={sum(p.removed_lines for p in content.pages)} "
            f"etiket={'var' if check.page_labels else 'yok'} kelime={words} "
            f"ayrık_türkçe_harf={sum(isolated.values())} (sayfa {sorted(isolated)[:10]}) "
            f"{time.perf_counter() - started:.1f} sn"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m backend.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ingest")
    p.add_argument("paths", nargs="+")
    sub.add_parser("list")
    p = sub.add_parser("delete")
    p.add_argument("id", type=int)
    p = sub.add_parser("search")
    p.add_argument("question")
    p.add_argument("--docs")
    p.add_argument("--previous")
    p = sub.add_parser("profile")
    p.add_argument("paths", nargs="+")
    p = sub.add_parser("ask")
    p.add_argument("question")
    p.add_argument("--conversation", type=int)
    p.add_argument("--docs")
    sub.add_parser("models")
    args = parser.parse_args(argv)

    config = load_config()
    setup_logging(config)
    commands = {
        "ingest": cmd_ingest,
        "list": cmd_list,
        "delete": cmd_delete,
        "search": cmd_search,
        "profile": cmd_profile,
        "ask": cmd_ask,
        "models": cmd_models,
    }
    return commands[args.command](config, args)


if __name__ == "__main__":
    sys.exit(main())
