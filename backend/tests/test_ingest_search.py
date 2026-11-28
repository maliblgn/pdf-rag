import dataclasses

import pytest
from pypdf import PdfWriter

from backend.rag.ingest import INDEX_SIGNATURE_KEY, IngestService, IngestWorker, clean_file_name
from backend.rag.search import Searcher, build_search_query, reciprocal_rank_fusion
from backend.rag.vector_index import VectorIndex
from backend.storage.db import Database
from backend.tests.pdf_factory import Page, Text, make_pdf, prose_lines

BUDGET_TEXT = ("Kurumsal mali durum ve beklentiler raporu temmuz ayi sonuna kadar hazirlanmalidir "
               "rapor butce giderleri gelirleri ve finansman bilgilerini icerir ").split()
POLICY_TEXT = ("Universite yapay zeka politikasi ogrencilerin odevlerde yapay zeka araclarini "
               "nasil kullanacagini ve akademik durustluk kurallarini belirler ").split()


@pytest.fixture
def services(config, hashing_embedder):
    db = Database(config.paths.db_path)
    index = VectorIndex()
    service = IngestService(config, db, hashing_embedder, index)
    searcher = Searcher(config.search, db, index, hashing_embedder)
    return db, index, service, searcher


def text_pdf(path, words, pages=2):
    return make_pdf(path, [Page(prose_lines(50, 120, words * 3, per_line=10)) for _ in range(pages)])


def ingest(service, path):
    document, created = service.register(path, path.name)
    assert created
    return service.process(document.id)


def test_rrf_and_follow_up_query():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1]], k=60)
    assert [cid for cid, _ in fused] == [1, 3, 2]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert build_search_query("Peki ikincisi?", "Ilk soru nedir?") == "Ilk soru nedir? Peki ikincisi?"
    assert build_search_query(" Soru ", None) == "Soru"


def test_ingest_indexes_pages_chunks_vectors_and_fts(tmp_path, services):
    db, index, service, _ = services
    document = ingest(service, text_pdf(tmp_path / "butce.pdf", BUDGET_TEXT))
    assert document.status == "hazir"
    assert document.page_count == 2
    assert document.chunk_count > 0
    assert len(index) == document.chunk_count
    assert db.count_fts_rows() == document.chunk_count
    assert [p.page_number for p in db.get_pages(document.id)] == [1, 2]
    assert db.get_meta(INDEX_SIGNATURE_KEY) is not None


def test_search_finds_right_document_and_respects_scope(tmp_path, services):
    db, _, service, searcher = services
    budget = ingest(service, text_pdf(tmp_path / "butce.pdf", BUDGET_TEXT))
    policy = ingest(service, text_pdf(tmp_path / "politika.pdf", POLICY_TEXT))

    result = searcher.search("Rapor en geç ne zaman hazırlanmalı?")
    assert result.hits[0].document_id == budget.id
    assert result.hits[0].keyword_rank is not None

    scoped = searcher.search("Rapor en geç ne zaman hazırlanmalı?", doc_ids=[policy.id])
    assert {h.document_id for h in scoped.hits} == {policy.id}


def test_identical_text_in_two_documents_is_returned_once(tmp_path, services):
    _, _, service, searcher = services
    ingest(service, text_pdf(tmp_path / "a.pdf", BUDGET_TEXT, pages=1))
    ingest(service, make_pdf(tmp_path / "b.pdf", [Page(prose_lines(50, 120, BUDGET_TEXT * 3, per_line=10)),
                                                   Page([Text(50, 100, "Ek sayfa")])]))
    hits = searcher.search("temmuz ayi sonuna kadar rapor").hits
    texts = [h.text for h in hits]
    assert len(texts) == len(set(texts))


def test_same_content_is_not_indexed_twice(tmp_path, services):
    db, _, service, _ = services
    path = text_pdf(tmp_path / "butce.pdf", BUDGET_TEXT)
    first = ingest(service, path)
    copy = tmp_path / "kopya.pdf"
    copy.write_bytes(path.read_bytes())
    again, created = service.register(copy, "kopya.pdf")
    assert not created and again.id == first.id
    assert len(db.list_documents()) == 1


def test_delete_removes_everything(tmp_path, services, config):
    db, index, service, searcher = services
    document = ingest(service, text_pdf(tmp_path / "butce.pdf", BUDGET_TEXT))
    stored = config.paths.pdf_dir / f"{document.sha256}.pdf"
    assert stored.exists()

    service.delete(document.id)
    assert db.get_document(document.id) is None
    assert db.get_pages(document.id) == []
    assert db.count_fts_rows() == 0
    assert len(index) == 0
    assert not stored.exists()
    assert searcher.search("rapor temmuz").hits == []


def test_failed_write_rolls_back_whole_document(tmp_path, services, monkeypatch):
    db, index, service, _ = services
    document = ingest(service, text_pdf(tmp_path / "butce.pdf", BUDGET_TEXT))
    before = (document.chunk_count, db.count_fts_rows(), len(db.get_pages(document.id)))

    # Yeniden işlemede yazma ortasında hata: önceki içerik silinmiş olmamalı.
    original = db.save_document_content

    def failing(doc_id, status, pages, chunks, normalized, vectors, unreadable, blank):
        broken = list(chunks)
        broken[-1] = dataclasses.replace(broken[-1], text=None)  # NOT NULL ihlali
        return original(doc_id, status, pages, broken, normalized, vectors, unreadable, blank)

    monkeypatch.setattr(db, "save_document_content", failing)
    result = service.process(document.id)
    assert result.status == "hata"
    after = (db.get_document(document.id).chunk_count, db.count_fts_rows(), len(db.get_pages(document.id)))
    assert after == before


def test_encrypted_corrupt_and_scanned_documents_get_status(tmp_path, services):
    db, index, service, _ = services
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt(user_password="gizli", owner_password="sahip")
    encrypted = tmp_path / "sifreli.pdf"
    with encrypted.open("wb") as f:
        writer.write(f)
    corrupt = tmp_path / "bozuk.pdf"
    corrupt.write_bytes(b"%PDF-1.4\nbozuk icerik")
    scanned = make_pdf(tmp_path / "taranmis.pdf", [Page(images=[(0, 0, 595, 842)])] * 3)
    partial = make_pdf(tmp_path / "kismi.pdf", [Page(prose_lines(50, 120, BUDGET_TEXT, 10)),
                                                Page(images=[(0, 0, 595, 842)])])

    assert ingest(service, encrypted).status == "sifreli"
    assert ingest(service, corrupt).status == "bozuk"
    scanned_doc = ingest(service, scanned)
    assert scanned_doc.status == "okunamadi"
    assert scanned_doc.unreadable_pages == [1, 2, 3]
    partial_doc = ingest(service, partial)
    assert partial_doc.status == "kismi"
    assert partial_doc.unreadable_pages == [2]
    # Yalnızca kısmi belgenin parçaları aranabilir.
    assert len(index) == partial_doc.chunk_count


def test_reindex_required_when_settings_change(tmp_path, services, config, hashing_embedder):
    db, index, service, _ = services
    ingest(service, text_pdf(tmp_path / "butce.pdf", BUDGET_TEXT))
    assert not service.reindex_required()
    changed = dataclasses.replace(config, chunking=dataclasses.replace(config.chunking, max_tokens=200))
    assert IngestService(changed, db, hashing_embedder, index).reindex_required()


def test_worker_processes_queue_in_background(tmp_path, services):
    db, _, service, _ = services
    worker = IngestWorker(service)
    worker.start()
    try:
        document, _ = service.register(text_pdf(tmp_path / "butce.pdf", BUDGET_TEXT), "butce.pdf")
        assert document.status == "kuyrukta"
        worker.submit(document.id)
        worker.wait_idle()
        assert db.get_document(document.id).status == "hazir"
    finally:
        worker.stop(timeout=10)


def test_vectors_reload_only_for_searchable_documents(tmp_path, services):
    db, _, service, _ = services
    ok = ingest(service, text_pdf(tmp_path / "butce.pdf", BUDGET_TEXT))
    ingest(service, make_pdf(tmp_path / "taranmis.pdf", [Page(images=[(0, 0, 595, 842)])]))
    reloaded = VectorIndex()
    reloaded.load(db.iter_vectors())
    assert len(reloaded) == ok.chunk_count


def test_clean_file_name_strips_paths():
    assert clean_file_name("..\\..\\gizli\\rapor.pdf") == "rapor.pdf"
    assert clean_file_name("/etc/passwd") == "passwd"
    assert clean_file_name("   ") == "belge.pdf"
    assert clean_file_name("C:\\x\\..\\y.pdf") == "y.pdf"
    assert clean_file_name("../../") == "belge.pdf"


@pytest.mark.parametrize("name", ["..", ".", "../..", "..\\", "\x00", "\n.."])
def test_clean_file_name_never_returns_a_relative_path_component(name):
    assert clean_file_name(name) == "belge.pdf"


def test_clean_file_name_drops_control_and_direction_characters():
    assert clean_file_name("rapor\r\n\x00.pdf") == "rapor.pdf"
    # U+202E tersine çevirme ile "rapor‮fdp.exe" listede "raporexe.pdf" gibi görünürdü.
    assert clean_file_name("rapor\u202efdp.exe") == "raporfdp.exe"


def report_pages(n=4):
    pages = []
    for i in range(1, n + 1):
        texts = [Text(50, 20, "AKDENIZ ENERJI A.S. - Sunum para birimi bin TL", 9), Text(270, 810, f"{i}", 9)]
        texts += prose_lines(50, 200, BUDGET_TEXT[i:] + BUDGET_TEXT[:i], per_line=10)
        pages.append(Page(texts))
    return pages


def test_header_lines_become_one_searchable_chunk(tmp_path, services):
    db, index, service, searcher = services
    document = ingest(service, make_pdf(tmp_path / "rapor.pdf", report_pages()))
    rows = db.get_chunks([cid for cid, _, _ in db.iter_vectors()]).values()
    headers = [r for r in rows if r.section_title == "Belge üst bilgisi"]
    assert len(headers) == 1 and headers[0].page_number == 1
    assert "Sunum para birimi bin TL" in headers[0].text
    assert db.get_document_headers([document.id])[document.id] == "AKDENIZ ENERJI A.S. - Sunum para birimi bin TL"
    hits = searcher.search("sunum para birimi").hits
    assert hits and hits[0].chunk_id == headers[0].id


def test_title_goes_to_keyword_search_only(tmp_path, services, config):
    import sqlite3

    db, index, service, searcher = services
    pages = [Page([Text(50, 120, "Kuveyt Turk Portfoy Raporu", 20)] + prose_lines(50, 200, BUDGET_TEXT * 2, 10))]
    document = ingest(service, make_pdf(tmp_path / "rapor0.pdf", pages))
    with sqlite3.connect(config.paths.db_path) as conn:
        title = conn.execute("SELECT title FROM documents WHERE id = ?", (document.id,)).fetchone()[0]
        texts = conn.execute("SELECT text, index_text FROM chunks").fetchall()
        fts = [r[0] for r in conn.execute("SELECT norm_text FROM chunks_fts")]
    assert title == "Kuveyt Turk Portfoy Raporu"
    # Embedding ve gösterim metni başlıkla başlamaz; yalnızca FTS metni başlık içerir.
    assert all(not index_text.startswith("Kuveyt Turk Portfoy Raporu\n") for _, index_text in texts)
    assert all(norm.startswith("kuveyt turk portfoy rapor") for norm in fts)
    hits = searcher.search("Portföy raporundaki giderler").hits
    assert hits and hits[0].keyword_rank is not None


def test_keyword_text():
    from backend.rag.ingest import keyword_text

    assert keyword_text("Başlık", "metin") == "Başlık\nmetin"
    assert keyword_text(None, "metin") == "metin"


def test_per_document_cap_lets_other_documents_into_results(tmp_path, services, config, hashing_embedder):
    db, index, service, _ = services
    pages = [Page(prose_lines(50, 120, [f"{w}{p}" for w in BUDGET_TEXT] + BUDGET_TEXT * 2, per_line=10))
             for p in range(5)]
    budget = ingest(service, make_pdf(tmp_path / "butce.pdf", pages))
    policy = ingest(service, text_pdf(tmp_path / "politika.pdf", POLICY_TEXT))
    question = "Rapor bütçe giderleri gelirleri ne zaman hazırlanmalı?"

    uncapped = Searcher(config.search, db, index, hashing_embedder).search(question)
    assert [h.document_id for h in uncapped.hits].count(budget.id) > 2

    capped_cfg = dataclasses.replace(config.search, max_chunks_per_document=2)
    capped = Searcher(capped_cfg, db, index, hashing_embedder).search(question)
    assert [h.document_id for h in capped.hits].count(budget.id) == 2
    assert policy.id in {h.document_id for h in capped.hits}
    assert capped.hits[0].chunk_id == uncapped.hits[0].chunk_id


def test_follow_up_keeps_top_combined_hits_and_fills_rest_from_current_question(tmp_path, services, config,
                                                                             hashing_embedder):
    db, index, service, _ = services
    budget = ingest(service, text_pdf(tmp_path / "butce.pdf", BUDGET_TEXT))
    policy = ingest(service, text_pdf(tmp_path / "politika.pdf", POLICY_TEXT))
    cfg = dataclasses.replace(config.search, final_k=2, follow_up_keep_combined=1)
    searcher = Searcher(cfg, db, index, hashing_embedder)
    previous = " ".join(BUDGET_TEXT * 2)
    question = "yapay zeka politikasi akademik durustluk"

    combined = searcher.search(build_search_query(question, previous))
    current = searcher.search(question)
    result = searcher.search(question, previous_question=previous)

    assert combined.hits[0].document_id == budget.id
    assert result.hits[0].chunk_id == combined.hits[0].chunk_id
    assert result.hits[1].chunk_id == next(h.chunk_id for h in current.hits
                                           if h.chunk_id != combined.hits[0].chunk_id)
    assert result.hits[1].document_id == policy.id
    assert result.query == build_search_query(question, previous)


def test_without_previous_question_one_search_is_made(tmp_path, services, hashing_embedder, monkeypatch):
    db, index, service, searcher = services
    ingest(service, text_pdf(tmp_path / "butce.pdf", BUDGET_TEXT))
    calls = []
    original = hashing_embedder.embed_queries
    monkeypatch.setattr(hashing_embedder, "embed_queries", lambda qs: calls.append(list(qs)) or original(qs))
    searcher.search("rapor butce", previous_question=None)
    searcher.search("rapor butce", previous_question="  ")
    assert calls == [["rapor butce"], ["rapor butce"]]
    searcher.search("rapor butce", previous_question="mali durum")
    assert calls[2:] == [["mali durum rapor butce"], ["rapor butce"]]
