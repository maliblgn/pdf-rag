import pytest

from backend.rag.context import build_sources, render
from backend.rag.ingest import IngestService
from backend.rag.search import SearchHit
from backend.rag.vector_index import VectorIndex
from backend.storage.db import Database
from backend.tests.pdf_factory import Page, make_pdf, prose_lines


def words(n_lines: int, prefix: str) -> list[str]:
    return [f"{prefix}{i}" for i in range(n_lines * 10)]


@pytest.fixture
def document(tmp_path, config, hashing_embedder):
    """Her sayfası ayrı parça olan 5 sayfalık belge; parçalar ord sırasıyla."""
    db = Database(config.paths.db_path)
    service = IngestService(config, db, hashing_embedder, VectorIndex())
    # Gövde üst kenar bölgesinin altında başlar; yoksa ilk satır tekrar eden başlık sayılır.
    pages = [Page(prose_lines(50, 200, words(4, f"s{p}k"), per_line=10)) for p in range(1, 6)]
    doc, _ = service.register(make_pdf(tmp_path / "belge.pdf", pages), "belge.pdf")
    doc = service.process(doc.id)
    rows = sorted(db.get_chunks([cid for cid, _, _ in db.iter_vectors()]).values(), key=lambda r: r.ord)
    assert len(rows) == 5
    return db, rows


def hit(row) -> SearchHit:
    return SearchHit(row.id, row.document_id, row.file_name, row.page_number, row.page_label,
                     row.section_title, row.text, 0.0, None, None)


def count_words(text: str) -> int:
    return len(text.split())


def test_neighbors_are_added_and_keys_follow_document_order(document):
    db, rows = document
    items = build_sources([hit(rows[2])], count_words, budget=10_000, db=db)
    assert [i.page_number for i in items] == [2, 3, 4]
    assert [i.key for i in items] == ["K1", "K2", "K3"]
    assert [i.neighbor for i in items] == [True, False, True]


def test_neighbor_already_selected_as_primary_is_not_duplicated(document):
    db, rows = document
    items = build_sources([hit(rows[1]), hit(rows[2])], count_words, budget=10_000, db=db)
    assert sorted(i.chunk_id for i in items) == sorted({r.id for r in rows[0:4]})


def test_budget_drops_neighbors_before_lowest_ranked_primary(document):
    db, rows = document
    two_primaries = count_words(render(build_sources([hit(rows[0]), hit(rows[3])], count_words, 10_000, neighbors=False)))
    items = build_sources([hit(rows[0]), hit(rows[3])], count_words, budget=two_primaries, db=db)
    assert {i.chunk_id for i in items} == {rows[0].id, rows[3].id}
    assert not any(i.neighbor for i in items)


def test_lowest_ranked_primary_is_dropped_whole_never_truncated(document):
    db, rows = document
    one = count_words(render(build_sources([hit(rows[0])], count_words, 10_000, neighbors=False)))
    items = build_sources([hit(rows[0]), hit(rows[4])], count_words, budget=one + 5, db=db, neighbors=False)
    assert [i.chunk_id for i in items] == [rows[0].id]
    assert items[0].text == rows[0].text


def test_extra_text_counts_toward_budget(document):
    db, rows = document
    one = count_words(render(build_sources([hit(rows[0])], count_words, 10_000, neighbors=False)))
    assert build_sources([hit(rows[0])], count_words, budget=one, neighbors=False, extra_text=" soru") == []


def test_rendered_block_carries_document_page_and_label(document):
    db, rows = document
    item = build_sources([hit(rows[0])], count_words, 10_000, neighbors=False)[0]
    labelled = item.__class__(**{**item.__dict__, "page_label": "iv"})
    block = render([labelled])
    assert block.startswith("<kaynaklar>\n[K1] Belge: belge.pdf | Sayfa: 1 (basılı: iv)\n")
    assert block.endswith("</kaynaklar>")


def test_document_header_is_given_once_per_document_within_limit(document):
    import sqlite3

    db, rows = document
    with sqlite3.connect(db.path) as conn:
        conn.execute("UPDATE documents SET header_text = ? WHERE id = ?",
                     ("SIRKET ADI A.S.\nTutarlar bin TL\n" + "uzun satir " * 50, rows[0].document_id))
    items = build_sources([hit(rows[1]), hit(rows[3])], count_words, 10_000, db=db, neighbors=False,
                          header_max_tokens=8)
    assert [i.header for i in items] == ["SIRKET ADI A.S. | Tutarlar bin TL", None]
    block = render(items)
    assert block.count("Belge üst bilgisi:") == 1
    assert "[K1] Belge: belge.pdf | Sayfa: 2\nBelge üst bilgisi: SIRKET ADI A.S. | Tutarlar bin TL\n" in block


def test_document_header_counts_toward_budget(document):
    import sqlite3

    db, rows = document
    with sqlite3.connect(db.path) as conn:
        conn.execute("UPDATE documents SET header_text = ? WHERE id = ?", ("SIRKET ADI A.S.", rows[0].document_id))
    plain = count_words(render(build_sources([hit(rows[0])], count_words, 10_000, neighbors=False)))
    assert build_sources([hit(rows[0])], count_words, budget=plain, db=db, neighbors=False, header_max_tokens=20) == []
    assert build_sources([hit(rows[0])], count_words, budget=plain, db=db, neighbors=False, header_max_tokens=0)


def test_neighbors_respect_per_document_cap(document):
    db, rows = document
    items = build_sources([hit(rows[2])], count_words, budget=10_000, db=db, max_per_document=2)
    assert [i.page_number for i in items] == [2, 3]


def test_chunk_caps_count_documents_and_tables_separately():
    from backend.rag.search import ChunkCaps

    caps = ChunkCaps(per_document=3, per_table=1)
    caps.add(1, "5:0")
    assert not caps.allows(1, "5:0")
    assert caps.allows(1, "5:1") and caps.allows(1, "")
    caps.add(1, "5:1")
    caps.add(1, "")
    assert not caps.allows(1, "") and caps.allows(2, "5:0")
    assert ChunkCaps().allows(1, "5:0")
