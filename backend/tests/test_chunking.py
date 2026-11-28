import dataclasses

from backend.rag.chunking import Chunker, join_for_index, split_blocks
from backend.rag.extract import DocumentContent, Line, PageContent


def count_words(text: str) -> int:
    # Önek ve özel tokenları taklit etmek için +3.
    return len(text.split()) + 3


def line(text, top, x0=50.0, column="tam", heading=False, size=10.0):
    words, x = [], x0
    for token in text.split():
        words.append({"text": token, "x0": x, "x1": x + len(token) * 5, "top": top,
                      "bottom": top + size, "size": size, "fontname": "Helvetica"})
        x += len(token) * 5 + 3
    return Line(tuple(words), column=column, is_heading=heading)


def paragraph(top, n_lines, prefix, words_per_line=8, leading=12, **kw):
    return [line(" ".join(f"{prefix}{i}_{j}" for j in range(words_per_line)), top + i * leading, **kw)
            for i in range(n_lines)]


def page(number, lines):
    return PageContent(number, None, "ok", lines, "\n".join(l.text for l in lines), 1000, 0)


def make_chunker(config, max_tokens=60, overlap=10):
    chunking = dataclasses.replace(config.chunking, max_tokens=max_tokens, overlap_tokens=overlap)
    return Chunker(chunking, config.extraction, count_words)


def test_join_for_index_removes_line_end_hyphenation():
    assert join_for_index(["evalua-", "tion of the", "  ", "Ankara-", "Istanbul"]) == \
        "evaluation of the Ankara- Istanbul"


def test_blocks_split_on_vertical_gap_and_keep_heading_with_text():
    lines = [line("1. Giris", 100, heading=True)] + paragraph(114, 3, "a") + paragraph(200, 2, "b")
    blocks = split_blocks(lines, gap_ratio=0.8)
    assert len(blocks) == 2
    assert blocks[0].lines[0].text == "1. Giris"
    assert blocks[1].lines[0].text.startswith("b0_0")


def test_caption_attaches_to_nearest_block_below_or_above():
    above_style = [line("Table 2", 100), line("Accuracy by model", 110)] + paragraph(124, 3, "row")
    blocks = split_blocks(above_style + paragraph(300, 3, "text"), gap_ratio=0.8)
    table = blocks[0]
    assert [l.text for l in table.caption] == ["Table 2", "Accuracy by model"]
    assert any(l.text.startswith("row0") for l in table.lines)

    below_style = paragraph(100, 3, "row") + [line("Table 1: Data statistics", 150)] + paragraph(185, 3, "text")
    blocks = split_blocks(below_style, gap_ratio=0.8)
    table = next(b for b in blocks if b.caption)
    assert table.lines[0].text.startswith("row0")
    assert table.lines[-1].text == "Table 1: Data statistics"
    assert not any(b.caption for b in blocks if b is not table)


def test_caption_far_from_any_block_stays_alone():
    lines = [line("Grafik 1: Petrol fiyatlari", 100)] + paragraph(400, 3, "text")
    blocks = split_blocks(lines, gap_ratio=0.8)
    assert blocks[0].caption and len(blocks[0].lines) == 1


def test_chunks_respect_budget_and_never_cross_pages(config):
    doc = DocumentContent([page(1, paragraph(100, 20, "p")), page(2, paragraph(100, 4, "q"))])
    chunks = make_chunker(config).chunk_document(doc)
    assert all(c.token_count <= 60 for c in chunks)
    assert {c.page_number for c in chunks} == {1, 2}
    assert all(("q0_0" in c.text) == (c.page_number == 2) for c in chunks)


def test_long_block_is_split_with_overlap(config):
    text_lines = [line(f"Cumle {i} burada biter.", 100 + i * 12) for i in range(40)]
    chunks = make_chunker(config, max_tokens=40, overlap=10).chunk_document(DocumentContent([page(1, text_lines)]))
    assert len(chunks) > 2
    for first, second in zip(chunks, chunks[1:]):
        last_sentence = first.index_text.split(". ")[-1]
        assert second.index_text.startswith(last_sentence.rstrip(".")[:8])


def test_large_table_is_split_on_rows_with_caption_repeated(config):
    rows = [line(f"model{i} 0.{i}1 0.{i}2 0.{i}3", 124 + i * 10) for i in range(40)]
    lines = [line("Table 3", 100), line("Scores on movies subset", 110)] + rows
    chunks = make_chunker(config, max_tokens=50).chunk_document(DocumentContent([page(1, lines)]))
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text.startswith("Table 3\nScores on movies subset")
        assert chunk.token_count <= 50
    all_rows = [r for c in chunks for r in c.text.split("\n")[2:]]
    assert all_rows == [r.text for r in rows]


def test_section_title_carries_across_pages(config):
    doc = DocumentContent([
        page(1, [line("2. Yontem", 100, heading=True)] + paragraph(114, 2, "a")),
        page(2, paragraph(100, 2, "b")),
    ])
    chunks = make_chunker(config).chunk_document(doc)
    assert [c.section_title for c in chunks] == ["2. Yontem", "2. Yontem"]


def test_blocks_without_letters_or_digits_are_skipped(config):
    doc = DocumentContent([page(1, [line("— • —", 100)] + paragraph(200, 2, "a"))])
    chunks = make_chunker(config).chunk_document(doc)
    assert all("•" not in c.text for c in chunks)
