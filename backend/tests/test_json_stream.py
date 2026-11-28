import json
import random

import pytest

from backend.rag.json_stream import StringFieldExtractor

ANSWER = 'Satır 1\n"tırnak" \\ ters\tsekme 😀 ışık {köşeli} [dizi], virgül: ç'


def feed_all(parts, field="cevap"):
    extractor = StringFieldExtractor(field)
    return "".join(extractor.feed(p) for p in parts), extractor


@pytest.mark.parametrize("ensure_ascii", [True, False])
def test_value_is_decoded_for_any_split(ensure_ascii):
    obj = {"durum": "cevaplandi", "cevap": ANSWER, "kaynak_kimlikleri": ["K1", "cevap"]}
    text = json.dumps(obj, ensure_ascii=ensure_ascii, indent=2)
    rng = random.Random(7)
    for _ in range(300):
        cuts = sorted(rng.sample(range(1, len(text)), 10))
        parts = [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)])]
        got, extractor = feed_all(parts)
        assert got == ANSWER
        assert extractor.done


def test_character_by_character_with_surrogate_pair():
    text = json.dumps({"durum": "x", "cevap": "a😀b"}, ensure_ascii=True)
    assert "\\ud83d\\ude00" in text
    got, _ = feed_all(list(text))
    assert got == "a😀b"


def test_nested_values_and_decoy_strings_are_ignored():
    obj = {"meta": {"cevap": "yanlış"}, "liste": ["cevap", {"cevap": "yanlış"}],
           "durum": "cevap", "cevap": "doğru"}
    got, _ = feed_all([json.dumps(obj, ensure_ascii=False)])
    assert got == "doğru"


def test_incomplete_stream_returns_partial_text_without_done():
    got, extractor = feed_all(['{"durum": "bilgi_yok", "cevap": "Belgede bu bil'])
    assert got == "Belgede bu bil"
    assert not extractor.done
