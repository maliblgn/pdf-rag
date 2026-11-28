import numpy as np
import pytest

from backend.rag.vector_index import VectorIndex


def unit(*values):
    v = np.asarray(values, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_search_returns_most_similar_first():
    index = VectorIndex()
    index.add([1, 2, 3], doc_id=10, vectors=np.vstack([unit(1, 0), unit(0, 1), unit(1, 1)]))
    hits = index.search(unit(1, 0.1), k=2)
    assert [cid for cid, _ in hits] == [1, 3]
    assert hits[0][1] > hits[1][1]


def test_document_filter_and_removal():
    index = VectorIndex()
    index.add([1], doc_id=10, vectors=unit(1, 0)[None])
    index.add([2], doc_id=20, vectors=unit(1, 0.2)[None])
    assert [cid for cid, _ in index.search(unit(1, 0), k=5, doc_ids=[20])] == [2]
    assert index.search(unit(1, 0), k=5, doc_ids=[]) == []
    index.remove_document(10)
    assert [cid for cid, _ in index.search(unit(1, 0), k=5)] == [2]
    index.remove_document(20)
    assert len(index) == 0 and index.search(unit(1, 0), k=5) == []


def test_load_from_blobs_and_dimension_check():
    index = VectorIndex()
    index.load([(5, 1, unit(0, 1).tobytes()), (6, 1, unit(1, 0).tobytes())])
    assert index.search(unit(0, 1), k=1)[0][0] == 5
    with pytest.raises(ValueError):
        index.add([7], doc_id=1, vectors=np.ones((1, 3), dtype=np.float32))
