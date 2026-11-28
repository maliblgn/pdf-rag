"""Bellek içi vektör araması: normalize vektörlerde tam tarama (kosinüs = iç çarpım).

Dışarıya sade bir arayüz sunar; havuz büyürse yalnızca bu modül değiştirilir.
"""

from __future__ import annotations

import threading
from typing import Collection, Iterable

import numpy as np


class VectorIndex:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chunk_ids = np.empty(0, dtype=np.int64)
        self._doc_ids = np.empty(0, dtype=np.int64)
        self._matrix: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._chunk_ids)

    def load(self, rows: Iterable[tuple[int, int, bytes]]) -> None:
        chunk_ids, doc_ids, vectors = [], [], []
        for chunk_id, doc_id, blob in rows:
            chunk_ids.append(chunk_id)
            doc_ids.append(doc_id)
            vectors.append(np.frombuffer(blob, dtype=np.float32))
        with self._lock:
            self._chunk_ids = np.asarray(chunk_ids, dtype=np.int64)
            self._doc_ids = np.asarray(doc_ids, dtype=np.int64)
            self._matrix = np.vstack(vectors) if vectors else None

    def add(self, chunk_ids: Iterable[int], doc_id: int, vectors: np.ndarray) -> None:
        ids = np.asarray(list(chunk_ids), dtype=np.int64)
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(ids) != len(vectors):
            raise ValueError("kimlik ve vektör sayıları eşit olmalı")
        if not len(ids):
            return
        with self._lock:
            if self._matrix is not None and self._matrix.shape[1] != vectors.shape[1]:
                raise ValueError("vektör boyutu indeksle uyuşmuyor")
            self._chunk_ids = np.concatenate([self._chunk_ids, ids])
            self._doc_ids = np.concatenate([self._doc_ids, np.full(len(ids), doc_id, dtype=np.int64)])
            self._matrix = vectors if self._matrix is None else np.vstack([self._matrix, vectors])

    def remove_document(self, doc_id: int) -> None:
        with self._lock:
            keep = self._doc_ids != doc_id
            self._chunk_ids = self._chunk_ids[keep]
            self._doc_ids = self._doc_ids[keep]
            if self._matrix is not None:
                self._matrix = self._matrix[keep] if keep.any() else None

    def search(
        self, query: np.ndarray, k: int, doc_ids: Collection[int] | None = None
    ) -> list[tuple[int, float]]:
        """En benzer k parça: (chunk_id, kosinüs) azalan sırada."""
        with self._lock:
            if self._matrix is None or k <= 0:
                return []
            scores = self._matrix @ np.asarray(query, dtype=np.float32).reshape(-1)
            chunk_ids = self._chunk_ids
            if doc_ids is not None:
                mask = np.isin(self._doc_ids, np.fromiter(doc_ids, dtype=np.int64))
                scores = scores[mask]
                chunk_ids = chunk_ids[mask]
        if not len(scores):
            return []
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(int(chunk_ids[i]), float(scores[i])) for i in top]
