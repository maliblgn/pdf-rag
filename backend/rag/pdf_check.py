"""PDF ön kontrolü (pypdf): şifreli/bozuk tespiti, sayfa sayısı ve sayfa etiketleri."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pypdf import PdfReader

logger = logging.getLogger(__name__)

CheckStatus = Literal["ok", "sifreli", "bozuk"]


@dataclass(frozen=True)
class PdfCheck:
    status: CheckStatus
    page_count: int
    page_labels: list[str] | None
    error: str | None = None
    title: str | None = None


def _metadata_title(reader: PdfReader) -> str | None:
    try:
        title = reader.metadata.title if reader.metadata else None
    except Exception:
        return None
    title = " ".join(str(title).split()) if title else ""
    return title or None


def check_pdf(path: Path) -> PdfCheck:
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            # Yalnızca sahip parolasıyla korunan PDF'ler boş kullanıcı parolasıyla açılır.
            try:
                opened = bool(reader.decrypt(""))
            except Exception:
                opened = False
            if not opened:
                return PdfCheck("sifreli", 0, None, "PDF parola korumalı")
        page_count = len(reader.pages)
        if page_count == 0:
            return PdfCheck("bozuk", 0, None, "PDF'te sayfa yok")
        labels = None
        if "/PageLabels" in reader.trailer["/Root"]:
            labels = list(reader.page_labels)
        return PdfCheck("ok", page_count, labels, title=_metadata_title(reader))
    except Exception as exc:  # pypdf bozuk dosyada pek çok farklı istisna atabiliyor
        logger.warning("PDF okunamadı path=%s hata=%s", path, exc)
        return PdfCheck("bozuk", 0, None, f"PDF okunamadı: {exc}")
