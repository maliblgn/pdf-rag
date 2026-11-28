"""FTS5 için Türkçe normalizasyon. İndekslenen metin ve sorgu aynı fonksiyondan geçer.

Sıra: NFKC → Türkçe küçük harf (İ→i, I→ı) → kesme işaretinden sonraki ekin atılması →
kelimelere ayırma → snowball Türkçe kök → ı→i katlama. Katlama, İngilizce belgelerde
büyük I ile başlayan kelimelerin küçük harfle yazılmış sorgularla eşleşmesi içindir.
"""

from __future__ import annotations

import re
import threading
import unicodedata

import snowballstemmer

_TOKEN_RE = re.compile(r"\w+")
# "TCMB'nin" → "TCMB": özel isimden sonra kesmeyle gelen ek ayrı bir kelime olmasın.
_APOSTROPHE_SUFFIX_RE = re.compile(r"(\w)['’]\w+")
_COMBINING_DOT_ABOVE = "̇"

_local = threading.local()


def _stemmer() -> snowballstemmer.stemmer:
    # snowball stemmer nesneleri iş parçacıkları arasında paylaşılmamalı.
    stemmer = getattr(_local, "stemmer", None)
    if stemmer is None:
        stemmer = _local.stemmer = snowballstemmer.stemmer("turkish")
    return stemmer


def turkish_lower(text: str) -> str:
    # NFKC, ayrık yazılmış "I + üst nokta" dizisini İ'ye birleştirir; bu yüzden önce gelir.
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("İ", "i").replace("I", "ı").lower()
    return text.replace(_COMBINING_DOT_ABOVE, "")


def normalize_tokens(text: str) -> list[str]:
    lowered = _APOSTROPHE_SUFFIX_RE.sub(r"\1", turkish_lower(text))
    tokens = _TOKEN_RE.findall(lowered)
    return [stem.replace("ı", "i") for stem in _stemmer().stemWords(tokens)]


def normalize_for_index(text: str) -> str:
    return " ".join(normalize_tokens(text))


def fts_match_query(text: str) -> str | None:
    """Sorguyu FTS5 MATCH ifadesine çevirir: her kök tırnak içinde, OR ile bağlı.

    Kökler yalnızca harf/rakam içerdiği için tırnaklama FTS sözdizimini (NEAR, *, -, :)
    kullanıcı girdisinden tamamen ayırır.
    """
    seen: dict[str, None] = {}
    for token in normalize_tokens(text):
        seen.setdefault(token, None)
    if not seen:
        return None
    return " OR ".join(f'"{token}"' for token in seen)
