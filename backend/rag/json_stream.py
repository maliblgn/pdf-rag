"""Akan JSON metninden `cevap` alanının değerini geldikçe çözen artımlı ayrıştırıcı.

Ollama yapılandırılmış çıktıyı parça parça gönderir; tam JSON ancak akış bitince doğrulanır.
Bu sınıf yalnızca kullanıcıya erken gösterilecek metni çıkarır: üst düzey nesnedeki hedef
anahtarın dize değerini, kaçış dizileri (\\n, \\", \\uXXXX ve vekil çiftler dahil) parça
sınırlarına bölünmüş olsa bile doğru çözer.
"""

from __future__ import annotations

_SIMPLE_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}


class StringFieldExtractor:
    def __init__(self, field: str = "cevap"):
        self._field = field
        self._depth = 0
        self._in_string = False
        self._escape = ""  # bekleyen kaçış dizisi ("\\" ile başlar)
        self._expect_key = False
        self._current_key = ""
        self._last_key = ""
        self._string_is_key = False
        self._target = False
        self._pending_high: int | None = None
        self.done = False

    def feed(self, text: str) -> str:
        """Yeni gelen JSON parçasını işler; hedef alana eklenen çözülmüş metni döndürür."""
        out: list[str] = []
        for ch in text:
            if self._in_string:
                self._string_char(ch, out)
                continue
            if ch == "{":
                self._depth += 1
                self._expect_key = True
            elif ch == "[":
                self._depth += 1
                self._expect_key = False
            elif ch in "}]":
                self._depth -= 1
            elif ch == ",":
                self._expect_key = self._depth == 1
            elif ch == ":":
                self._expect_key = False
            elif ch == '"':
                self._in_string = True
                self._string_is_key = self._expect_key and self._depth == 1
                self._current_key = ""
                self._target = (
                    not self._string_is_key and self._depth == 1 and self._last_key == self._field
                )
        return "".join(out)

    def _string_char(self, ch: str, out: list[str]) -> None:
        if self._escape:
            self._escape += ch
            if self._escape[1] == "u":
                if len(self._escape) < 6:
                    return
                self._emit_unicode(int(self._escape[2:], 16), out)
            elif self._target:
                self._emit(_SIMPLE_ESCAPES.get(ch, ch), out)
            self._escape = ""
            return
        if ch == "\\":
            self._escape = ch
            return
        if ch == '"':
            self._in_string = False
            if self._string_is_key:
                self._last_key = self._current_key
            elif self._target:
                self._target = False
                self.done = True
            return
        if self._string_is_key:
            self._current_key += ch
        elif self._target:
            self._emit(ch, out)

    def _emit_unicode(self, code: int, out: list[str]) -> None:
        if not self._target:
            return
        if 0xD800 <= code <= 0xDBFF:
            self._pending_high = code
            return
        if 0xDC00 <= code <= 0xDFFF and self._pending_high is not None:
            code = 0x10000 + ((self._pending_high - 0xD800) << 10) + (code - 0xDC00)
            self._pending_high = None
        out.append(chr(code))

    def _emit(self, ch: str, out: list[str]) -> None:
        self._pending_high = None
        out.append(ch)
