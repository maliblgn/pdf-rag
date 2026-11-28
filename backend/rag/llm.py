"""Model istemcileri: Ollama /api/chat ve OpenAI uyumlu /chat/completions (ör. Groq).

Ollama'da her istekte üst düzey `think: false` ve açık `num_ctx` gönderilir; düşünme
çıktısını yalnızca gizlemek yeterli sayılmaz. OpenAI uyumlu istemci akışı Ollama'nın satır
biçimine çevirir; cevap katmanı (answer.py) iki sağlayıcıda da aynı yoldan geçer.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Iterator

import httpx

from backend.config import Config, OllamaConfig, OpenAICompatConfig

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Model çağrısı başarısız ("model hatası")."""


class LLMUnavailableError(LLMError):
    """Model sunucusuna bağlanılamadı."""


class OllamaUnavailableError(LLMUnavailableError):
    """Ollama sunucusuna bağlanılamadı."""


class LLMRateLimitError(LLMError):
    """Sağlayıcının istek/token kotası doldu ve beklemeye değmeyecek kadar uzun süre dolu kalacak."""


# Cevap katmanı hatayı metin olarak saklar; değerlendirme kota dolduğunu bu ifadeden anlar.
QUOTA_MESSAGE = "Model sağlayıcısının kullanım kotası doldu"


class LLMTimeoutError(LLMError):
    """Model yanıtı zaman aşımına uğradı ("süre aşımı")."""


@dataclass(frozen=True)
class ChatResult:
    content: str
    thinking: str | None
    done_reason: str | None
    prompt_eval_count: int
    prompt_eval_duration_ns: int
    eval_count: int
    eval_duration_ns: int
    load_duration_ns: int
    total_duration_ns: int

    @property
    def tokens_per_second(self) -> float | None:
        if self.eval_duration_ns <= 0:
            return None
        return self.eval_count / (self.eval_duration_ns / 1e9)


class OllamaClient:
    def __init__(self, config: OllamaConfig, transport: httpx.BaseTransport | None = None):
        self._config = config
        self._client = httpx.Client(
            base_url=config.base_url,
            timeout=httpx.Timeout(
                config.request_timeout_seconds, connect=config.connect_timeout_seconds
            ),
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OllamaClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def build_chat_payload(
        self, messages: list[dict[str, str]], format: dict[str, Any] | str | None = None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "think": False,
            "stream": False,
            "keep_alive": self._config.keep_alive,
            "options": {
                "num_ctx": self._config.num_ctx,
                "num_predict": self._config.num_predict,
                "num_gpu": self._config.num_gpu,
                "temperature": self._config.temperature,
                "presence_penalty": self._config.presence_penalty,
            },
        }
        if format is not None:
            payload["format"] = format
        return payload

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        format: dict[str, Any] | str | None = None,
        deadline: float | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Akışlı /api/chat: Ollama'nın her JSON satırını sözlük olarak verir.

        `deadline` (time.monotonic değeri) aşılırsa LLMTimeoutError atar; httpx'in okuma
        zaman aşımı parça başına olduğu için toplam süre ayrıca denetlenir.
        """
        payload = self.build_chat_payload(messages, format)
        payload["stream"] = True
        try:
            with self._client.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code != 200:
                    detail = response.read().decode("utf-8", "replace")[:300]
                    raise LLMError(f"Ollama /api/chat HTTP {response.status_code}: {detail}")
                for line in response.iter_lines():
                    if deadline is not None and time.monotonic() > deadline:
                        raise LLMTimeoutError("Model yanıtı zaman aşımına uğradı")
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line)
                    except ValueError as exc:
                        raise LLMError("Ollama akışında geçersiz JSON satırı") from exc
                    if "error" in data:
                        raise LLMError(f"Ollama hatası: {data['error']}")
                    yield data
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise OllamaUnavailableError(
                f"Ollama'ya bağlanılamadı ({self._config.base_url}). Ollama çalışıyor mu?"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("Model yanıtı zaman aşımına uğradı") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama isteği başarısız: {exc}") from exc

    def warmup(self) -> float:
        """Modeli boş bir istekle belleğe yükler; süreyi saniye olarak döndürür.

        Seçenekler cevap çağrılarıyla aynı olmalı; num_ctx/num_gpu farklı olursa Ollama
        modeli ilk gerçek soruda yeniden yükler.
        """
        started = time.perf_counter()
        self._request(
            "POST",
            "/api/generate",
            json={
                "model": self._config.model,
                "keep_alive": self._config.keep_alive,
                "options": {"num_ctx": self._config.num_ctx, "num_gpu": self._config.num_gpu},
            },
        )
        return time.perf_counter() - started

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = self._client.request(method, path, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise OllamaUnavailableError(
                f"Ollama'ya bağlanılamadı ({self._config.base_url}). Ollama çalışıyor mu?"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("Model yanıtı zaman aşımına uğradı") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama isteği başarısız: {exc}") from exc

        if response.status_code != 200:
            detail = response.text[:300]
            raise LLMError(f"Ollama {path} HTTP {response.status_code}: {detail}")
        try:
            return response.json()
        except ValueError as exc:
            raise LLMError(f"Ollama {path} geçersiz JSON döndürdü") from exc

    def chat(
        self, messages: list[dict[str, str]], format: dict[str, Any] | str | None = None
    ) -> ChatResult:
        data = self._request("POST", "/api/chat", json=self.build_chat_payload(messages, format))
        message = data.get("message") or {}
        result = ChatResult(
            content=message.get("content", ""),
            thinking=message.get("thinking") or None,
            done_reason=data.get("done_reason"),
            prompt_eval_count=int(data.get("prompt_eval_count", 0)),
            prompt_eval_duration_ns=int(data.get("prompt_eval_duration", 0)),
            eval_count=int(data.get("eval_count", 0)),
            eval_duration_ns=int(data.get("eval_duration", 0)),
            load_duration_ns=int(data.get("load_duration", 0)),
            total_duration_ns=int(data.get("total_duration", 0)),
        )
        logger.info(
            "chat model=%s prompt_tokens=%d eval_tokens=%d total_s=%.2f",
            self._config.model,
            result.prompt_eval_count,
            result.eval_count,
            result.total_duration_ns / 1e9,
        )
        return result

    def list_models(self) -> list[str]:
        data = self._request("GET", "/api/tags")
        return [m.get("name", "") for m in data.get("models", [])]

    def running_models(self) -> list[dict[str, Any]]:
        return list(self._request("GET", "/api/ps").get("models", []))

    def version(self) -> str:
        return str(self._request("GET", "/api/version").get("version", ""))

    def unload(self) -> None:
        """Modeli bellekten boşaltır (soğuk açılış ölçümü için)."""
        self._request("POST", "/api/generate", json={"model": self._config.model, "keep_alive": 0})

    def has_model(self) -> bool:
        return self._config.model in self.list_models()


_DURATION_PART_RE = re.compile(r"([\d.]+)(ms|h|m|s)")
_DURATION_UNITS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}


def parse_wait_seconds(value: str | None) -> float | None:
    """Retry-After ("7") ya da Groq'un sıfırlanma süresi ("1m26.4s", "450ms") → saniye."""
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    parts = _DURATION_PART_RE.findall(value)
    if not parts or "".join(n + u for n, u in parts) != value:
        return None
    return sum(float(n) * _DURATION_UNITS[u] for n, u in parts)


class OpenAICompatClient:
    """OpenAI uyumlu akışlı sohbet istemcisi.

    Anahtar yalnızca ortam değişkeninden okunur ve yalnızca Authorization başlığında kullanılır;
    hiçbir log satırına ya da hata metnine girmez.
    """

    def __init__(self, config: OpenAICompatConfig, transport: httpx.BaseTransport | None = None,
                 sleep=time.sleep):
        self._config = config
        self._sleep = sleep
        api_key = os.environ.get(config.api_key_env, "").strip()
        self._has_key = bool(api_key)
        self._client = httpx.Client(
            base_url=config.base_url,
            timeout=httpx.Timeout(config.request_timeout_seconds, connect=config.connect_timeout_seconds),
            transport=transport,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OpenAICompatClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _require_key(self) -> None:
        if not self._has_key:
            raise LLMError(f"{self._config.api_key_env} ortam değişkeni tanımlı değil (.env ya da Secrets)")

    def _key_rejected(self) -> LLMError:
        return LLMError(f"Model sağlayıcısı anahtarı reddetti (HTTP 401); {self._config.api_key_env} değerini kontrol edin")

    def build_chat_payload(
        self, messages: list[dict[str, str]], format: dict[str, Any] | str | None = None
    ) -> dict[str, Any]:
        c = self._config
        payload: dict[str, Any] = {
            "model": c.model,
            "messages": messages,
            "stream": True,
            "temperature": c.temperature,
            "max_completion_tokens": c.max_tokens,
        }
        if isinstance(format, dict) and c.response_format == "json_schema":
            # Kısıtlı çözümleme (strict) tüm alanların zorunlu olmasını ve ek alan olmamasını ister.
            schema = dict(format, additionalProperties=False)
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "cevap", "strict": True, "schema": schema},
            }
        elif format is not None:
            payload["response_format"] = {"type": "json_object"}
        if c.reasoning_effort:
            payload["reasoning_effort"] = c.reasoning_effort
        if c.reasoning_format:
            payload["reasoning_format"] = c.reasoning_format
        return payload

    def _retry_wait(self, response: httpx.Response, attempt: int) -> float:
        for name in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
            wait = parse_wait_seconds(response.headers.get(name))
            if wait is not None:
                return wait
        return float(2 ** attempt)

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        format: dict[str, Any] | str | None = None,
        deadline: float | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Akışlı /chat/completions; parçaları Ollama /api/chat satırı biçiminde verir.

        Yalnızca `delta.content` alınır; düşünme alanları (reasoning) cevaba eklenmez. Son satır
        `done: True`, `done_reason`, `prompt_eval_count`, `eval_count` taşır. 429'da Retry-After kadar
        bekleyip yeniden dener; bekleme `retry_max_wait_seconds`'ı ya da deadline'ı aşarsa
        LLMRateLimitError atar.
        """
        self._require_key()
        payload = self.build_chat_payload(messages, format)
        c = self._config
        attempt = 0
        try:
            while True:
                with self._client.stream("POST", "/chat/completions", json=payload) as response:
                    if response.status_code == 429:
                        response.read()
                        wait = self._retry_wait(response, attempt)
                        too_late = deadline is not None and time.monotonic() + wait > deadline
                        if attempt >= c.max_retries or wait > c.retry_max_wait_seconds or too_late:
                            raise LLMRateLimitError(
                                f"{QUOTA_MESSAGE} (HTTP 429, yeniden deneme {wait:.0f} sn sonra)")
                        attempt += 1
                        logger.warning("model kotası: %.1f sn beklenip yeniden denenecek (%d/%d)",
                                       wait, attempt, c.max_retries)
                        self._sleep(wait)
                        continue
                    if response.status_code == 401:
                        raise self._key_rejected()
                    if response.status_code != 200:
                        detail = response.read().decode("utf-8", "replace")[:300]
                        raise LLMError(f"Model sağlayıcısı HTTP {response.status_code}: {detail}")
                    yield from self._read_stream(response, deadline)
                    return
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise LLMUnavailableError(f"Model sağlayıcısına bağlanılamadı ({c.base_url})") from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("Model yanıtı zaman aşımına uğradı") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Model sağlayıcısı isteği başarısız: {type(exc).__name__}") from exc

    def _read_stream(self, response: httpx.Response, deadline: float | None) -> Iterator[dict[str, Any]]:
        finish_reason, usage = None, {}
        for line in response.iter_lines():
            if deadline is not None and time.monotonic() > deadline:
                raise LLMTimeoutError("Model yanıtı zaman aşımına uğradı")
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except ValueError as exc:
                raise LLMError("Model akışında geçersiz JSON satırı") from exc
            if "error" in chunk:
                error = chunk["error"]
                message = error.get("message") if isinstance(error, dict) else error
                raise LLMError(f"Model sağlayıcısı hatası: {str(message)[:300]}")
            usage = chunk.get("usage") or (chunk.get("x_groq") or {}).get("usage") or usage
            for choice in chunk.get("choices") or []:
                finish_reason = choice.get("finish_reason") or finish_reason
                piece = (choice.get("delta") or {}).get("content")
                if piece:
                    yield {"message": {"role": "assistant", "content": piece}, "done": False}
        final = {
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": finish_reason,
            "prompt_eval_count": int(usage.get("prompt_tokens") or 0),
            "eval_count": int(usage.get("completion_tokens") or 0),
            "eval_duration": int(float(usage.get("completion_time") or 0) * 1e9),
        }
        logger.info("chat model=%s prompt_tokens=%d eval_tokens=%d finish=%s", self._config.model,
                    final["prompt_eval_count"], final["eval_count"], finish_reason)
        yield final

    def warmup(self) -> float:
        """Uzak sağlayıcıda belleğe yüklenecek model yok."""
        return 0.0

    def list_models(self) -> list[str]:
        self._require_key()
        try:
            response = self._client.get("/models")
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise LLMUnavailableError(f"Model sağlayıcısına bağlanılamadı ({self._config.base_url})") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Model sağlayıcısı isteği başarısız: {type(exc).__name__}") from exc
        if response.status_code == 401:
            raise self._key_rejected()
        if response.status_code != 200:
            raise LLMError(f"Model sağlayıcısı /models HTTP {response.status_code}: {response.text[:300]}")
        try:
            return sorted(m.get("id", "") for m in response.json().get("data", []))
        except ValueError as exc:
            raise LLMError("Model sağlayıcısı /models geçersiz JSON döndürdü") from exc

    def has_model(self) -> bool:
        return self._config.model in self.list_models()


LLMClient = OllamaClient | OpenAICompatClient


def make_llm_client(config: Config, transport: httpx.BaseTransport | None = None) -> LLMClient:
    """config.toml [llm].provider'a göre istemci."""
    if config.llm.provider == "openai_compat":
        return OpenAICompatClient(config.openai_compat, transport=transport)
    return OllamaClient(config.ollama, transport=transport)
