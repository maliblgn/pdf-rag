"""Kurulum doğrulaması ve temel ölçümler: python -m backend.diagnostics

Ölçülenler: düşünmesiz cevap, soğuk açılış, ısınmış token/sn, uzun istemde
istem işleme hızı, VRAM ve GPU/CPU dağılımı, embedding yükleme ve hızı.
Sonuç ekrana yazılır ve data/logs altına JSON olarak kaydedilir.
"""

from __future__ import annotations

import json
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from typing import Any

import numpy as np

from backend.config import load_config
from backend.rag.embedding import Embedder
from backend.rag.llm import ChatResult, LLMError, OllamaClient

WARM_RUNS = 3
SHORT_PROMPT = (
    "Bir kira sözleşmesinde depozitonun ne işe yaradığını üç kısa paragrafta, "
    "sade bir Türkçeyle açıkla."
)
LONG_SOURCE_SENTENCE = (
    "Kiracı, kira bedelini her ayın ilk beş günü içinde kiraya verenin banka hesabına yatırır; "
    "gecikme halinde sözleşmede belirtilen gecikme faizi uygulanır ve bu durum yazılı olarak bildirilir. "
)
LONG_QUESTION = "Yukarıdaki metne göre kira bedeli ne zaman ödenir? Tek cümleyle cevap ver."
# Kaynak bölümü için plandaki üst sınır 2600 Qwen token; istem bu civarda tutulur.
LONG_PROMPT_TARGET_TOKENS = 2600


def nvidia_vram_used_mib() -> int | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        return int(out.strip().splitlines()[0])
    except (subprocess.SubprocessError, ValueError, IndexError):
        return None


def ollama_ps_text() -> str:
    try:
        return subprocess.run(
            ["ollama", "ps"], capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"ollama ps çalıştırılamadı: {exc}"


def chat_metrics(result: ChatResult, wall_s: float) -> dict[str, Any]:
    prompt_tps = (
        result.prompt_eval_count / (result.prompt_eval_duration_ns / 1e9)
        if result.prompt_eval_duration_ns > 0
        else None
    )
    return {
        "wall_s": round(wall_s, 2),
        "load_s": round(result.load_duration_ns / 1e9, 2),
        "prompt_tokens": result.prompt_eval_count,
        "prompt_tokens_per_s": round(prompt_tps, 1) if prompt_tps else None,
        "eval_tokens": result.eval_count,
        "eval_tokens_per_s": round(result.tokens_per_second or 0.0, 1),
        "done_reason": result.done_reason,
        "thinking_present": result.thinking is not None,
        "think_tag_in_content": "<think>" in result.content,
    }


def timed_chat(client: OllamaClient, prompt: str) -> tuple[ChatResult, float]:
    started = time.perf_counter()
    result = client.chat([{"role": "user", "content": prompt}])
    return result, time.perf_counter() - started


def measure_llm(client: OllamaClient, model: str) -> dict[str, Any]:
    report: dict[str, Any] = {"ollama_version": client.version(), "model": model}
    if not client.has_model():
        report["error"] = f"Model kurulu değil: ollama pull {model}"
        return report

    client.unload()
    time.sleep(2)
    report["vram_before_mib"] = nvidia_vram_used_mib()

    cold, cold_wall = timed_chat(client, SHORT_PROMPT)
    report["cold"] = chat_metrics(cold, cold_wall)
    report["cold"]["answer_preview"] = cold.content[:200]

    report["vram_loaded_mib"] = nvidia_vram_used_mib()
    running = [m for m in client.running_models() if m.get("name") == model or m.get("model") == model]
    if running:
        m = running[0]
        size, size_vram = int(m.get("size", 0)), int(m.get("size_vram", 0))
        report["ps"] = {
            "size_mib": round(size / 2**20),
            "size_vram_mib": round(size_vram / 2**20),
            "gpu_percent": round(100 * size_vram / size, 1) if size else None,
            "context_length": m.get("context_length"),
        }
    report["ollama_ps"] = ollama_ps_text()

    warm = [chat_metrics(*timed_chat(client, SHORT_PROMPT)) for _ in range(WARM_RUNS)]
    report["warm_runs"] = warm
    report["warm_eval_tokens_per_s_mean"] = round(
        statistics.mean(r["eval_tokens_per_s"] for r in warm), 1
    )

    # İlk denemede gerçek token sayısı ölçülüp metin hedefe göre ölçeklenir.
    probe = LONG_SOURCE_SENTENCE * 10 + "\n\n" + LONG_QUESTION
    probe_result, _ = timed_chat(client, probe)
    per_repeat = max(1, probe_result.prompt_eval_count // 10)
    repeats = max(10, LONG_PROMPT_TARGET_TOKENS // per_repeat)
    long_result, long_wall = timed_chat(client, LONG_SOURCE_SENTENCE * repeats + "\n\n" + LONG_QUESTION)
    report["long_prompt"] = chat_metrics(long_result, long_wall)
    report["long_prompt"]["answer_preview"] = long_result.content[:200]
    report["vram_after_long_mib"] = nvidia_vram_used_mib()
    return report


def measure_embedding(config) -> dict[str, Any]:
    started = time.perf_counter()
    import sentence_transformers  # noqa: F401  (torch içe aktarma süresi ayrı ölçülür)

    import_s = time.perf_counter() - started
    embedder = Embedder(config.embedding)
    embedder.load()

    query = embedder.embed_queries(["Kira sözleşmesinde depozito ne kadar?"])
    passages = embedder.embed_passages(
        [
            "Kiracı, sözleşme imzalanırken iki aylık kira tutarında depozito öder.",
            "Fotosentez, bitkilerin ışık enerjisini kimyasal enerjiye dönüştürmesidir.",
        ]
    )
    scores = passages @ query[0]

    long_passage = LONG_SOURCE_SENTENCE * 6
    batch = [long_passage] * 64
    started = time.perf_counter()
    embedder.embed_passages(batch)
    batch_s = time.perf_counter() - started

    started = time.perf_counter()
    for _ in range(10):
        embedder.embed_queries(["Kira ne zaman ödenir?"])
    query_ms = (time.perf_counter() - started) / 10 * 1000

    passage_tokens = embedder.count_tokens(long_passage, kind="passage")

    return {
        "model": config.embedding.model,
        "device": config.embedding.device,
        "local_files_only": config.embedding.local_files_only,
        "import_s": round(import_s, 2),
        "load_s": round(embedder.load_seconds or 0.0, 2),
        "dim": int(query.shape[1]),
        "norms": [round(float(n), 4) for n in np.linalg.norm(passages, axis=1)],
        "relevant_score": round(float(scores[0]), 4),
        "unrelated_score": round(float(scores[1]), 4),
        "batch_passages": len(batch),
        "passage_e5_tokens": passage_tokens,
        "passages_per_s": round(len(batch) / batch_s, 1),
        "single_query_ms": round(query_ms, 1),
    }


def main() -> int:
    config = load_config()
    report: dict[str, Any] = {"timestamp": datetime.now().isoformat(timespec="seconds")}
    exit_code = 0

    print("== Ollama / model ==", flush=True)
    try:
        with OllamaClient(config.ollama) as client:
            report["llm"] = measure_llm(client, config.ollama.model)
    except LLMError as exc:
        report["llm"] = {"error": str(exc)}
    llm = report["llm"]
    if "error" in llm:
        exit_code = 1
    elif llm["cold"]["thinking_present"] or llm["cold"]["think_tag_in_content"]:
        llm["error"] = "think:false gönderildiği halde düşünme çıktısı geldi"
        exit_code = 1
    print(json.dumps(llm, ensure_ascii=False, indent=2), flush=True)

    print("== Embedding ==", flush=True)
    report["embedding"] = measure_embedding(config)
    print(json.dumps(report["embedding"], ensure_ascii=False, indent=2), flush=True)

    config.paths.log_dir.mkdir(parents=True, exist_ok=True)
    out = config.paths.log_dir / f"diagnostics-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Rapor: {out}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
