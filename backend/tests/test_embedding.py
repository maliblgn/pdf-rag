import dataclasses
import json
import subprocess
import sys

import numpy as np
import pytest

from backend.config import PROJECT_ROOT
from backend.rag.embedding import Embedder, EmbeddingModelMissingError


class FakeTokenizer:
    """Boşlukla ayırır; [CLS] ve [SEP] için 2 token ekler."""

    def __init__(self):
        self.calls = []

    def __call__(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return {"input_ids": [0] + [1] * len(text.split()) + [2]}


class FakeEncoder:
    def __init__(self):
        self.calls = []
        self.tokenizer = FakeTokenizer()

    def encode(self, inputs, **kwargs):
        self.calls.append((list(inputs), kwargs))
        return np.ones((len(inputs), 4), dtype=np.float64)


def test_project_config_loads_embedding_from_local_cache_only(real_config):
    assert real_config.embedding.local_files_only is True


def test_queries_get_query_prefix_and_normalization(config):
    fake = FakeEncoder()
    vectors = Embedder(config.embedding, model=fake).embed_queries(["Kira ne kadar?"])

    inputs, kwargs = fake.calls[0]
    assert inputs == ["query: Kira ne kadar?"]
    assert kwargs["normalize_embeddings"] is True
    assert kwargs["batch_size"] == config.embedding.batch_size
    assert vectors.dtype == np.float32


def test_passages_get_passage_prefix(config):
    fake = FakeEncoder()
    Embedder(config.embedding, model=fake).embed_passages(["Birinci", "İkinci"])
    assert fake.calls[0][0] == ["passage: Birinci", "passage: İkinci"]


def test_count_tokens_includes_prefix_and_special_tokens_without_truncation(config):
    fake = FakeEncoder()
    embedder = Embedder(config.embedding, model=fake)

    # "passage:" + 3 kelime + [CLS] + [SEP]
    assert embedder.count_tokens("bir iki üç") == 6
    assert embedder.count_tokens("bir iki üç", kind="query") == 6

    texts = [text for text, _ in fake.tokenizer.calls]
    assert texts == ["passage: bir iki üç", "query: bir iki üç"]
    kwargs = fake.tokenizer.calls[0][1]
    assert kwargs["truncation"] is False
    assert kwargs["add_special_tokens"] is True


@pytest.mark.integration
def test_real_model_returns_normalized_vectors_and_ranks_relevant_passage(real_config):
    embedder = Embedder(real_config.embedding)
    query = embedder.embed_queries(["Kira sözleşmesinde depozito ne kadar?"])
    passages = embedder.embed_passages(
        [
            "Kiracı, sözleşme imzalanırken iki aylık kira tutarında depozito öder.",
            "Fotosentez, bitkilerin ışık enerjisini kimyasal enerjiye dönüştürmesidir.",
        ]
    )

    assert query.shape == (1, 384)
    assert passages.shape == (2, 384)
    assert np.allclose(np.linalg.norm(passages, axis=1), 1.0, atol=1e-4)
    scores = passages @ query[0]
    assert scores[0] > scores[1]


@pytest.mark.integration
def test_real_count_tokens_exceeds_model_limit_without_truncation(real_config):
    embedder = Embedder(real_config.embedding)
    short = embedder.count_tokens("Kira bedeli")
    long = embedder.count_tokens("Kira bedeli her ay ödenir. " * 200)

    assert 3 < short < 10
    assert long > 512


@pytest.mark.integration
def test_missing_model_reports_download_command(real_config):
    cfg = dataclasses.replace(real_config.embedding, model="yerel-pdf-rag/olmayan-model")
    with pytest.raises(EmbeddingModelMissingError, match="backend.rag.embedding"):
        Embedder(cfg).load()


OFFLINE_SCRIPT = """
import json, logging, warnings
logging.basicConfig(level=logging.WARNING)
from backend.config import load_config
from backend.rag.embedding import Embedder
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    e = Embedder(load_config().embedding)
    v = e.embed_queries(["Kira ne zaman ödenir?"])
print(json.dumps({"dim": int(v.shape[1]), "warnings": [str(w.message) for w in caught]}))
"""


@pytest.mark.integration
def test_model_loads_with_hub_unreachable():
    # Hub adresi kapalı bir porta yönlendirilir; çevrimdışı yükleme ağa gitmemeli.
    env = {
        **__import__("os").environ,
        "HF_ENDPOINT": "http://127.0.0.1:9",
        "PYTHONIOENCODING": "utf-8",
    }
    env.pop("HF_HUB_OFFLINE", None)
    proc = subprocess.run(
        [sys.executable, "-c", OFFLINE_SCRIPT],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["dim"] == 384
    assert "unauthenticated" not in proc.stderr
    assert "127.0.0.1:9" not in proc.stderr
