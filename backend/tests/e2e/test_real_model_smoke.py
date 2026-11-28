"""Gerçek Qwen (Ollama), e5 ve Qwen tokenizer ile tarayıcıdan bir soru: pytest -m integration"""

import pytest
from playwright.sync_api import expect

from backend.app.main import create_app
from backend.rag.embedding import Embedder
from backend.rag.qwen_tokens import QwenTokenCounter
from backend.tests.e2e.conftest import ServerThread
from backend.tests.e2e.test_ui_flows import upload_and_wait

pytestmark = pytest.mark.integration

FAILURE_STATUSES = ("model_hatasi", "sure_asimi", "baglanti", "belge_yok", "belge_okunamadi")


@pytest.fixture(scope="module")
def real_embedder(real_config):
    embedder = Embedder(real_config.embedding)
    embedder.load()
    return embedder


@pytest.fixture(scope="module")
def real_tokens(real_config):
    tokens = QwenTokenCounter(real_config.answer)
    tokens.load()
    return tokens


@pytest.fixture
def real_page(page, e2e_config, real_embedder, real_tokens):
    app = create_app(e2e_config, embedder=real_embedder, tokens=real_tokens)
    with ServerThread(app) as server:
        page.set_default_timeout(30_000)
        yield page, server.url


def test_real_model_answers_in_the_browser_with_a_source(real_page, sample_pdf):
    page, url = real_page
    upload_and_wait(page, url, sample_pdf)

    page.get_by_placeholder("Belgelere bir soru sorun").fill("Kontrol raporu ne zaman ve kime sunulur?")
    page.keyboard.press("Enter")
    answer = page.get_by_test_id("answer").last
    expect(answer).to_have_attribute("aria-busy", "false", timeout=120_000)

    status = answer.get_attribute("data-status")
    assert status not in FAILURE_STATUSES, answer.inner_text()
    if status == "cevaplandi":
        expect(answer.get_by_test_id("source-card").first).to_have_attribute("data-page", "2")
