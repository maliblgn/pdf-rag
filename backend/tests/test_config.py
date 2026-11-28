import pytest

from backend.config import ConfigError, load_config


def test_project_config_loads_with_plan_values(real_config):
    assert real_config.server.host == "127.0.0.1"
    assert real_config.ollama.model == "qwen3.5:4b-q4_K_M"
    assert real_config.ollama.num_ctx == 4096
    assert real_config.ollama.num_predict == 700
    assert real_config.ollama.num_gpu == 30
    assert real_config.embedding.model == "intfloat/multilingual-e5-small"
    assert real_config.embedding.device == "cpu"


def test_relative_paths_resolve_against_config_dir(tmp_path, config):
    assert config.paths.data_dir == tmp_path / "data"
    assert config.paths.log_dir == tmp_path / "data" / "logs"


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="bulunamadı"):
        load_config(tmp_path / "yok.toml")


def test_missing_key_is_reported(write_config):
    path = write_config({"num_ctx = 4096\n": ""})
    with pytest.raises(ConfigError, match=r"\[ollama\] içinde 'num_ctx' eksik"):
        load_config(path)


def test_missing_section_is_reported(write_config):
    path = write_config({"[embedding]": "[embedding_eski]"})
    with pytest.raises(ConfigError, match=r"\[embedding\] bölümü eksik"):
        load_config(path)


def test_wrong_type_is_reported(write_config):
    path = write_config({"num_ctx = 4096": 'num_ctx = "4096"'})
    with pytest.raises(ConfigError, match="int olmalı"):
        load_config(path)


def test_bool_is_not_accepted_as_int(write_config):
    path = write_config({"port = 8765": "port = true"})
    with pytest.raises(ConfigError, match="int olmalı"):
        load_config(path)


def test_integer_timeout_is_accepted_as_float(config):
    assert isinstance(config.ollama.request_timeout_seconds, float)


def test_non_loopback_host_is_rejected(write_config):
    path = write_config({'host = "127.0.0.1"': 'host = "0.0.0.0"'})
    with pytest.raises(ConfigError, match="yalnızca 127.0.0.1"):
        load_config(path)


def test_num_predict_must_fit_in_context(write_config):
    path = write_config({"num_predict = 700": "num_predict = 5000"})
    with pytest.raises(ConfigError, match="num_predict"):
        load_config(path)


def test_invalid_toml_is_reported(write_config):
    path = write_config({"[server]": "[server"})
    with pytest.raises(ConfigError, match="okunamadı"):
        load_config(path)


def test_sampling_options_are_validated(write_config, real_config):
    assert (real_config.ollama.temperature, real_config.ollama.presence_penalty) == (0.0, 0.0)
    with pytest.raises(ConfigError, match="temperature"):
        load_config(write_config({"temperature = 0.0": "temperature = 3.0"}))


def test_answer_budgets_must_fit_context(write_config, real_config):
    a = real_config.answer
    assert (a.system_budget, a.sources_budget) == (450, 2550)
    assert a.system_budget + a.history_budget + a.sources_budget + real_config.ollama.num_predict + a.safety_margin == 4096
    with pytest.raises(ConfigError, match="num_ctx"):
        load_config(write_config({"sources_budget = 2550": "sources_budget = 2600"}))


def test_negative_num_gpu_is_rejected(write_config):
    path = write_config({"num_gpu = 30": "num_gpu = -1"})
    with pytest.raises(ConfigError, match="num_gpu"):
        load_config(path)


def test_default_provider_is_ollama(real_config):
    assert real_config.llm.provider == "ollama"
    assert real_config.generation_limits == (4096, 700)
    assert real_config.model_name == real_config.ollama.model


def test_unknown_provider_is_rejected(write_config):
    with pytest.raises(ConfigError, match="provider"):
        load_config(write_config({'provider = "ollama"': 'provider = "openai"'}))


def test_openai_compat_limits_are_used_when_selected(write_config):
    config = load_config(write_config({'provider = "ollama"': 'provider = "openai_compat"'}))
    c = config.openai_compat
    assert config.generation_limits == (c.context_tokens, c.max_tokens) == (4096, 700)
    assert config.model_name == c.model
    assert c.api_key_env == "GROQ_API_KEY"
    assert c.temperature == 0.0 and c.response_format == "json_object"


def test_openai_compat_budget_must_fit_context(write_config):
    with pytest.raises(ConfigError, match="context_tokens"):
        load_config(write_config({"context_tokens = 4096": "context_tokens = 4000"}))


def test_openai_compat_response_format_is_validated(write_config):
    with pytest.raises(ConfigError, match="response_format"):
        load_config(write_config({'response_format = "json_object"': 'response_format = "text"'}))


def test_openai_compat_requires_https(write_config):
    with pytest.raises(ConfigError, match="https"):
        load_config(write_config({'"https://api.groq.com/openai/v1"': '"http://api.groq.com/openai/v1"'}))


def test_env_file_sets_missing_variables_without_overriding(tmp_path, monkeypatch):
    from backend.config import load_env_file

    monkeypatch.setenv("RAG_TEST_EXISTING", "ortam")
    monkeypatch.delenv("RAG_TEST_NEW", raising=False)
    monkeypatch.delenv("RAG_TEST_EMPTY", raising=False)
    env = tmp_path / ".env"
    env.write_text("# yorum\nRAG_TEST_EXISTING=dosya\nRAG_TEST_NEW=\"degerim\"\nRAG_TEST_EMPTY=\n", encoding="utf-8")
    load_env_file(env)
    import os

    assert os.environ["RAG_TEST_EXISTING"] == "ortam"
    assert os.environ["RAG_TEST_NEW"] == "degerim"
    assert "RAG_TEST_EMPTY" not in os.environ
    monkeypatch.delenv("RAG_TEST_NEW")


def test_live_overlay_changes_only_listed_values(monkeypatch, real_config):
    from backend.config import PROJECT_ROOT

    monkeypatch.setenv("RAG_CONFIG_OVERLAY", "config.canli.toml")
    live = load_config()
    assert (live.server.host, live.server.port) == ("0.0.0.0", 7860)
    assert live.llm.provider == "openai_compat" and live.model_name == "qwen/qwen3.8-27b"
    s = live.sessions
    assert (s.mode, s.cookie_secure, s.cookie_samesite, s.cookie_partitioned, s.trust_proxy) == \
        ("multi", True, "lax", False, True)
    assert s.proxy_diagnostics is False and s.proxy_hops == 0
    assert live.answer == real_config.answer and live.search == real_config.search
    assert live.paths.data_dir == PROJECT_ROOT / "data"


def test_without_overlay_local_defaults_stay(monkeypatch, real_config):
    monkeypatch.delenv("RAG_CONFIG_OVERLAY", raising=False)
    config = load_config()
    assert config.server.host == "127.0.0.1" and config.sessions.mode == "single"
    assert config.llm.provider == "ollama" and config.sessions.proxy_diagnostics is False


@pytest.mark.parametrize("text, match", [
    ("[yok]\na = 1\n", r"\[yok\]"),
    ("[sessions]\nmod = \"multi\"\n", r"\[sessions\]\.mod"),
])
def test_overlay_rejects_unknown_sections_and_keys(write_config, tmp_path, monkeypatch, text, match):
    path = write_config()
    (tmp_path / "katman.toml").write_text(text, encoding="utf-8")
    monkeypatch.setenv("RAG_CONFIG_OVERLAY", "katman.toml")
    with pytest.raises(ConfigError, match=match):
        load_config(path)


def test_container_host_needs_multi_user_mode(write_config):
    with pytest.raises(ConfigError, match="0.0.0.0 yalnızca"):
        load_config(write_config({'host = "127.0.0.1"': 'host = "0.0.0.0"'}))
    config = load_config(write_config({'host = "127.0.0.1"': 'host = "0.0.0.0"', 'mode = "single"': 'mode = "multi"'}))
    assert config.server.host == "0.0.0.0"
    with pytest.raises(ConfigError, match="proxy_hops"):
        load_config(write_config({"proxy_hops = 0": "proxy_hops = -1"}))
