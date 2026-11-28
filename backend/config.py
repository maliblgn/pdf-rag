"""Uygulama ayarlarını config.toml dosyasından okur ve doğrular."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.toml"

LOOPBACK_HOSTS = {"127.0.0.1"}
# Konteynerde her arayüzden dinlenir; yalnızca oturum ayrımı ve sınırları olan çok kullanıcılı modda.
CONTAINER_HOST = "0.0.0.0"
OVERLAY_ENV = "RAG_CONFIG_OVERLAY"
PROVIDERS = ("ollama", "openai_compat")
SESSION_MODES = ("single", "multi")
SAMESITE_VALUES = ("lax", "none")
MIN_SECRET_CHARS = 32
RESPONSE_FORMATS = ("json_schema", "json_object")


class ConfigError(ValueError):
    """config.toml eksik, hatalı veya kurallara aykırı olduğunda."""


@dataclass(frozen=True)
class ServerConfig:
    host: str
    port: int


@dataclass(frozen=True)
class OllamaConfig:
    base_url: str
    model: str
    num_ctx: int
    num_predict: int
    num_gpu: int
    temperature: float
    presence_penalty: float
    connect_timeout_seconds: float
    request_timeout_seconds: float
    keep_alive: str


@dataclass(frozen=True)
class LLMConfig:
    provider: str


@dataclass(frozen=True)
class OpenAICompatConfig:
    base_url: str
    model: str
    # Anahtarın kendisi değil, okunacağı ortam değişkeninin adı; anahtar config'te tutulmaz.
    api_key_env: str
    response_format: str
    # Boş dize: parametre gönderilmez (modelin desteklediği değerler farklı).
    reasoning_effort: str
    reasoning_format: str
    temperature: float
    max_tokens: int
    context_tokens: int
    connect_timeout_seconds: float
    request_timeout_seconds: float
    max_retries: int
    retry_max_wait_seconds: float


@dataclass(frozen=True)
class EmbeddingConfig:
    model: str
    device: str
    batch_size: int
    local_files_only: bool


@dataclass(frozen=True)
class PathsConfig:
    data_dir: Path
    log_dir: Path
    pdf_dir: Path
    db_path: Path
    frontend_dist: Path


@dataclass(frozen=True)
class ExtractionConfig:
    x_tolerance_ratio: float
    line_tolerance: float
    min_page_chars: int
    edge_zone_ratio: float
    repeat_min_pages: int
    repeat_page_ratio: float
    repeat_position_tolerance: float
    gutter_font_ratio: float
    gutter_min_x_ratio: float
    gutter_max_x_ratio: float
    column_min_band_lines: int
    column_min_side_lines: int
    column_gutter_tolerance: float
    block_gap_ratio: float
    table_band_min_value_ratio: float
    table_band_max_left_fill: float


@dataclass(frozen=True)
class ChunkingConfig:
    max_tokens: int
    overlap_tokens: int
    model_max_tokens: int


@dataclass(frozen=True)
class SearchConfig:
    candidates_per_channel: int
    final_k: int
    rrf_k: int
    # Seçilen ve modele giden parçalarda belge ve tablo başına üst sınır (0: sınırsız).
    max_chunks_per_document: int = 0
    max_chunks_per_table: int = 0
    # Takip sorusunda birleştirilmiş sorgu sonuçlarından korunan yer sayısı; kalanlar mevcut sorudan.
    follow_up_keep_combined: int = 3


@dataclass(frozen=True)
class TablesConfig:
    min_data_rows: int
    max_label_words: int
    max_header_lines: int
    max_header_words: int
    region_gap_ratio: float
    header_gap_ratio: float
    column_tolerance_ratio: float
    context_max_chars: int


@dataclass(frozen=True)
class DocumentsConfig:
    max_upload_mb: int


@dataclass(frozen=True)
class AnswerConfig:
    tokenizer_repo: str
    system_budget: int
    history_budget: int
    sources_budget: int
    safety_margin: int
    max_history_turns: int
    header_max_tokens: int
    neighbor_context: bool
    timeout_seconds: float
    warmup_on_start: bool
    # Model `celiski` dediğinde gösterilen durum `cevaplandi` olur (cevap metni ve kaynaklar aynı).
    conflict_as_answered: bool = False


@dataclass(frozen=True)
class SessionsConfig:
    """Çok kullanıcılı (canlı) mod: anonim oturum, sınırlar ve otomatik silme.

    `single` modda (yerel, varsayılan) bu bölümdeki sınırların hiçbiri uygulanmaz.
    """
    mode: str
    secret_env: str
    cookie_name: str
    cookie_secure: bool
    cookie_samesite: str
    cookie_partitioned: bool
    trust_proxy: bool
    # X-Forwarded-For'da sağdan atlanacak girdi sayısı (0: en sağdaki, yani güvenilen proxy'nin eklediği).
    proxy_hops: int
    # Geçici tanı: X-Forwarded-For girdilerinin sayısı ve HMAC özetleri loglanır (ham IP asla).
    proxy_diagnostics: bool
    retention_hours: float
    cleanup_interval_minutes: float
    max_upload_mb: int
    max_pages: int
    max_documents: int
    max_questions_per_day: int
    max_questions_per_ip_per_day: int
    max_uploads_per_ip_per_day: int
    daily_token_budget: int
    tokens_per_minute: int
    model_queue_timeout_seconds: float

    @property
    def multi(self) -> bool:
        return self.mode == "multi"


@dataclass(frozen=True)
class LoggingConfig:
    level: str
    file_name: str
    max_bytes: int
    backup_count: int


@dataclass(frozen=True)
class Config:
    server: ServerConfig
    llm: LLMConfig
    ollama: OllamaConfig
    openai_compat: OpenAICompatConfig
    embedding: EmbeddingConfig
    paths: PathsConfig
    logging: LoggingConfig
    extraction: ExtractionConfig
    chunking: ChunkingConfig
    search: SearchConfig
    documents: DocumentsConfig
    tables: TablesConfig
    answer: AnswerConfig
    sessions: SessionsConfig
    source: Path

    @property
    def generation_limits(self) -> tuple[int, int]:
        """Etkin sağlayıcının (bağlam, en fazla cevap) token sınırları; bütçe denetimi bunlarla yapılır."""
        if self.llm.provider == "openai_compat":
            return self.openai_compat.context_tokens, self.openai_compat.max_tokens
        return self.ollama.num_ctx, self.ollama.num_predict

    @property
    def model_name(self) -> str:
        return self.openai_compat.model if self.llm.provider == "openai_compat" else self.ollama.model


def load_env_file(path: Path) -> None:
    """`.env` dosyasındaki KEY=VALUE satırlarını ortama ekler; tanımlı değişkeni ezmez.

    Değerler hiçbir yerde yazdırılmaz ya da loglanmaz.
    """
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and value and key not in os.environ:
            os.environ[key] = value


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name)
    if not isinstance(value, dict):
        raise ConfigError(f"config.toml: [{name}] bölümü eksik")
    return value


def _get(section: dict[str, Any], section_name: str, key: str, kind: type) -> Any:
    if key not in section:
        raise ConfigError(f"config.toml: [{section_name}] içinde '{key}' eksik")
    value = section[key]
    # TOML'da tam sayı olarak yazılmış süreler float alanlara kabul edilir.
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    # bool, int'in alt sınıfı olduğu için ayrıca reddedilir.
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
        raise ConfigError(
            f"config.toml: [{section_name}].{key} {kind.__name__} olmalı, "
            f"{type(value).__name__} verilmiş"
        )
    return value


def _positive(value: int | float, where: str) -> None:
    if value <= 0:
        raise ConfigError(f"config.toml: {where} pozitif olmalı")


_SCALAR_TYPES = {"int": int, "float": float, "str": str, "bool": bool}


def _build(cls: type, raw: dict[str, Any], name: str) -> Any:
    """Bölümdeki her alanı dataclass'taki tipine göre okur; sayısal alanlar pozitif olmalı."""
    section = _section(raw, name)
    values = {}
    for f in fields(cls):
        kind = _SCALAR_TYPES[str(f.type)]
        value = _get(section, name, f.name, kind)
        # Geçmiş tur sayısı ve parça sınırlarında 0 "kapalı/sınırsız" anlamına gelir.
        if kind is int and f.name.startswith(("max_history", "max_chunks_per", "proxy_hops")):
            if value < 0:
                raise ConfigError(f"config.toml: [{name}].{f.name} negatif olamaz")
        elif kind in (int, float):
            _positive(value, f"[{name}].{f.name}")
        values[f.name] = value
    return cls(**values)


def _ratio(value: float, where: str) -> None:
    if not 0 < value < 1:
        raise ConfigError(f"config.toml: {where} 0 ile 1 arasında olmalı")


def apply_overlay(raw: dict[str, Any], overlay_path: Path) -> None:
    """Canlı ayar katmanı: yalnızca config.toml'da var olan bölüm ve anahtarların değerini değiştirir.

    Yeni anahtar eklenemez; yazım hatası sessizce yok sayılmasın diye hata verilir.
    """
    if not overlay_path.is_file():
        raise ConfigError(f"Ayar katmanı bulunamadı: {overlay_path}")
    try:
        overlay = tomllib.loads(overlay_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{overlay_path.name} okunamadı: {exc}") from exc
    for name, values in overlay.items():
        section = raw.get(name)
        if not isinstance(section, dict) or not isinstance(values, dict):
            raise ConfigError(f"{overlay_path.name}: [{name}] config.toml'da yok")
        for key, value in values.items():
            if key not in section:
                raise ConfigError(f"{overlay_path.name}: [{name}].{key} config.toml'da yok")
            section[key] = value


def load_config(path: Path | str | None = None) -> Config:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise ConfigError(f"Yapılandırma dosyası bulunamadı: {config_path}")
    try:
        raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"config.toml okunamadı: {exc}") from exc

    base_dir = config_path.resolve().parent
    overlay = os.environ.get(OVERLAY_ENV, "").strip()
    if overlay:
        overlay_path = Path(overlay)
        apply_overlay(raw, overlay_path if overlay_path.is_absolute() else base_dir / overlay_path)

    s = _section(raw, "server")
    server = ServerConfig(
        host=_get(s, "server", "host", str),
        port=_get(s, "server", "port", int),
    )
    if not 1 <= server.port <= 65535:
        raise ConfigError("config.toml: [server].port 1-65535 aralığında olmalı")

    llm = LLMConfig(provider=_get(_section(raw, "llm"), "llm", "provider", str))
    if llm.provider not in PROVIDERS:
        raise ConfigError(f"config.toml: [llm].provider {' / '.join(PROVIDERS)} olmalı")

    o = _section(raw, "ollama")
    ollama = OllamaConfig(
        base_url=_get(o, "ollama", "base_url", str).rstrip("/"),
        model=_get(o, "ollama", "model", str),
        num_ctx=_get(o, "ollama", "num_ctx", int),
        num_predict=_get(o, "ollama", "num_predict", int),
        num_gpu=_get(o, "ollama", "num_gpu", int),
        temperature=_get(o, "ollama", "temperature", float),
        presence_penalty=_get(o, "ollama", "presence_penalty", float),
        connect_timeout_seconds=_get(o, "ollama", "connect_timeout_seconds", float),
        request_timeout_seconds=_get(o, "ollama", "request_timeout_seconds", float),
        keep_alive=_get(o, "ollama", "keep_alive", str),
    )
    if ollama.num_gpu < 0:
        raise ConfigError("config.toml: [ollama].num_gpu negatif olamaz")
    if not 0 <= ollama.temperature <= 2:
        raise ConfigError("config.toml: [ollama].temperature 0 ile 2 arasında olmalı")
    if not -2 <= ollama.presence_penalty <= 2:
        raise ConfigError("config.toml: [ollama].presence_penalty -2 ile 2 arasında olmalı")
    for key in ("num_ctx", "num_predict", "connect_timeout_seconds", "request_timeout_seconds"):
        _positive(getattr(ollama, key), f"[ollama].{key}")
    if ollama.num_predict >= ollama.num_ctx:
        raise ConfigError("config.toml: [ollama].num_predict, num_ctx'ten küçük olmalı")

    c = _section(raw, "openai_compat")
    openai_compat = OpenAICompatConfig(
        base_url=_get(c, "openai_compat", "base_url", str).rstrip("/"),
        model=_get(c, "openai_compat", "model", str),
        api_key_env=_get(c, "openai_compat", "api_key_env", str),
        response_format=_get(c, "openai_compat", "response_format", str),
        reasoning_effort=_get(c, "openai_compat", "reasoning_effort", str),
        reasoning_format=_get(c, "openai_compat", "reasoning_format", str),
        temperature=_get(c, "openai_compat", "temperature", float),
        max_tokens=_get(c, "openai_compat", "max_tokens", int),
        context_tokens=_get(c, "openai_compat", "context_tokens", int),
        connect_timeout_seconds=_get(c, "openai_compat", "connect_timeout_seconds", float),
        request_timeout_seconds=_get(c, "openai_compat", "request_timeout_seconds", float),
        max_retries=_get(c, "openai_compat", "max_retries", int),
        retry_max_wait_seconds=_get(c, "openai_compat", "retry_max_wait_seconds", float),
    )
    if openai_compat.response_format not in RESPONSE_FORMATS:
        raise ConfigError(f"config.toml: [openai_compat].response_format {' / '.join(RESPONSE_FORMATS)} olmalı")
    if not openai_compat.base_url.startswith("https://"):
        raise ConfigError("config.toml: [openai_compat].base_url https:// ile başlamalı")
    if not 0 <= openai_compat.temperature <= 2:
        raise ConfigError("config.toml: [openai_compat].temperature 0 ile 2 arasında olmalı")
    if openai_compat.max_retries < 0:
        raise ConfigError("config.toml: [openai_compat].max_retries negatif olamaz")
    for key in ("max_tokens", "context_tokens", "connect_timeout_seconds", "request_timeout_seconds",
                "retry_max_wait_seconds"):
        _positive(getattr(openai_compat, key), f"[openai_compat].{key}")
    if openai_compat.max_tokens >= openai_compat.context_tokens:
        raise ConfigError("config.toml: [openai_compat].max_tokens, context_tokens'tan küçük olmalı")

    e = _section(raw, "embedding")
    embedding = EmbeddingConfig(
        model=_get(e, "embedding", "model", str),
        device=_get(e, "embedding", "device", str),
        batch_size=_get(e, "embedding", "batch_size", int),
        local_files_only=_get(e, "embedding", "local_files_only", bool),
    )
    _positive(embedding.batch_size, "[embedding].batch_size")

    p = _section(raw, "paths")
    paths = PathsConfig(
        data_dir=base_dir / _get(p, "paths", "data_dir", str),
        log_dir=base_dir / _get(p, "paths", "log_dir", str),
        pdf_dir=base_dir / _get(p, "paths", "pdf_dir", str),
        db_path=base_dir / _get(p, "paths", "db_path", str),
        frontend_dist=base_dir / _get(p, "paths", "frontend_dist", str),
    )

    lg = _section(raw, "logging")
    logging_cfg = LoggingConfig(
        level=_get(lg, "logging", "level", str).upper(),
        file_name=_get(lg, "logging", "file_name", str),
        max_bytes=_get(lg, "logging", "max_bytes", int),
        backup_count=_get(lg, "logging", "backup_count", int),
    )
    if logging_cfg.level not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
        raise ConfigError("config.toml: [logging].level DEBUG/INFO/WARNING/ERROR olmalı")
    _positive(logging_cfg.max_bytes, "[logging].max_bytes")

    extraction = _build(ExtractionConfig, raw, "extraction")
    for key in ("x_tolerance_ratio", "edge_zone_ratio", "repeat_page_ratio",
                "gutter_min_x_ratio", "gutter_max_x_ratio"):
        _ratio(getattr(extraction, key), f"[extraction].{key}")
    if extraction.gutter_min_x_ratio >= extraction.gutter_max_x_ratio:
        raise ConfigError("config.toml: [extraction].gutter_min_x_ratio, gutter_max_x_ratio'dan küçük olmalı")

    chunking = _build(ChunkingConfig, raw, "chunking")
    if chunking.overlap_tokens >= chunking.max_tokens:
        raise ConfigError("config.toml: [chunking].overlap_tokens, max_tokens'tan küçük olmalı")
    if chunking.max_tokens > chunking.model_max_tokens:
        raise ConfigError("config.toml: [chunking].max_tokens, model_max_tokens'ı aşamaz")

    search = _build(SearchConfig, raw, "search")
    if search.final_k > search.candidates_per_channel:
        raise ConfigError("config.toml: [search].final_k, candidates_per_channel'dan büyük olamaz")

    documents = _build(DocumentsConfig, raw, "documents")
    tables = _build(TablesConfig, raw, "tables")

    sessions = _build(SessionsConfig, raw, "sessions")
    if sessions.mode not in SESSION_MODES:
        raise ConfigError(f"config.toml: [sessions].mode {' / '.join(SESSION_MODES)} olmalı")
    if sessions.cookie_samesite not in SAMESITE_VALUES:
        raise ConfigError(f"config.toml: [sessions].cookie_samesite {' / '.join(SAMESITE_VALUES)} olmalı")
    # Tarayıcılar Secure olmayan SameSite=None çerezini reddeder.
    if sessions.cookie_samesite == "none" and not sessions.cookie_secure:
        raise ConfigError("config.toml: [sessions].cookie_samesite = \"none\" için cookie_secure = true olmalı")
    if server.host not in LOOPBACK_HOSTS and not (server.host == CONTAINER_HOST and sessions.multi):
        raise ConfigError("config.toml: [server].host yalnızca 127.0.0.1 olabilir "
                          "(0.0.0.0 yalnızca [sessions] mode = \"multi\" ile)")

    answer = _build(AnswerConfig, raw, "answer")
    budgets = answer.system_budget + answer.history_budget + answer.sources_budget + answer.safety_margin
    for where, context, output in (("num_ctx", ollama.num_ctx, ollama.num_predict),
                                   ("context_tokens", openai_compat.context_tokens, openai_compat.max_tokens)):
        if budgets + output > context:
            raise ConfigError(
                f"config.toml: [answer] bütçeleri + en fazla cevap ({budgets + output}) {where}'i ({context}) aşıyor"
            )

    load_env_file(base_dir / ".env")

    return Config(
        server=server,
        llm=llm,
        ollama=ollama,
        openai_compat=openai_compat,
        embedding=embedding,
        paths=paths,
        logging=logging_cfg,
        extraction=extraction,
        chunking=chunking,
        search=search,
        documents=documents,
        tables=tables,
        answer=answer,
        sessions=sessions,
        source=config_path.resolve(),
    )
