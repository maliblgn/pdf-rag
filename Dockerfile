# Hugging Face Spaces (Docker SDK) imajı: derlenmiş arayüz + Python çalışma ortamı.
# Spaces kuralları: uygulama 7860'ta dinler, uid 1000 kullanıcısıyla çalışır; disk kalıcı değildir.
# Gizli bilgiler imaja girmez; çalışma anında Spaces Secrets'tan gelir: GROQ_API_KEY, SESSION_SECRET.

FROM node:22-slim AS frontend
WORKDIR /src/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# İsteğe bağlı model önbelleği. Varsayılan boştur ve model aşağıda Hub'dan indirilir (Spaces).
# Ağı yavaş bir makinede yerel önbellek verilebilir:
#   docker build --build-context hfcache=<klasör, içinde hf/hub/...> --build-arg HF_BUILD_OFFLINE=1 .
FROM python:3.11-slim AS hfcache
RUN mkdir -p /hf

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/user/hf

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# torch CPU tekerleği (CUDA kütüphaneleri olmadan); test araçları imaja girmez. pip önbelleği
# imaja girmez (cache mount); yavaş ağda derleme koparsa tamamlanmış indirmeler yeniden kullanılır.
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    grep -vE '^(torch|pytest|pytest-playwright|playwright|pyee|greenlet|iniconfig|pluggy|colorama|python-slugify|text-unidecode)==' \
        requirements.txt > /tmp/runtime.txt \
    && pip install --timeout 120 --retries 10 --index-url https://download.pytorch.org/whl/cpu "torch==2.14.1" \
    && pip install --timeout 120 --retries 10 -r /tmp/runtime.txt \
    && rm /tmp/runtime.txt
# Aynı komut x86_64 ve aarch64'te çalışır; CPU dizini mimariye uygun tekerleği verir. CUDA'lı ya da
# yanlış bir torch gelirse derleme burada durur.
RUN python -c "import platform, sys, torch; print('torch', torch.__version__, platform.machine()); sys.exit(0 if torch.__version__.endswith('+cpu') else 1)"

COPY --chown=user backend/ backend/
COPY --chown=user config.toml config.canli.toml ./
COPY --chown=user --from=frontend /src/frontend/dist frontend/dist
RUN mkdir -p data && chown user:user /home/user/app data

COPY --chown=user --from=hfcache /hf /home/user/hf

USER user
# Önbellek bozulmasın diye argüman pip katmanından sonra.
ARG HF_BUILD_OFFLINE=0
# e5 embedding modeli ve Qwen tokenizer imaja gömülür; açılışta ağdan bir şey indirilmez.
RUN HF_HUB_OFFLINE=$HF_BUILD_OFFLINE python -m backend.rag.embedding \
    && HF_HUB_OFFLINE=$HF_BUILD_OFFLINE python -m backend.rag.qwen_tokens
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    RAG_CONFIG_OVERLAY=config.canli.toml

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=6s --start-period=90s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:7860/api/health', timeout=5).status == 200 else 1)"
CMD ["python", "-m", "backend.app.serve"]
