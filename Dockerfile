FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PORT=8000
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir 'pip>=26.3.1,<27' \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home --uid 10001 omni
FROM base AS full-deps
COPY requirements-realworld.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && pip install 'torch>=2.6,<3' 'torchvision<1' --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements-realworld.txt

FROM full-deps AS full
RUN apt-get update && apt-get upgrade -y --with-new-pkgs --no-install-recommends && rm -rf /var/lib/apt/lists/*
RUN python -m pip uninstall -y datasets \
    && python -m pip install --no-cache-dir 'filelock>=4.3,<5' 'fsspec>=2026.6,<2027' 'setuptools>=84.1,<85' \
    && python -m pip check
ENV OMNI_ARTIFACT_DIR=/app/artifacts_cpu_v3 OMNI_REALWORLD_RUNS=/models/realworld_runs HF_HOME=/models/huggingface HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
COPY --chown=omni:omni omnimind ./omnimind
COPY --chown=omni:omni artifacts ./artifacts
COPY --chown=omni:omni artifacts_cpu_v3 ./artifacts_cpu_v3
COPY --chown=omni:omni artifacts_mnist28 ./artifacts_mnist28
COPY --chown=omni:omni artifacts_sequence ./artifacts_sequence
COPY --chown=omni:omni artifacts_optimization ./artifacts_optimization
COPY --chown=omni:omni artifacts_language_v4 ./artifacts_language_v4
COPY --chown=omni:omni artifacts_vision_v4 ./artifacts_vision_v4
COPY --chown=omni:omni artifacts_realworld ./artifacts_realworld
USER omni
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8000')+'/api/health',timeout=3)"
CMD ["sh","-c","exec uvicorn omnimind.realworld_app:app --host 0.0.0.0 --port ${PORT:-8000} --limit-concurrency 12 --timeout-keep-alive 5"]

# Default target for the public CPU portfolio profile.
FROM base AS basic
RUN apt-get update && apt-get upgrade -y --with-new-pkgs --no-install-recommends && rm -rf /var/lib/apt/lists/*
COPY --chown=omni:omni omnimind ./omnimind
COPY --chown=omni:omni artifacts ./artifacts
USER omni
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8000')+'/api/health',timeout=3)"
CMD ["sh","-c","exec uvicorn omnimind.app:app --host 0.0.0.0 --port ${PORT:-8000} --limit-concurrency 24 --timeout-keep-alive 5"]
