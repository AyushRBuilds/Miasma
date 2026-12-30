FROM python:3.11-slim

# OpenMP runtime required by XGBoost on Debian slim Linux
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root UID 1000 user for clean container security
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Install lean runtime dependencies first to maximize Docker layer caching
COPY --chown=appuser:appuser backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# Copy FastAPI application code and trained 70-model ensembles (India-12 + Global-122)
COPY --chown=appuser:appuser backend/__init__.py ./backend/__init__.py
COPY --chown=appuser:appuser backend/api_server.py ./backend/api_server.py
COPY --chown=appuser:appuser backend/config.py ./backend/config.py
COPY --chown=appuser:appuser backend/schemas.py ./backend/schemas.py
COPY --chown=appuser:appuser backend/services ./backend/services
COPY --chown=appuser:appuser backend/models ./backend/models
COPY --chown=appuser:appuser backend/models_global ./backend/models_global

# Copy pre-warmed CPCB snapshot (training CSVs excluded via .dockerignore) & Worli benchmark table
COPY --chown=appuser:appuser backend/data ./backend/data
COPY --chown=appuser:appuser benchmarks/plots/fair_2x2_showdown.csv ./benchmarks/plots/fair_2x2_showdown.csv

RUN chown -R appuser:appuser /app

USER appuser

# Bounded memory profile for 512 MB free containers (Render / Railway):
# keeps all 35 India models warm and streams Global-122 models through an LRU cache of 7
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=10000 \
    MODEL_LOADING_MODE=lazy \
    GLOBAL_MODEL_CACHE_SIZE=7 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

EXPOSE 10000

# Single async worker shares in-memory TTL/CPCB/LRU caches instead of duplicating model RAM
CMD ["sh", "-c", "exec python -m uvicorn backend.api_server:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --proxy-headers --forwarded-allow-ips=*"]
