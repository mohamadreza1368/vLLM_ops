# Base Image
ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=180 \
    PIP_RETRIES=5

WORKDIR /app

# 1. Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        sqlite3 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# 2. Copy dependencies first for efficient Docker layer caching
COPY requirements.txt .

# 3. Install Python packages
RUN pip install --no-cache-dir --default-timeout=180 --retries=5 -r requirements.txt

# 4. Copy application source code
COPY app/ ./app/
COPY run.py .

# 5. Create persistent data directory for SQLite database and set up non-root user
RUN mkdir -p /app/data && \
    addgroup --system --gid 1000 convertor && \
    adduser --system --uid 1000 --ingroup convertor convertor && \
    (adduser convertor video 2>/dev/null || true) && \
    (getent group render >/dev/null && adduser convertor render 2>/dev/null || true) && \
    chown -R convertor:convertor /app

USER 1000

EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8080/health/live || exit 1

CMD ["python", "run.py"]
