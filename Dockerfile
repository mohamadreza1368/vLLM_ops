# Base Image from internal DockerHub mirror
ARG BASE_IMAGE=dockerhub.ime.co.ir/python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=180 \
    PIP_RETRIES=5

WORKDIR /app

# Internal Debian & PyPI mirror build arguments
ARG DEBIAN_MIRROR="https://linux.repo.ime.co.ir/repository/debian"
ARG PIP_INDEX_URL="https://pypi.repo.ime.co.ir/repository/pypi-group/simple/"
ARG PIP_TRUSTED_HOST="pypi.repo.ime.co.ir"

# 1. Configure APT to use internal Debian repository mirror and bypass SSL checks for internal CA
RUN set -ex; \
    echo 'Acquire::https::Verify-Peer "false";' > /etc/apt/apt.conf.d/99insecure; \
    echo 'Acquire::https::Verify-Host "false";' >> /etc/apt/apt.conf.d/99insecure; \
    if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
        sed -i "s|https://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
        sed -i "s|http://security.debian.org/debian-security|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
        sed -i "s|https://security.debian.org/debian-security|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    fi; \
    if [ -f /etc/apt/sources.list ]; then \
        sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list; \
        sed -i "s|https://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list; \
        sed -i "s|http://security.debian.org/debian-security|${DEBIAN_MIRROR}|g" /etc/apt/sources.list; \
        sed -i "s|https://security.debian.org/debian-security|${DEBIAN_MIRROR}|g" /etc/apt/sources.list; \
    fi; \
    apt-get update && apt-get install -y --no-install-recommends \
        curl \
        sqlite3 \
        ca-certificates \
        && rm -rf /var/lib/apt/lists/*

# 2. Copy dependencies first for efficient Docker layer caching
COPY requirements.txt .

# 3. Install Python packages (supporting internal PyPI mirror if configured)
RUN if [ -n "$PIP_INDEX_URL" ]; then \
        pip install --no-cache-dir --default-timeout=180 --retries=5 --index-url "$PIP_INDEX_URL" --trusted-host "$PIP_TRUSTED_HOST" -r requirements.txt; \
    else \
        pip install --no-cache-dir --default-timeout=180 --retries=5 -r requirements.txt; \
    fi

# 4. Copy application source code
COPY app/ ./app/
COPY run.py .

# 5. Create persistent data directory for SQLite database and set up non-root user
RUN mkdir -p /app/data && \
    addgroup --system --gid 1000 convertot && \
    adduser --system --uid 1000 --ingroup convertot convertot && \
    (adduser convertot video 2>/dev/null || true) && \
    (getent group render >/dev/null && adduser convertot render 2>/dev/null || true) && \
    chown -R convertot:convertot /app

USER 1000

EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8080/health/live || exit 1

CMD ["python", "run.py"]
