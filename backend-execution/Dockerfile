FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EVIDENCE_DIR=/data/evidence \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

WORKDIR /app

# Install system dependencies + unzip for Playwright browser archive extraction
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates gnupg tar gzip unzip \
    && rm -rf /var/lib/apt/lists/*

# Install k6 CLI binary cleanly (pinned release, IPv4-forced curl with retries)
ARG K6_VERSION=0.54.0
RUN ARCH=$(dpkg --print-architecture) && \
    if [ "$ARCH" = "amd64" ]; then K6_ARCH="amd64"; else K6_ARCH="arm64"; fi && \
    curl -4 -fsSL --retry 5 "https://github.com/grafana/k6/releases/download/v${K6_VERSION}/k6-v${K6_VERSION}-linux-${K6_ARCH}.tar.gz" -o /tmp/k6.tar.gz && \
    tar -xzf /tmp/k6.tar.gz -C /tmp && \
    mv "/tmp/k6-v${K6_VERSION}-linux-${K6_ARCH}/k6" /usr/local/bin/k6 && \
    rm -rf /tmp/k6*

COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

# Install OS shared libraries needed by Chromium, Firefox, and WebKit
RUN playwright install-deps chromium firefox webkit && rm -rf /var/lib/apt/lists/*

# Download Playwright browsers cleanly over IPv4 curl (avoids Node.js CDN/IPv6 timeouts)
COPY scripts/install_playwright_browsers.py /tmp/install_playwright_browsers.py
RUN python /tmp/install_playwright_browsers.py && \
    rm -f /tmp/install_playwright_browsers.py && \
    playwright install chromium firefox webkit && \
    chmod -R a+rX /ms-playwright

COPY . /app

RUN mkdir -p /data/evidence /data/db && \
    useradd --create-home --shell /bin/bash perigee && \
    chown -R perigee:perigee /app /data

USER perigee

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD curl -fsS http://127.0.0.1:8000/health/live || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
