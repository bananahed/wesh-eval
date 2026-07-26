# wesh-eval server image (spec 04 §5.1).
# Local-first: single container, server + bundled UI + a persistent SQLite volume.
# No ClickHouse/Redis/MinIO — the deliberate contrast with heavier self-host stacks.
FROM python:3.11-slim

WORKDIR /app

# Install the package with the [serve] extra (FastAPI + uvicorn + bundled UI).
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serve]"

# SQLite database lives on a mounted volume so traces persist across restarts.
ENV WESH_EVAL_DB_PATH=/data/wesh.db
VOLUME ["/data"]

EXPOSE 7000

# Bind to 0.0.0.0 inside the container; the security guard requires
# WESH_EVAL_ALLOW_REMOTE=true + WESH_EVAL_TOKEN (set via compose/env).
CMD ["wesh-eval", "serve", "--host", "0.0.0.0", "--port", "7000"]
