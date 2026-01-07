FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS base

# If the image is non-root, this prevents "permission denied" during apt
USER root

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential gcc \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy only dependency files first (better caching)
COPY pyproject.toml uv.lock ./

RUN uv sync --locked --no-cache --no-install-project

# Then copy the rest of your code (optional, depends on your flow)
COPY . .
ENTRYPOINT ["uv", "run", "src/ml_ops_exercises_project/train.py"]
