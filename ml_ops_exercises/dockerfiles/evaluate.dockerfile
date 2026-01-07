FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential gcc \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-cache --no-install-project

COPY . .

# Default command when running the container:
# NOTE: replace <project-name> with your actual package folder name
ENTRYPOINT ["uv", "run", "src/ml_ops_exercises_project/evaluate.py"]
