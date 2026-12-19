FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /usr/local/bin/uv

WORKDIR /app

RUN git init
RUN git config user.email "ci@local" && git config user.name "CI"

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src/ ./src/
COPY .dvc/ ./.dvc/
COPY dvc.yaml dvc.lock params.yaml ./
COPY docker/entrypoint.sh /entrypoint.sh
COPY docker/entrypoint-k8s.sh /entrypoint-k8s.sh

RUN chmod +x /entrypoint.sh /entrypoint-k8s.sh

# for local runs
CMD ["/entrypoint.sh"]