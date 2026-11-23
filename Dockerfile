FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY data ./data
RUN uv sync --frozen --no-dev
ENV PATH="/app/.venv/bin:$PATH" RAGBOT_INDEX_DIR=/app/.index
EXPOSE 8000
CMD ["sh", "-c", "ragbot ingest data/kb && uvicorn ragbot.api:app --host 0.0.0.0 --port 8000"]
