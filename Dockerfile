FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.3 /uv /bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first: they change less often than the code, so this layer stays cached.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY README.md config.toml ./
COPY src ./src
COPY data ./data
RUN uv sync --locked --no-dev --no-editable

RUN useradd --no-create-home app
USER app

EXPOSE 8100
# Indexing skips files that are already stored, so a restart is quick.
CMD ["sh", "-c", "tender ingest && exec tender serve --host 0.0.0.0"]
