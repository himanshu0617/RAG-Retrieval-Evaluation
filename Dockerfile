# Pinned to 3.12 rather than 3.13/3.14: torch and sentence-transformers wheels
# are the constraint, and a source build of torch is not something a reader
# reproducing this repo should have to sit through.
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/app/.cache/huggingface

COPY --from=ghcr.io/astral-sh/uv:0.12.10 /uv /usr/local/bin/uv

WORKDIR /app

# Dependency layer first so source edits don't invalidate the install cache.
COPY pyproject.toml uv.lock* ./
RUN uv sync --frozen --no-install-project --no-dev \
    || uv sync --no-install-project --no-dev

COPY src/ ./src/
COPY configs/ ./configs/
COPY scripts/ ./scripts/
# pyproject declares readme = "README.md", so the project install -- which
# `uv run` performs on first use -- fails without it. Not optional.
COPY README.md ./
RUN uv sync --no-dev 2>/dev/null || true

# Bake the pinned models into the image. Downloading them on first request
# instead would make the container look hung for a minute and would put a
# one-off download cost into the first latency reading. Revisions come from
# configs/base.yaml, so the image cannot disagree with the config.
RUN uv run python scripts/prefetch_models.py

EXPOSE 8000

# Generous start period: the service loads two models and warms the retrieval
# path before reporting healthy, which is the point -- a container that reports
# healthy while still cold would hand its first caller a latency no later
# request ever sees.
HEALTHCHECK --interval=10s --timeout=5s --start-period=120s --retries=6 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=4).status==200 else 1)"

CMD ["uv", "run", "uvicorn", "src.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
