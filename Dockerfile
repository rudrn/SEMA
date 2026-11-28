FROM python:3.12-slim AS build

WORKDIR /app
RUN pip install --no-cache-dir uv==0.13.10
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY templates ./templates
RUN uv sync --locked --no-dev --no-editable

FROM python:3.12-slim
WORKDIR /app
RUN useradd --create-home sema && mkdir /data && chown sema:sema /data
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" DATA_DIR="/data" REPORTS_DIR="/data/reports"
USER sema
VOLUME ["/data"]
EXPOSE 8000
CMD ["uvicorn", "sema.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
