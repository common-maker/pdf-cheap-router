FROM python:3.11-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY eval/ ./eval/

RUN pip install --no-cache-dir -e .

ENTRYPOINT ["pdf-router"]
CMD ["--help"]
