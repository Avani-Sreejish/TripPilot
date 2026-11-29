FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080 \
    CHROMA_DIR=/tmp/chroma METRICS_LOG=/tmp/requests.jsonl

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data/visa_docs ./data/visa_docs
COPY ingest.py .

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

# The vector store is built on startup (AUTO_INGEST=true) with the service account's Vertex AI credentials.
CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1
