# syntax=docker/dockerfile:1
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AIP_HTTP_PORT=8080 \
    AIP_HEALTH_ROUTE=/health \
    AIP_PREDICT_ROUTE=/predict

RUN groupadd -r appgroup && useradd -r -g appgroup -d /app appuser

COPY templates/images/serving/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY templates/images/serving/app/ ./app/
RUN chown -R appuser:appgroup /app

USER appuser
EXPOSE 8080

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${AIP_HTTP_PORT:-8080}"]
