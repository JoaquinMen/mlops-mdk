FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

RUN groupadd --gid 10001 appgroup && \
    useradd --uid 10001 --gid appgroup --create-home --shell /sbin/nologin appuser

WORKDIR /app

COPY services/ct_submission_service/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY services /app/services

USER appuser
EXPOSE 8080

CMD ["uvicorn", "services.ct_submission_service.main:app", "--host", "0.0.0.0", "--port", "8080"]
