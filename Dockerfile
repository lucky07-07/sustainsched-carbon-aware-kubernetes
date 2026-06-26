# Lightweight Python image for the sample carbon-aware workload.
# Optimized for low memory + CPU-only execution (no GPU in Phase 1).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install only runtime deps for the workload (keeps image small).
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir \
        flask==3.0.3 \
        prometheus-client==0.20.0 \
        requests==2.32.3

COPY app/ /app/app/
COPY scripts/ /app/scripts/

EXPOSE 8000

# Run as non-root for safer container defaults.
RUN useradd --create-home --uid 10001 appuser
USER appuser

CMD ["python", "-m", "app.workload"]
