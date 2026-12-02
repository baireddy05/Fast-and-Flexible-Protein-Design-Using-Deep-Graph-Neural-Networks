FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PS_CPU_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 studio
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.14.1+cpu' \
    && pip install --no-cache-dir numpy==2.4.6 scipy==1.17.1 biotite==1.6.0 fastapi==0.142.2 uvicorn==0.54.0
COPY src/ src/
COPY checkpoints/ checkpoints/
COPY data/ data/
USER studio
RUN python -c "from src.serve.app import health; assert health()['status'] == 'ok'"
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=8).close()"
CMD ["python", "-m", "uvicorn", "src.serve.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
