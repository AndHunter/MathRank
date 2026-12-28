FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app \
    MATHRANK_CONFIG=/app/configs/production.yaml

WORKDIR /app

COPY requirements-serving.lock /app/requirements-serving.lock
RUN python -m pip install --no-cache-dir -r requirements-serving.lock \
    && useradd --create-home --uid 10001 mathrank \
    && mkdir -p /app/data/serving_indices \
    && chown -R mathrank:mathrank /app

COPY --chown=mathrank:mathrank src/ /app/src/
COPY --chown=mathrank:mathrank scripts/build_index.py /app/scripts/build_index.py
COPY --chown=mathrank:mathrank configs/production.yaml /app/configs/production.yaml
COPY --chown=mathrank:mathrank data/demo/ /app/data/demo/

USER mathrank
EXPOSE 8000
HEALTHCHECK --interval=20s --timeout=3s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=2)" || exit 1
CMD ["sh", "-c", "python scripts/build_index.py && exec uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 1 --no-access-log"]
