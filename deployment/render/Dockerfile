FROM node:24-bookworm-slim AS dashboard
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
WORKDIR /app
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 AEGIS_PUBLIC_DEMO=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY deployment/render/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY fraud/ fraud/
COPY deployment/render/ deployment/render/
RUN python -m fraud.demo seed
COPY --from=dashboard /ui/dist frontend/dist
COPY reports/capacity.json reports/rolling.json reports/rolling-7d.json reports/rolling-30d.json reports/maturity.json reports/stream-load.json reports/stream-stress.json reports/
USER 1000:1000
EXPOSE 10000
CMD ["sh","-c","exec uvicorn fraud.api:app --host 0.0.0.0 --port ${PORT:-10000} --limit-concurrency 48 --no-access-log"]
