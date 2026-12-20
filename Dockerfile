FROM node:22-alpine AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim AS app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2
WORKDIR /app
# Exact versions, checked against their hashes, so that every build installs the same code.
COPY requirements.lock ./
RUN pip install --no-cache-dir --require-hashes -r requirements.lock
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps . \
 && python -m pip uninstall -y setuptools pip wheel  # build tools, not needed to run
COPY results ./results
COPY experiments ./experiments
COPY --from=ui /ui/dist ./frontend/dist
RUN useradd --uid 10001 adie && mkdir var && chown adie var
USER adie
VOLUME /app/var
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/ready', timeout=2)"
CMD ["adie", "serve", "--host", "0.0.0.0"]
