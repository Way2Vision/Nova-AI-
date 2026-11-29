FROM node:22-bookworm-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NODE_ENV=production \
    NOVA_ENV=production

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-venv \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/nova-venv
ENV PATH="/opt/nova-venv/bin:$PATH"

# Install the CPU PyTorch build for the Render web service. Large model training
# should run on a separate GPU host and persist checkpoints to shared storage.
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
      --extra-index-url https://pypi.org/simple "torch>=2.3.0" && \
    pip install --no-cache-dir numpy pyyaml pydantic

COPY nova_ai/pyproject.toml nova_ai/README.md /app/nova_ai/
COPY nova_ai/src /app/nova_ai/src
RUN pip install --no-cache-dir -e /app/nova_ai --no-deps

COPY package.json /app/
# NODE_ENV is production, so explicitly include build-time dev dependencies.
RUN npm install --include=dev

COPY . /app/
RUN npm run build && npm prune --omit=dev

EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT:-3000}/api/health" || exit 1

CMD ["node", "server.ts"]
