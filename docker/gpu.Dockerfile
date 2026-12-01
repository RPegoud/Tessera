# GPU image: dev GPU boxes and Modal (infra/modal_app.py builds from this file).
#   docker build --platform linux/amd64 -f docker/gpu.Dockerfile -t tessera:gpu .
#
# torch 2.15 ships CUDA 13.2 wheels only => host driver must be >= 580.
# Deliberately plain Dockerfile syntax (no RUN --mount / COPY --from) so Modal's builder accepts it.
FROM nvidia/cuda:13.2.0-devel-ubuntu24.04

ARG UV_VERSION=0.13.10
ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git build-essential procps less htop \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/${UV_VERSION}/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_LINK_MODE=copy \
    UV_NO_SYNC=1 \
    UV_COMPILE_BYTECODE=1 \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/workspace \
    HF_HOME=/root/.cache/huggingface \
    TORCH_NCCL_ASYNC_ERROR_HANDLING=1

WORKDIR /workspace

# Seeded venv (has pip) so Modal can install its own client into it.
RUN uv python install 3.12 && uv venv --seed --python 3.12 /opt/venv

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project --extra cu132 --extra infra \
    && rm -rf /root/.cache/uv

# Source is not baked in: mount it (docker run -v $PWD:/workspace) or let Modal add it at run time.
