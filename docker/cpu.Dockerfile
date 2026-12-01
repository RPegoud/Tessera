# syntax=docker/dockerfile:1.7
# CPU image: devcontainer + gloo parity tests. Works on arm64 (Apple Silicon) and x86_64.
#   docker build -f docker/cpu.Dockerfile -t tessera:cpu .
ARG UV_VERSION=0.13.10
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

FROM python:3.12-slim-bookworm

COPY --from=uv /uv /uvx /usr/local/bin/

# build-essential: torch.compile / inductor needs a C++ compiler on CPU.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git procps less htop \
    && rm -rf /var/lib/apt/lists/*

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_NO_SYNC=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/root/.cache/huggingface

WORKDIR /workspace

# Dependencies only (layer cached until pyproject/uv.lock change). The project itself is
# installed editable by the devcontainer's postCreateCommand, against the bind-mounted source.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --locked --no-install-project --extra cpu
