.PHONY: sync sync-gpu test test-fast lint fmt download docker-cpu docker-gpu

EXTRA ?= cpu

sync:            ## local / devcontainer env (CPU torch)
	uv sync --extra $(EXTRA)

sync-gpu:        ## GPU box with driver >= 580 (torch cu132)
	uv sync --extra cu132

test:            ## everything runnable on this machine (gpu tests auto-skip without CUDA)
	uv run --extra $(EXTRA) pytest

test-fast:
	uv run --extra $(EXTRA) pytest -m "not slow"

lint:
	uv run --extra $(EXTRA) ruff check .
	uv run --extra $(EXTRA) ruff format --check .

fmt:
	uv run --extra $(EXTRA) ruff check --fix .
	uv run --extra $(EXTRA) ruff format .

download:        ## Qwen3-0.6B-Base into the local HF cache
	uv run --extra $(EXTRA) python infra/download_checkpoint.py

docker-cpu:
	docker build -f docker/cpu.Dockerfile -t tessera:cpu .

docker-gpu:
	docker build --platform linux/amd64 -f docker/gpu.Dockerfile -t tessera:gpu .
