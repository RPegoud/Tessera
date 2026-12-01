# Tessera

GRPO post-training from scratch: hand-written DP → ZeRO-1/2/3 trainer, tensor-parallel rollout engine,
trainer → rollout weight sync, fused Triton / CuTe DSL kernels. See `CLAUDE.md` for the plan.

## Setup

torch comes from exactly one extra: `cpu` (Mac, devcontainer, gloo parity tests) or `cu132` (GPU boxes;
torch 2.15 only ships CUDA 13.2 wheels, so the **host driver must be >= 580**).

```bash
uv sync --extra cpu          # local, Apple Silicon or x86 Linux
uv sync --extra cu132        # GPU box
make test                    # pytest; gpu-marked tests auto-skip without CUDA
make download                # Qwen/Qwen3-0.6B-Base into ~/.cache/huggingface
```

`uv run` needs the same `--extra` you synced with (otherwise it re-syncs without torch). The Makefile
handles it: `make test EXTRA=cu132`.

**Devcontainer** (CPU, Linux, matches CI-style gloo runs): "Reopen in Container" in VS Code / Cursor.
Uses `docker/cpu.Dockerfile`, venv at `/opt/venv`, host HF cache mounted, `--shm-size=8g` for
multiprocess tests. Give Docker Desktop ≥ 8 GB RAM: HF parity holds two fp32 copies of the 0.6B model.

**GPU image**: `docker/gpu.Dockerfile` (CUDA 13.2 devel, torch cu132, CuTe DSL, Modal). Source is mounted,
not baked: `docker run --gpus all --shm-size=16g -v $PWD:/workspace tessera:gpu pytest -m gpu`.

## Modal

```bash
uv sync --extra cpu --extra infra && uv run --extra cpu --extra infra modal setup
uv run --extra cpu --extra infra modal run infra/modal_app.py::download          # fill HF cache volume
TESSERA_GPU=H100 TESSERA_N_GPUS=8 TESSERA_MAX_MINUTES=20 \
  uv run --extra cpu --extra infra modal run infra/modal_app.py::run \
  --cmd "torchrun --nproc-per-node 8 -m <module>" --tag <name> --plan "<what, expected numbers, max time>"
```

Every run has a hard timeout. H100 runs refuse to start without `--plan`. Each run appends a row to
`docs/compute_log.md`; outputs go to the `tessera-runs` volume under `$TESSERA_RUN_DIR`.

## Layout

```
tessera/model/      plain model + HF loading (no distributed code)
tessera/parallel/   DP, ZeRO, TP layers, process groups, weight sync
tessera/kernels/    Triton + CuTe DSL kernels, each with a reference impl
tessera/rl/         GRPO, rollout loop, policy-lag experiment
tessera/utils/      seed, logging/metrics, config, torchrun init, profiler export, timing
tests/helpers/      run_distributed (N gloo procs), assert_close / assert_state_dicts_close
infra/              Modal launcher, checkpoint download, configs
toys/pp/            pipeline-parallel side track
docs/               predictions/, writeups/, compute_log.md
```

The packages live under `tessera/` instead of at the top level: a top-level `kernels/` would shadow
the HF `kernels` package that `transformers` probes for.
