"""Run a command (usually torchrun) on Modal GPUs. Every run has a hard wall-clock cap.

GPU type, count and the cap are read from env vars because Modal fixes them when the module is
imported:

    TESSERA_GPU=H100 TESSERA_N_GPUS=8 TESSERA_MAX_MINUTES=20 \
    uv run --extra cpu --extra infra modal run infra/modal_app.py::run \
        --cmd "torchrun --nproc-per-node 8 -m tessera.bench.dp" \
        --tag dp-bucketed --plan "measure step time vs bucket size; expect ~X ms (docs/predictions/dp.md)"

    # one-off: fill the HF cache volume with the checkpoint
    uv run --extra cpu --extra infra modal run infra/modal_app.py::download

Outputs: write under $TESSERA_RUN_DIR (= /runs/<tag>-<timestamp>); fetch with
    modal volume get tessera-runs <tag>-<timestamp> runs/
A row is appended to docs/compute_log.md after each run (actual wall-clock, GPU-hours).
"""

from __future__ import annotations

import os
import shlex
import subprocess
import time
from datetime import datetime
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
GPU = os.environ.get("TESSERA_GPU", "H100")
N_GPUS = int(os.environ.get("TESSERA_N_GPUS", "1"))
MAX_MINUTES = int(os.environ.get("TESSERA_MAX_MINUTES", "15"))
CHECKPOINT = "Qwen/Qwen3-0.6B-Base"

image = modal.Image.from_dockerfile(REPO / "docker" / "gpu.Dockerfile", context_dir=REPO).add_local_dir(
    REPO,
    remote_path="/workspace",
    ignore=[
        ".git",
        ".venv",
        "**/__pycache__",
        "runs",
        "checkpoints",
        "wandb",
        ".pytest_cache",
        ".ruff_cache",
        "docs/writeups",
    ],
)

hf_cache = modal.Volume.from_name("tessera-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("tessera-runs", create_if_missing=True)

app = modal.App("tessera", image=image)


@app.function(
    gpu=f"{GPU}:{N_GPUS}" if N_GPUS > 1 else GPU,
    timeout=MAX_MINUTES * 60,  # Modal kills the container at the cap, whatever the job does
    volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs},
    secrets=[modal.Secret.from_dotenv(REPO)] if (REPO / ".env").exists() else [],
)
def remote_run(cmd: str, run_name: str) -> dict:
    run_dir = Path("/runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TESSERA_RUN_DIR": str(run_dir)}
    subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], check=False
    )
    t0 = time.time()
    # Second guard: stop the job a minute before Modal's cap so volumes still get committed.
    budget = max(60, MAX_MINUTES * 60 - 60)
    try:
        proc = subprocess.run(shlex.split(cmd), cwd="/workspace", env=env, timeout=budget, check=False)
        code = proc.returncode
    except subprocess.TimeoutExpired:
        print(f"!! job exceeded {budget}s and was killed")
        code = -1
    elapsed = time.time() - t0
    runs.commit()
    return {"returncode": code, "elapsed_s": elapsed}


@app.function(volumes={"/root/.cache/huggingface": hf_cache}, timeout=30 * 60)
def remote_download() -> str:
    from huggingface_hub import snapshot_download

    path = snapshot_download(CHECKPOINT)
    hf_cache.commit()
    return path


def _append_compute_log(tag: str, run_name: str, elapsed_s: float, returncode: int, plan: str) -> None:
    log = REPO / "docs" / "compute_log.md"
    gpu_hours = N_GPUS * elapsed_s / 3600
    row = (
        f"| {datetime.now():%Y-%m-%d} | modal | {N_GPUS}x {GPU} | {tag} | {elapsed_s / 60:.1f} | "
        f"{gpu_hours:.2f} |  | rc={returncode}; run={run_name}; plan: {plan} |\n"
    )
    with log.open("a") as f:
        f.write(row)


@app.local_entrypoint()
def run(cmd: str, tag: str, plan: str = "", yes: bool = False) -> None:
    on_h100 = GPU.upper().startswith("H100")
    if on_h100 and len(plan.strip()) < 20:
        raise SystemExit("H100 runs need --plan: what is measured, expected numbers, max wall-clock.")
    print(
        f"GPU: {N_GPUS}x {GPU}   cap: {MAX_MINUTES} min   "
        f"worst case: {N_GPUS * MAX_MINUTES / 60:.2f} GPU-hours"
    )
    print(f"cmd: {cmd}")
    if plan:
        print(f"plan: {plan}")
    if not yes and input("launch? [y/N] ").strip().lower() != "y":
        raise SystemExit("aborted")
    run_name = f"{tag}-{datetime.now():%Y%m%d-%H%M%S}"
    out = remote_run.remote(cmd, run_name)
    print(
        f"returncode={out['returncode']} elapsed={out['elapsed_s'] / 60:.1f} min  "
        f"outputs: modal volume get tessera-runs {run_name} runs/"
    )
    _append_compute_log(tag, run_name, out["elapsed_s"], out["returncode"], plan)


@app.local_entrypoint()
def download() -> None:
    print(remote_download.remote())
