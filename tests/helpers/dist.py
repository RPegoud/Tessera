"""Run a function on N gloo processes on CPU, with failures and hangs surfaced as test failures.

    def _worker(rank: int, world_size: int, x: torch.Tensor) -> torch.Tensor:
        ...  # default process group is already initialised
        return result            # anything torch.save can serialise

    def test_something():
        results = run_distributed(_worker, world_size=4, args=(x,))   # list indexed by rank

`_worker` must be a module-level function (it is pickled into spawned processes).
"""

from __future__ import annotations

import io
import os
import queue
import socket
import time
import traceback
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tessera.utils.seed import seed_everything


class DistributedTestError(RuntimeError):
    pass


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _dumps(obj: Any) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def _loads(b: bytes) -> Any:
    return torch.load(io.BytesIO(b), weights_only=False)


def _entry(
    rank: int,
    world_size: int,
    port: int,
    backend: str,
    timeout_s: float,
    seed: int | None,
    threads: int,
    fn: Callable[..., Any],
    args: Sequence[Any],
    kwargs: dict[str, Any],
    out_q: mp.Queue,
) -> None:
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        WORLD_SIZE=str(world_size),
        LOCAL_RANK=str(rank),
    )
    torch.set_num_threads(threads)
    try:
        dist.init_process_group(
            backend, rank=rank, world_size=world_size, timeout=timedelta(seconds=timeout_s)
        )
        if seed is not None:
            seed_everything(seed)  # same seed on every rank: identical init unless fn reseeds
        result = fn(rank, world_size, *args, **kwargs)
        out_q.put((rank, "ok", _dumps(result)))
    except BaseException:
        out_q.put((rank, "err", traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_distributed(
    fn: Callable[..., Any],
    world_size: int,
    *,
    args: Sequence[Any] = (),
    kwargs: dict[str, Any] | None = None,
    backend: str = "gloo",
    timeout_s: float = 60.0,
    seed: int | None = 0,
) -> list[Any]:
    """Spawn `world_size` processes running `fn(rank, world_size, *args, **kwargs)`.

    Returns the per-rank return values. Raises DistributedTestError with the failing rank's
    traceback if any rank raises or dies, or TimeoutError naming the ranks that never finished
    (usually a collective-order mismatch / deadlock).
    """
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    port = _free_port()
    threads = max(1, (os.cpu_count() or 1) // world_size)
    procs = [
        ctx.Process(
            target=_entry,
            daemon=True,
            args=(
                r,
                world_size,
                port,
                backend,
                timeout_s,
                seed,
                threads,
                fn,
                tuple(args),
                kwargs or {},
                out_q,
            ),
        )
        for r in range(world_size)
    ]
    for p in procs:
        p.start()

    results: dict[int, Any] = {}
    deadline = time.monotonic() + timeout_s
    try:
        while len(results) < world_size:
            try:
                rank, status, payload = out_q.get(timeout=0.2)
            except queue.Empty:
                dead = [r for r, p in enumerate(procs) if r not in results and p.exitcode is not None]
                if dead:
                    # Exited without reporting (segfault, os._exit, OOM kill). Drain in case a
                    # report raced with the exit before blaming the rank.
                    time.sleep(0.5)
                    if out_q.empty():
                        codes = {r: procs[r].exitcode for r in dead}
                        raise DistributedTestError(
                            f"rank(s) {dead} died without reporting; exit codes {codes}"
                        ) from None
                    continue
                if time.monotonic() > deadline:
                    missing = sorted(set(range(world_size)) - set(results))
                    raise TimeoutError(
                        f"ranks {missing} did not finish within {timeout_s:.0f}s "
                        f"(finished: {sorted(results)}). Likely a collective called in a different "
                        f"order / on a different group on some ranks."
                    ) from None
                continue
            if status == "err":
                raise DistributedTestError(f"rank {rank} failed:\n{payload}")
            results[rank] = _loads(payload)
    finally:
        for p in procs:
            p.join(timeout=5 if len(results) == world_size else 0.1)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
    return [results[r] for r in range(world_size)]
