"""torch.profiler → Perfetto traces, plus wall-clock timing for timing-derived rooflines.

    with step_profiler("runs/dp_trace", enabled=args.profile) as prof:
        for step in range(n_steps):
            train_step()
            prof.step()

Each rank writes `<out_dir>/rank{r}_step{n}.pt.trace.json.gz`; open them at https://ui.perfetto.dev
(drag several ranks' files in at once to see them side by side).
"""

from __future__ import annotations

import contextlib
import statistics
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from torch.profiler import ProfilerActivity, profile, record_function, schedule

__all__ = ["BenchResult", "benchmark", "record_function", "step_profiler"]


class _NullProfiler:
    def step(self) -> None:
        pass


@contextlib.contextmanager
def step_profiler(
    out_dir: str | Path,
    *,
    enabled: bool = True,
    wait: int = 1,
    warmup: int = 2,
    active: int = 3,
    repeat: int = 1,
    record_shapes: bool = True,
    with_stack: bool = False,
    profile_memory: bool = False,
) -> Iterator[profile | _NullProfiler]:
    """Profile `active` steps after `wait + warmup` steps. Call `.step()` once per training step.

    With enabled=False yields a no-op object, so the training loop code is identical either way.
    """
    if not enabled:
        yield _NullProfiler()
        return

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rank = dist.get_rank() if dist.is_initialized() else 0

    def on_ready(p: profile) -> None:
        p.export_chrome_trace(str(out / f"rank{rank}_step{p.step_num}.pt.trace.json.gz"))

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    with profile(
        activities=activities,
        schedule=schedule(wait=wait, warmup=warmup, active=active, repeat=repeat),
        on_trace_ready=on_ready,
        record_shapes=record_shapes,
        with_stack=with_stack,
        profile_memory=profile_memory,
    ) as p:
        yield p


@dataclass
class BenchResult:
    median_ms: float
    min_ms: float
    max_ms: float
    times_ms: list[float]

    def tflops(self, flops: float) -> float:
        return flops / (self.median_ms * 1e-3) / 1e12

    def gbps(self, bytes_moved: float) -> float:
        return bytes_moved / (self.median_ms * 1e-3) / 1e9


def benchmark(fn: Callable[[], object], *, warmup: int = 5, iters: int = 20) -> BenchResult:
    """Time `fn` with CUDA events on GPU (perf_counter on CPU). Returns per-iteration stats.

    For L2-sensitive kernels, flush the cache inside `fn` or note that numbers are warm-cache.
    """
    for _ in range(warmup):
        fn()
    times: list[float] = []
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        for _ in range(iters):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e3)
    return BenchResult(statistics.median(times), min(times), max(times), times)
