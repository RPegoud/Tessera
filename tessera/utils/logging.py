"""Rank-aware logging and a JSONL metrics logger (optionally mirrored to wandb)."""

from __future__ import annotations

import json
import logging
import math
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist


def _rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


class _RankFilter(logging.Filter):
    def __init__(self, all_ranks: bool):
        super().__init__()
        self.all_ranks = all_ranks

    def filter(self, record: logging.LogRecord) -> bool:
        record.rank = _rank()
        return self.all_ranks or record.rank == 0 or record.levelno >= logging.WARNING


def get_logger(
    name: str = "tessera", *, all_ranks: bool = False, level: int = logging.INFO
) -> logging.Logger:
    """Logger that prefixes the rank. By default only rank 0 emits below WARNING."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s [rank %(rank)s] %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.propagate = False
    for f in list(logger.filters):
        if isinstance(f, _RankFilter):
            logger.removeFilter(f)
    logger.addFilter(_RankFilter(all_ranks))
    logger.setLevel(level)
    return logger


def _to_scalar(key: str, value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.requires_grad:
            # Catch metrics that keep the autograd graph alive. Detach where you compute them.
            raise ValueError(f"metric {key!r} requires grad; detach it at the point it is computed")
        if value.numel() != 1:
            raise ValueError(f"metric {key!r} has shape {tuple(value.shape)}; log scalars only")
        return value.item()
    return value


class MetricsLogger:
    """Writes one JSON object per `log` call to `<run_dir>/metrics.jsonl` on rank 0.

    Tensors are converted with `.item()` (a device sync — call `log` once per step, not per microbatch).
    """

    def __init__(
        self,
        run_dir: str | Path,
        *,
        config: Mapping[str, Any] | None = None,
        wandb_project: str | None = None,
        run_name: str | None = None,
    ):
        self.enabled = _rank() == 0
        self.run_dir = Path(run_dir)
        self._wandb = None
        self._file = None
        if not self.enabled:
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if config is not None:
            (self.run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
        self._file = open(self.run_dir / "metrics.jsonl", "a", buffering=1)  # noqa: SIM115
        if wandb_project is not None:
            import wandb

            self._wandb = wandb.init(
                project=wandb_project, name=run_name, config=dict(config or {}), dir=str(self.run_dir)
            )

    def log(self, step: int, **metrics: Any) -> None:
        if not self.enabled:
            return
        row = {k: _to_scalar(k, v) for k, v in metrics.items()}
        for k, v in row.items():
            if isinstance(v, float) and not math.isfinite(v):
                get_logger().warning("non-finite metric %s=%s at step %d", k, v, step)
        assert self._file is not None
        self._file.write(json.dumps({"step": step, "time": time.time(), **row}) + "\n")
        if self._wandb is not None:
            self._wandb.log(row, step=step)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
        if self._wandb is not None:
            self._wandb.finish()
            self._wandb = None

    def __enter__(self) -> MetricsLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
