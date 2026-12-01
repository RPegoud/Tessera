"""Tests for the test scaffolding itself (multiprocess runner, comparison helpers, config)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import pytest
import torch
import torch.distributed as dist

from tessera.utils.config import load_config
from tests.helpers.compare import assert_close, assert_state_dicts_close
from tests.helpers.dist import DistributedTestError, run_distributed

# ------------------------------------------------------------------ run_distributed


def _rank_tensor(rank: int, world_size: int) -> torch.Tensor:
    x = torch.full((3,), float(rank))
    dist.all_reduce(x)
    return x


def _raise_on_rank_1(rank: int, world_size: int) -> None:
    if rank == 1:
        raise ValueError("boom")
    dist.barrier()


def _rank_1_stalls(rank: int, world_size: int) -> None:
    if rank == 1:
        time.sleep(60)
    dist.barrier()


def _same_seed_draw(rank: int, world_size: int) -> torch.Tensor:
    return torch.randn(4)


@pytest.mark.multiproc
@pytest.mark.parametrize("world_size", [2, 4])
def test_runner_returns_per_rank_results(world_size: int) -> None:
    out = run_distributed(_rank_tensor, world_size)
    expected = float(sum(range(world_size)))
    assert len(out) == world_size
    for t in out:
        assert torch.equal(t, torch.full((3,), expected))


@pytest.mark.multiproc
def test_runner_surfaces_rank_exception() -> None:
    with pytest.raises(DistributedTestError, match=r"rank 1 failed(.|\n)*ValueError: boom"):
        run_distributed(_raise_on_rank_1, 2, timeout_s=20)


@pytest.mark.multiproc
def test_runner_times_out_on_hang() -> None:
    with pytest.raises((TimeoutError, DistributedTestError)):
        run_distributed(_rank_1_stalls, 2, timeout_s=5)


@pytest.mark.multiproc
def test_runner_seeds_ranks_identically() -> None:
    a, b = run_distributed(_same_seed_draw, 2)
    assert torch.equal(a, b)


# ------------------------------------------------------------------ comparison helpers


def test_assert_close_rejects_shape_mismatch() -> None:
    with pytest.raises(AssertionError, match="shape"):
        assert_close(torch.zeros(4, 1), torch.zeros(4), atol=0, rtol=0)


def test_assert_close_reports_worst_element() -> None:
    e = torch.zeros(2, 3)
    a = e.clone()
    a[1, 2] = 1.0
    with pytest.raises(AssertionError, match=r"1/6 elements.*worst at \(1, 2\)"):
        assert_close(a, e, atol=1e-3, rtol=0, name="logits")


def test_assert_close_nan_handling() -> None:
    x = torch.tensor([1.0, float("nan")])
    assert_close(x, x.clone(), atol=0, rtol=0)
    with pytest.raises(AssertionError, match="non-finite"):
        assert_close(torch.tensor([1.0, float("nan")]), torch.tensor([1.0, 2.0]), atol=1, rtol=0)


def test_state_dict_compare_lists_all_failures() -> None:
    exp = {"a": torch.zeros(2), "b": torch.zeros(2), "c": torch.zeros(2)}
    act = {"a": torch.ones(2), "b": torch.zeros(2), "c": torch.ones(2)}
    with pytest.raises(AssertionError, match=r"2/3 tensors differ"):
        assert_state_dicts_close(act, exp, atol=1e-6, rtol=0)


# ------------------------------------------------------------------ config


@dataclass
class _Inner:
    lr: float = 1e-6
    betas: tuple[float, float] = (0.9, 0.95)


@dataclass
class _Outer:
    seed: int = 0
    name: str | None = None
    optim: _Inner = field(default_factory=_Inner)


def test_config_overrides(tmp_path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("seed: 3\noptim:\n  lr: 1\n")
    cfg = load_config(_Outer, p, ["optim.betas=[0.8, 0.9]", "name=run"])
    assert cfg == _Outer(seed=3, name="run", optim=_Inner(lr=1.0, betas=(0.8, 0.9)))
    assert isinstance(cfg.optim.lr, float)


def test_config_rejects_unknown_key() -> None:
    with pytest.raises(KeyError, match=r"optim\.lrr"):
        load_config(_Outer, None, ["optim.lrr=1"])
