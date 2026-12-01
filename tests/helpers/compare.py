"""Tensor comparison with readable failure reports.

Tolerances are always explicit keyword arguments: each test states (and justifies) its own.
Shapes must match exactly: no broadcasting, so a stray `.squeeze()` fails loudly.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch


@dataclass
class DiffReport:
    name: str
    shape: tuple[int, ...]
    dtypes: tuple[torch.dtype, torch.dtype]
    max_abs: float
    max_rel: float
    mean_abs: float
    worst_index: tuple[int, ...]
    worst_actual: float
    worst_expected: float
    n_bad: int
    numel: int

    def __str__(self) -> str:
        return (
            f"{self.name or 'tensor'} shape={self.shape} dtypes={self.dtypes[0]}/{self.dtypes[1]}: "
            f"{self.n_bad}/{self.numel} elements out of tolerance; "
            f"max_abs={self.max_abs:.3e} max_rel={self.max_rel:.3e} mean_abs={self.mean_abs:.3e}; "
            f"worst at {self.worst_index}: actual={self.worst_actual:.6g} expected={self.worst_expected:.6g}"
        )


def diff(
    actual: torch.Tensor, expected: torch.Tensor, *, atol: float = 0.0, rtol: float = 0.0, name: str = ""
) -> DiffReport:
    """Elementwise comparison in float64. `n_bad` counts |a-e| > atol + rtol*|e|."""
    if actual.shape != expected.shape:
        raise AssertionError(
            f"{name or 'tensor'}: shape {tuple(actual.shape)} != expected {tuple(expected.shape)}"
        )
    a = actual.detach().to("cpu", torch.float64)
    e = expected.detach().to("cpu", torch.float64)
    nonfinite = ~(torch.isfinite(a) & torch.isfinite(e))
    if nonfinite.any():
        same = (a == e) | (torch.isnan(a) & torch.isnan(e))
        if not same[nonfinite].all():
            idx = tuple(int(i) for i in torch.nonzero(nonfinite & ~same)[0])
            raise AssertionError(
                f"{name or 'tensor'}: non-finite mismatch at {idx}: "
                f"actual={a[idx].item()} expected={e[idx].item()}"
            )
    finite = ~nonfinite
    err = torch.where(finite, (a - e).abs(), torch.zeros_like(a))
    rel = err / e.abs().clamp_min(torch.finfo(torch.float64).tiny)
    bad = err > atol + rtol * e.abs()
    if a.numel() == 0:
        return DiffReport(name, tuple(a.shape), (actual.dtype, expected.dtype), 0, 0, 0, (), 0, 0, 0, 0)
    # "Worst" = largest violation of the tolerance, not just the largest abs error.
    excess = err - (atol + rtol * e.abs())
    flat = int(torch.argmax(excess))
    idx = tuple(int(i) for i in torch.unravel_index(torch.tensor(flat), a.shape))
    return DiffReport(
        name=name,
        shape=tuple(a.shape),
        dtypes=(actual.dtype, expected.dtype),
        max_abs=err.max().item(),
        max_rel=rel[finite].max().item() if finite.any() else 0.0,
        mean_abs=err.mean().item(),
        worst_index=idx,
        worst_actual=a[idx].item(),
        worst_expected=e[idx].item(),
        n_bad=int(bad.sum()),
        numel=a.numel(),
    )


def assert_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float,
    rtol: float,
    name: str = "",
    check_dtype: bool = True,
) -> DiffReport:
    if check_dtype and actual.dtype != expected.dtype:
        raise AssertionError(f"{name or 'tensor'}: dtype {actual.dtype} != expected {expected.dtype}")
    report = diff(actual, expected, atol=atol, rtol=rtol, name=name)
    if report.n_bad:
        raise AssertionError(str(report))
    return report


def assert_state_dicts_close(
    actual: Mapping[str, torch.Tensor],
    expected: Mapping[str, torch.Tensor],
    *,
    atol: float,
    rtol: float,
    check_dtype: bool = True,
) -> dict[str, DiffReport]:
    """Compare every key; the failure message lists all mismatching tensors, worst first."""
    missing, extra = sorted(set(expected) - set(actual)), sorted(set(actual) - set(expected))
    if missing or extra:
        raise AssertionError(f"key mismatch: missing={missing} unexpected={extra}")
    reports: dict[str, DiffReport] = {}
    failures: list[str] = []
    for k in expected:
        try:
            reports[k] = assert_close(
                actual[k], expected[k], atol=atol, rtol=rtol, name=k, check_dtype=check_dtype
            )
        except AssertionError as err:
            failures.append(str(err))
    if failures:
        raise AssertionError(f"{len(failures)}/{len(expected)} tensors differ:\n  " + "\n  ".join(failures))
    return reports
