"""Shared solver-control and outlet-diagnostics data structures."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class IterationControls:
    """Memo-style nonlinear iteration controls."""

    theta: float
    mu: float
    nu: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class OutletObservables:
    """Dimensionless outlet quantities reported by both solver backends."""

    ug_out: float
    ul_out: float
    s_out: float
    nn_out: float | None = None
    nw_out: float | None = None
    eg_mixed: float | None = None
    el_mixed: float | None = None
    eg_mixed_bot: float | None = None

    def as_dict(self) -> dict[str, float | None]:
        return asdict(self)
