"""Shared 1D mesh-vertex helpers for flow-cell discretizations."""

from __future__ import annotations

import numpy as np


def _geometric_segment_vertices(start: float, end: float, N: int, r: float) -> np.ndarray:
    if np.isclose(r, 1.0):
        return np.linspace(start, end, N + 1)

    length = end - start
    ell_1 = length * (r - 1.0) / (r**N - 1.0)
    vertices = np.empty(N + 1, dtype=float)
    vertices[0] = start
    vertices[1:] = start + np.cumsum(ell_1 * r ** np.arange(N, dtype=float))
    vertices[-1] = end
    return vertices


def refine_line_vertices(vertices: np.ndarray, num_refinements: int = 0) -> np.ndarray:
    refined = np.asarray(vertices, dtype=float)
    for _ in range(num_refinements):
        mids = 0.5 * (refined[:-1] + refined[1:])
        out = np.empty(refined.size + mids.size, dtype=float)
        out[0::2] = refined
        out[1::2] = mids
        refined = out
    return refined


def make_unstructured_vertices(N: int, phi: float, num_refinements: int = 0) -> np.ndarray:
    assert 0.0 < phi < 0.5, "phi must be in (0, 0.5)"
    r = ((1.0 - phi) / phi) ** (1.0 / N)
    active = _geometric_segment_vertices(0.0, phi, N, r)
    inactive = _geometric_segment_vertices(phi, 1.0, N, r)
    base = np.concatenate([active[:-1], inactive])
    return refine_line_vertices(base, num_refinements=num_refinements)


def make_structured_vertices(
    N: int = 10,
    phi: float = 0.1,
    num_refinements: int = 0,
    N2: int | None = None,
) -> np.ndarray:
    if N2 is None:
        N2 = max(1, int(round(N * (1.0 - phi) / phi)))
    active = np.linspace(0.0, phi, N + 1)
    inactive = np.linspace(phi, 1.0, N2 + 1)
    base = np.concatenate([active[:-1], inactive])
    return refine_line_vertices(base, num_refinements=num_refinements)
