"""Regression coverage for convergence-rate fitting helpers."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from flowcell_1d.plot_convergence import compute_rate_and_plot, compute_refinement_rate_and_plot


def test_compute_refinement_rate_and_plot_matches_semilogy_decay() -> None:
    refinement = np.array([3.0, 4.0, 5.0, 6.0])
    errors = 2.0 ** (5.0 - 1.5 * refinement)

    fig, ax = plt.subplots()
    try:
        slope, slope_error = compute_refinement_rate_and_plot(
            refinement,
            errors,
            ax=ax,
            color="C0",
            label="semilogy",
        )
    finally:
        plt.close(fig)

    assert slope == pytest.approx(1.5)
    assert slope_error == pytest.approx(0.0)
    assert len(ax.lines) == 2
    np.testing.assert_allclose(ax.lines[0].get_xdata(), refinement)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), errors)
    np.testing.assert_allclose(ax.lines[1].get_ydata(), errors)


def test_compute_rate_and_plot_preserves_loglog_behavior() -> None:
    h = np.array([0.5, 0.25, 0.125, 0.0625])
    errors = 8.0 * h ** 2

    fig, ax = plt.subplots()
    try:
        slope, slope_error = compute_rate_and_plot(h, errors, ax=ax, color="C1", label="loglog")
    finally:
        plt.close(fig)

    assert slope == pytest.approx(2.0)
    assert slope_error == pytest.approx(0.0)
    assert len(ax.lines) == 2
