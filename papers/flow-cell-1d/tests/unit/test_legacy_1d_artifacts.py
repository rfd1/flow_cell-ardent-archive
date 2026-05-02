"""Regression coverage for legacy 1D manuscript artifact names."""

from __future__ import annotations

from flowcell_1d.legacy_1d_artifacts import (
    convergence_bottom_velocity_name,
    convergence_csv_name,
    convergence_fit_diagnostics_name,
    convergence_plot_name,
)


def test_default_adjacent_level_convergence_names_stay_unsuffixed() -> None:
    assert convergence_csv_name(
        varphi=0.10,
        k=3,
        N=8,
        refinement_min=3,
        refinement_max=10,
    ) == "output-flowcell-phi=0.10-k=3-unstructured.csv"
    assert convergence_plot_name(
        varphi=0.10,
        k=3,
        N=8,
        refinement_min=3,
        refinement_max=10,
    ) == "convergence-flow-cell-varphi0.10-k=3-all.png"
    assert convergence_bottom_velocity_name(
        varphi=0.10,
        k=3,
        N=8,
        refinement_min=3,
        refinement_max=10,
    ) == "output-flowcell-phi=0.10-k=3-unstructured-velocity-bottom.png"


def test_fixed_reference_convergence_names_are_suffixed() -> None:
    assert convergence_csv_name(
        varphi=0.10,
        k=3,
        N=8,
        refinement_min=3,
        refinement_max=10,
        error_mode="fixed-reference",
    ) == "output-flowcell-phi=0.10-k=3-unstructured-mode=fixed-reference.csv"
    assert convergence_plot_name(
        varphi=0.10,
        k=3,
        N=8,
        refinement_min=3,
        refinement_max=10,
        error_mode="fixed-reference",
    ) == "convergence-flow-cell-varphi0.10-k=3-all-mode=fixed-reference.png"
    assert convergence_fit_diagnostics_name(
        varphi=0.10,
        k=3,
        N=8,
        refinement_min=3,
        refinement_max=10,
        error_mode="fixed-reference",
    ) == "output-flowcell-phi=0.10-k=3-unstructured-mode=fixed-reference-fit-diagnostics.csv"
