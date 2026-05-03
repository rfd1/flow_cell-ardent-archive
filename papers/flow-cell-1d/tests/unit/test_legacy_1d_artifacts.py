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


def test_cgw_gradient_model_names_are_suffixed() -> None:
    assert convergence_csv_name(
        varphi=0.10,
        k=2,
        N=8,
        refinement_min=1,
        refinement_max=8,
        formulation="pressure-saturation",
        gas_mobility="vgm",
        cgw_gradient_model="neglected",
    ) == (
        "output-flowcell-phi=0.10-k=2-unstructured-rmin=1-rmax=8-"
        "formulation=ps-gas=vgm-cgw=neglected.csv"
    )
    assert convergence_plot_name(
        varphi=1.00,
        k=4,
        N=8,
        refinement_min=0,
        refinement_max=5,
        gas_mobility="vgm",
        cgw_gradient_model="neglected",
    ) == (
        "convergence-flow-cell-varphi1.00-k=4-all-uniform-"
        "rmin=0-rmax=5-gas=vgm-cgw=neglected.png"
    )


def test_nondefault_rational_lambda_g_b_names_are_suffixed() -> None:
    assert convergence_csv_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=6,
        gas_mobility="rational",
        lambda_g_b=-0.25,
    ) == "output-flowcell-phi=0.10-k=1-unstructured-rmax=6-lambda-g-b=-0.25.csv"
    assert convergence_plot_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=6,
        gas_mobility="rational",
        lambda_g_b=0.25,
    ) == "convergence-flow-cell-varphi0.10-k=1-all-rmax=6-lambda-g-b=0.25.png"


def test_corey_alias_uses_rational_artifact_names() -> None:
    assert convergence_csv_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=6,
        gas_mobility="corey",
        lambda_g_b=-0.25,
    ) == "output-flowcell-phi=0.10-k=1-unstructured-rmax=6-lambda-g-b=-0.25.csv"


def test_vgm_tail_artifact_names_are_suffixed() -> None:
    assert convergence_csv_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=6,
        gas_mobility="vgm-tail",
    ) == "output-flowcell-phi=0.10-k=1-unstructured-rmax=6-gas=vgm-tail.csv"
