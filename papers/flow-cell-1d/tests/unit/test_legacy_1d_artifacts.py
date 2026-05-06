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


def test_c2_kirchhoff_inverse_artifact_names_are_suffixed() -> None:
    assert convergence_csv_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=6,
        kirchhoff_inverse_surrogate="c2-spline",
        gas_mobility="rational",
        lambda_g_b=0.25,
    ) == (
        "output-flowcell-phi=0.10-k=1-unstructured-rmax=6-"
        "psi=c2-spline-lambda-g-b=0.25.csv"
    )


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


def test_capped_raw_vgm_artifact_names_include_b_and_cap_s_c() -> None:
    assert convergence_csv_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=6,
        gas_mobility="capped-raw-vgm",
        raw_vgm_b=-0.18,
        raw_vgm_cap_s_c=0.15,
    ) == (
        "output-flowcell-phi=0.10-k=1-unstructured-rmax=6-"
        "gas=capped-raw-vgm-raw-vgm-b=-0.18-raw-vgm-cap-s-c=0.15.csv"
    )


def test_constitutive_search_artifact_names_include_new_parameters() -> None:
    assert convergence_csv_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=6,
        gas_mobility="vgm-m-linear",
        gas_m=0.25,
        capillary_model="leverett-j",
    ) == (
        "output-flowcell-phi=0.10-k=1-unstructured-rmax=6-"
        "gas=vgm-m-linear-mG=0.25-pc=leverett-j.csv"
    )
    assert convergence_csv_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=6,
        capillary_model="shifted-brooks-corey",
        capillary_bc_beta=0.5,
    ) == (
        "output-flowcell-phi=0.10-k=1-unstructured-rmax=6-"
        "pc=shifted-brooks-corey-pc-beta=0.5.csv"
    )
    assert convergence_csv_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=6,
        gas_mobility="power-law",
        gas_power=2.0,
        liquid_mobility="power-law",
        liquid_power=2.0,
        capillary_model="leverett-j",
    ) == (
        "output-flowcell-phi=0.10-k=1-unstructured-rmax=6-"
        "gas=power-law-gpow=2-liq=power-law-lpow=2-pc=leverett-j.csv"
    )
