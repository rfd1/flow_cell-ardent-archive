"""Regression coverage for legacy 1D manuscript artifact names."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from flowcell_1d.legacy_1d_artifacts import (
    convergence_bottom_velocity_name,
    convergence_csv_name,
    convergence_fit_diagnostics_name,
    convergence_plot_name,
    convergence_water_derivative_norm_name,
    kirchhoff_transform_plot_name,
)


def _load_run_legacy_1d_module():
    path = (
        Path(__file__).resolve().parents[2]
        / "experiments/compare_to_flow_cell/run_legacy_1d.py"
    )
    spec = importlib.util.spec_from_file_location("test_run_legacy_1d_module", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_legacy_characteristic_flux_prefers_pressure_reference() -> None:
    module = _load_run_legacy_1d_module()
    params = SimpleNamespace(p_ref=2.0, p_f=7.0, l_x=3.0, l_y=5.0)

    assert module.characteristic_flux_scale(params, pi=11.0) == pytest.approx(330.0)


def test_legacy_characteristic_flux_falls_back_to_feed_pressure() -> None:
    module = _load_run_legacy_1d_module()
    params = SimpleNamespace(p_f=7.0, l_x=3.0, l_y=5.0)

    assert module.characteristic_flux_scale(params, pi=11.0) == pytest.approx(1155.0)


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
    assert convergence_water_derivative_norm_name(
        varphi=0.10,
        k=3,
        N=8,
        refinement_min=3,
        refinement_max=10,
    ) == "output-flowcell-phi=0.10-k=3-unstructured-water-derivative-norm.png"
    assert kirchhoff_transform_plot_name() == "kirchhoff-transform-phi-psi.png"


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


def test_default_dense_kirchhoff_inverse_artifact_names_are_unsuffixed() -> None:
    assert convergence_csv_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=6,
        kirchhoff_inverse_surrogate="dense-table-tangent",
        gas_mobility="rational",
        lambda_g_b=0.25,
    ) == (
        "output-flowcell-phi=0.10-k=1-unstructured-rmax=6-"
        "lambda-g-b=0.25.csv"
    )


def test_c2_kirchhoff_inverse_comparison_names_are_suffixed() -> None:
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
