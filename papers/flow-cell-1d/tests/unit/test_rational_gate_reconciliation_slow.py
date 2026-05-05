"""Slow solver regressions for the rational staged gate."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gmsh")
pytest.importorskip("multiphenicsx")
pytest.importorskip("petsc4py")

pytestmark = pytest.mark.slow

if os.environ.get("FLOWCELL_RUN_SLOW", "") != "1":
    pytest.skip(
        "set FLOWCELL_RUN_SLOW=1 to run full rational gate solver regressions",
        allow_module_level=True,
    )


REFERENCE_FIELDS = (
    "P",
    "Pi",
    "Vp",
    "Vpi",
    "Ug",
    "dUg",
    "Ul",
    "dUl",
    "E_Ugbot",
    "ug_out",
    "ul_out",
    "s_min",
    "s_max",
)

NONPERTURBATION_FIELDS = REFERENCE_FIELDS + (
    "s_trace",
    "s_trace_active_min",
    "s_trace_active_max",
    "s_trace_active_mean",
    "s_trace_full_mean_legacy",
)


def _load_convergence_module(module_name: str):
    path = Path(__file__).resolve().parents[2] / "scripts/run_flow_cell_1d_convergence.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _run_rational_staged(module, output_dir: Path, *, sigma_min_diagnostics: bool) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    old_dir = module.SIMULATION_DIR
    module.SIMULATION_DIR = output_dir
    try:
        csv_path, _sigma_rows = module.write_convergence_csv(
            N=8,
            k=1,
            varphi=0.10,
            refinement_min=3,
            refinement_max=6,
            error_mode="adjacent-level",
            sigma_min_diagnostics=sigma_min_diagnostics,
            sigma_min_refinement_max=6,
            formulation="kirchhoff",
            gas_mobility="rational",
            lambda_g_b=0.25,
            gas_m=0.59,
            capillary_model="vgm",
            capillary_bc_beta=0.0,
            k_yy_scale=1.0,
            cgw_gradient_model="full",
        )
    finally:
        module.SIMULATION_DIR = old_dir
    return csv_path


def _field_frame(path: Path, fields: tuple[str, ...]) -> pd.DataFrame:
    df = pd.read_csv(path).set_index("refinement")
    missing = [field for field in fields if field not in df.columns]
    assert not missing, f"{path} is missing expected columns: {missing}"
    return df.loc[[3, 4, 5], list(fields)]


def test_rational_b025_legacy_staged_reconciles_reference(tmp_path) -> None:
    module = _load_convergence_module("test_rational_gate_reconcile_slow")
    reference = (
        Path(__file__).resolve().parents[2]
        / "artifacts/simulations/flow-cell-1d/output-flowcell-phi=0.10-k=1-unstructured-rmax=6-lambda-g-b=0.25.csv"
    )
    csv_path = _run_rational_staged(module, tmp_path / "no-sigma", sigma_min_diagnostics=False)

    pd.testing.assert_frame_equal(
        _field_frame(csv_path, REFERENCE_FIELDS),
        _field_frame(reference, REFERENCE_FIELDS),
        check_exact=False,
        rtol=0.0,
        atol=0.0,
    )


def test_rational_b025_sigma_diagnostics_do_not_change_staged_observables(tmp_path) -> None:
    module = _load_convergence_module("test_rational_gate_sigma_slow")
    no_sigma = _run_rational_staged(module, tmp_path / "no-sigma", sigma_min_diagnostics=False)
    with_sigma = _run_rational_staged(module, tmp_path / "with-sigma", sigma_min_diagnostics=True)

    np.testing.assert_allclose(
        _field_frame(with_sigma, NONPERTURBATION_FIELDS).to_numpy(dtype=float),
        _field_frame(no_sigma, NONPERTURBATION_FIELDS).to_numpy(dtype=float),
        rtol=1.0e-12,
        atol=1.0e-14,
    )
