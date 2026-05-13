"""Focused tests for the chi rate-first production driver."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gmsh")
pytest.importorskip("multiphenicsx")
pytest.importorskip("petsc4py")


def _load_module(module_name: str):
    path = Path(__file__).resolve().parents[2] / "scripts/run_vgm_chi_rate_first_production.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _passing_profile_row(module, *, objective: float) -> dict[str, object]:
    row = {field: "" for field in module.CANDIDATE_PROFILE_FIELDS}
    row.update(
        {
            "family": "chi",
            "weighted_objective": objective,
            "max_gas_relative_residual": 0.11,
            "max_water_relative_residual": 0.08,
            "saturation_min": 0.2,
            "saturation_max": 0.99,
            "outlet_sign_pass": True,
            "clipping_used": False,
            "sigma_min_solution_min": 1.0e-8,
            "sigma_min_iterate_min": 2.0e-8,
        }
    )
    for degree in (1, 2, 3, 4):
        row[f"newton_all_converged_d{degree}"] = True
        for key in ("P", "Pi", "VP", "VPi", "NN", "dNN", "NW", "dNW", "NN_inlet"):
            row[f"rate_{key}_d{degree}"] = 1.0
    return row


def test_chi_shape_check_uses_linear_endpoint_and_monotone_mobility() -> None:
    module = _load_module("test_vgm_chi_rate_first_shape")
    model = module.ModelSpec("chi = 1.00", "chi_1p00", "chi", "vgm-chi", chi=1.0)

    row = module.shape_check(model)
    endpoint = module.endpoint_rows([model])

    assert row["shape_pass"] is True
    assert row["min_lambda"] >= -1.0e-12
    assert row["max_lambda"] == pytest.approx(1.0)
    assert row["min_minus_dlambda_ds"] > 0.0
    assert endpoint[-1]["q_eff"] == pytest.approx(1.0, rel=1.0e-3)


def test_fit_rate_reports_global_and_local_rates() -> None:
    module = _load_module("test_vgm_chi_rate_first_rates")
    refinement = np.asarray([3, 4, 5, 6], dtype=float)
    values = 8.0 * 2.0 ** (-2.0 * refinement)

    rate = module.fit_rate(refinement, values)

    assert rate["slope"] == pytest.approx(2.0)
    assert rate["r2"] == pytest.approx(1.0)
    assert rate["local_rates"] == pytest.approx([2.0, 2.0, 2.0])
    assert rate["comments"] == ""


def test_rate_first_classification_does_not_gate_on_worse_objective() -> None:
    module = _load_module("test_vgm_chi_rate_first_classify")
    baseline = _passing_profile_row(module, objective=0.7)
    baseline["family"] = "rational"
    candidate = _passing_profile_row(module, objective=1.4)

    cls, failure, warnings = module.classify_candidate(candidate, baseline)

    assert cls == "RATE_VIABLE_WEAKER_FIT"
    assert failure == ""
    assert "objective worse" in warnings


def test_final_recommendation_honors_gate_reconciliation_failure() -> None:
    module = _load_module("test_vgm_chi_rate_first_recommendation")
    rows = {
        "chi = 1.00": {"rate_viability_class": "RATE_VIABLE_GOOD_FIT"},
        "chi = 0.90": {"rate_viability_class": "RATE_VIABLE_GOOD_FIT"},
    }

    assert module.final_recommendation(rows, gate_reconciliation_pass=False) == "GATE_RECONCILIATION_REQUIRED"


def test_run_ladder_forwards_chi_arguments_and_reads_synthetic_csv(monkeypatch, tmp_path) -> None:
    module = _load_module("test_vgm_chi_rate_first_ladder")
    model = module.ModelSpec("chi = 0.90", "chi_0p90", "chi", "vgm-chi", chi=0.9)
    calls: list[dict[str, object]] = []

    def fake_write_convergence_csv(**kwargs):
        calls.append(kwargs)
        output = module.convergence.SIMULATION_DIR / module.convergence.convergence_csv_name(
            varphi=kwargs["varphi"],
            k=kwargs["k"],
            N=kwargs["N"],
            refinement_min=kwargs["refinement_min"],
            refinement_max=kwargs["refinement_max"],
            gas_mobility=kwargs["gas_mobility"],
            lambda_g_b=kwargs["lambda_g_b"],
        )
        rows = []
        for refinement in (1, 2):
            rows.append(
                {
                    "refinement": refinement,
                    "comparison_refinement": refinement + 1,
                    "error_mode": "adjacent-level",
                    "gas_mobility": "vgm-chi",
                    "lambda_g_b": -0.1,
                    "gas_alpha": 0.5,
                    "gas_chi": 0.9,
                    "gas_tail_label": "",
                    "k_yy_scale": kwargs["k_yy_scale"],
                    "h-min": 0.5 ** refinement,
                    "P": 2.0 ** (-refinement),
                    "Vp": 2.0 ** (-refinement),
                    "Ug": 2.0 ** (-refinement),
                    "dUg": 2.0 ** (-refinement),
                    "Pi": 2.0 ** (-refinement),
                    "Vpi": 2.0 ** (-refinement),
                    "Ul": 2.0 ** (-refinement),
                    "dUl": 2.0 ** (-refinement),
                    "Nv": 10 * refinement,
                    "newton_converged": True,
                    "snes_reason": 1,
                    "final_residual": 1.0e-12,
                    "iteration_count": 3,
                    "adaptive_iteration_count": 0,
                    "ug_out": 1.0,
                    "ul_out": 2.0,
                    "s_out": 0.9,
                    "s_min": 0.1,
                    "s_max": 0.9,
                    "s_trace": 0.9,
                    "recovery_clip_low_margin": 0.1,
                    "recovery_clip_high_margin": 0.1,
                    "E_MBG": 0.0,
                    "E_MBL": 0.0,
                    "E_Ugbot": 2.0 ** (-refinement),
                    "Ul_norm": 1.0,
                }
            )
        pd.DataFrame(rows).to_csv(output, index=False)
        return output, [
            {
                "r": 1,
                "refinement": 1,
                "newton_iterations": 3,
                "min_k_sigma_min": 1.0e-8,
                "sigma_min_star": 2.0e-8,
            }
        ]

    monkeypatch.setattr(module.convergence, "write_convergence_csv", fake_write_convergence_csv)
    monkeypatch.setattr(module.convergence, "write_sigma_summary", lambda *args, **kwargs: None)
    args = SimpleNamespace(
        varphi=0.10,
        no_sigma_min_diagnostics=False,
        force=True,
    )

    csv_path, sigma_rows, summary, skipped = module.run_ladder(
        model,
        artifact_dir=tmp_path,
        label="production-chi-0p90-d1",
        degree=1,
        N0=8,
        refinement_min=1,
        refinement_max=3,
        k_yy_scale=0.77,
        args=args,
    )

    assert skipped is False
    assert csv_path.exists()
    assert sigma_rows[0]["sigma_min_star"] == pytest.approx(2.0e-8)
    assert summary["rate_P"] == pytest.approx(1.0)
    assert calls[0]["gas_mobility"] == "vgm-chi"
    assert calls[0]["gas_chi"] == pytest.approx(0.9)
    assert calls[0]["k_yy_scale"] == pytest.approx(0.77)
    assert calls[0]["N"] == 8
    assert calls[0]["refinement_min"] == 1
    assert calls[0]["refinement_max"] == 3
