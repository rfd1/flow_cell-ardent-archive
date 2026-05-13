"""Focused tests for constitutive-model search script plumbing."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("gmsh")
pytest.importorskip("multiphenicsx")
pytest.importorskip("petsc4py")


def _load_module(module_name: str):
    path = Path(__file__).resolve().parents[2] / "scripts/run_constitutive_model_search.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_trace_debug_candidate_set_is_fixed_short_subset() -> None:
    module = _load_module("test_constitutive_model_search_trace_debug")

    candidates = module.build_candidates(
        SimpleNamespace(candidate_set="trace-debug", mg_values="0.30")
    )

    assert [candidate.token for candidate in candidates] == [
        "baseline-rational-b0p25-vgm",
        "vgm-m-mg0p25-vgm",
        "vgm-linear-mg0p25-leverett-j",
        "rational-linear-leverett-j",
        "power-nL2-nG2-leverett-j",
    ]


def test_run_ladder_forwards_enforce_trace_bounds(monkeypatch, tmp_path) -> None:
    module = _load_module("test_constitutive_model_search_trace_bounds")
    captured: dict[str, object] = {}

    def fake_write_convergence_csv(**kwargs):
        captured.update(kwargs)
        return tmp_path / "dummy.csv", []

    monkeypatch.setattr(module.convergence, "write_convergence_csv", fake_write_convergence_csv)
    monkeypatch.setattr(module, "summarize_convergence", lambda csv_path, sigma_rows: {"csv": str(csv_path)})

    candidate = module.Candidate(
        token="baseline-rational-b0p25-vgm",
        label="baseline",
        family="baseline",
        gas_mobility="rational",
        lambda_g_b=0.25,
    )
    module.run_ladder(
        candidate,
        artifact_dir=tmp_path,
        degree=1,
        N0=8,
        refinement_min=3,
        refinement_max=4,
        k_yy_scale=1.0,
        args=SimpleNamespace(
            varphi=0.10,
            no_sigma_min_diagnostics=True,
            enforce_trace_bounds=True,
        ),
    )

    assert captured["enforce_trace_bounds"] is True


def test_raw_vgm_b_sweep_candidate_set_uses_only_requested_b_values() -> None:
    module = _load_module("test_constitutive_model_search_raw_vgm_candidates")

    candidates = module.build_candidates(
        SimpleNamespace(candidate_set="raw-vgm-b-sweep")
    )
    raw_candidates = [candidate for candidate in candidates if candidate.family == "raw-vgm-b"]

    assert {candidate.raw_vgm_b for candidate in raw_candidates} == {0.0, -0.18, 1.0}
    assert all(candidate.gas_mobility == "raw-vgm" for candidate in raw_candidates)
    assert "raw-vgm-b0" in {candidate.token for candidate in raw_candidates}
    assert "raw-vgm-bm0p18" in {candidate.token for candidate in raw_candidates}
    assert "raw-vgm-b1" in {candidate.token for candidate in raw_candidates}


def test_capped_vgm_primary_candidate_set_is_primary_only() -> None:
    module = _load_module("test_constitutive_model_search_capped_vgm_candidates")

    candidates = module.build_candidates(
        SimpleNamespace(candidate_set="capped-vgm-bm0p18")
    )
    capped_candidates = [
        candidate for candidate in candidates if candidate.family == "capped-vgm-bm0p18"
    ]

    assert [candidate.token for candidate in capped_candidates] == [
        "capped-vgm-bm0p18-sc0p15"
    ]
    assert capped_candidates[0].gas_mobility == "capped-raw-vgm"
    assert capped_candidates[0].raw_vgm_b == pytest.approx(-0.18)
    assert capped_candidates[0].raw_vgm_cap_s_c == pytest.approx(0.15)


def test_raw_vgm_negative_b_is_marked_diagnostic_not_standard_admissible() -> None:
    module = _load_module("test_constitutive_model_search_raw_vgm_shape")

    candidate = module.Candidate(
        token="raw-vgm-bm0p18",
        label="raw",
        family="raw-vgm-b",
        gas_mobility="raw-vgm",
        raw_vgm_b=-0.18,
    )
    row = module.physical_shape_check(candidate)

    assert row["shape_pass"] is True
    assert row["shape_standard_admissible"] is False
    assert row["diagnostic_candidate"] is True
    assert "overshoots above one" in row["diagnostic_reason"]
    assert "loss of global monotone" in row["diagnostic_reason"]


def test_capped_raw_vgm_negative_b_is_standard_admissible() -> None:
    module = _load_module("test_constitutive_model_search_capped_vgm_shape")

    candidate = module.Candidate(
        token="capped-vgm-bm0p18-sc0p15",
        label="capped",
        family="capped-vgm-bm0p18",
        gas_mobility="capped-raw-vgm",
        raw_vgm_b=-0.18,
        raw_vgm_cap_s_c=0.15,
    )
    row = module.physical_shape_check(candidate)

    assert row["shape_pass"] is True
    assert row["shape_standard_admissible"] is True
    assert row["diagnostic_candidate"] is False
    assert row["cap_certificate_pass"] is True
    assert row["cap_q_min"] == pytest.approx(2.0384137318953472)
    assert row["max_lambda_G"] <= 1.0 + 1.0e-10


def test_run_ladder_forwards_raw_vgm_b(monkeypatch, tmp_path) -> None:
    module = _load_module("test_constitutive_model_search_raw_vgm_forwarding")
    captured: dict[str, object] = {}

    def fake_write_convergence_csv(**kwargs):
        captured.update(kwargs)
        return tmp_path / "dummy.csv", []

    monkeypatch.setattr(module.convergence, "write_convergence_csv", fake_write_convergence_csv)
    monkeypatch.setattr(module, "summarize_convergence", lambda csv_path, sigma_rows: {"csv": str(csv_path)})

    candidate = module.Candidate(
        token="raw-vgm-b1",
        label="raw",
        family="raw-vgm-b",
        gas_mobility="raw-vgm",
        raw_vgm_b=1.0,
    )
    module.run_ladder(
        candidate,
        artifact_dir=tmp_path,
        degree=1,
        N0=8,
        refinement_min=3,
        refinement_max=4,
        k_yy_scale=1.0,
        args=SimpleNamespace(
            varphi=0.10,
            no_sigma_min_diagnostics=True,
            enforce_trace_bounds=False,
        ),
    )

    assert captured["gas_mobility"] == "raw-vgm"
    assert captured["raw_vgm_b"] == pytest.approx(1.0)


def test_run_ladder_forwards_capped_raw_vgm_cap_parameter(monkeypatch, tmp_path) -> None:
    module = _load_module("test_constitutive_model_search_capped_vgm_forwarding")
    captured: dict[str, object] = {}

    def fake_write_convergence_csv(**kwargs):
        captured.update(kwargs)
        return tmp_path / "dummy.csv", []

    monkeypatch.setattr(module.convergence, "write_convergence_csv", fake_write_convergence_csv)
    monkeypatch.setattr(module, "summarize_convergence", lambda csv_path, sigma_rows: {"csv": str(csv_path)})

    candidate = module.Candidate(
        token="capped-vgm-bm0p18-sc0p15",
        label="capped",
        family="capped-vgm-bm0p18",
        gas_mobility="capped-raw-vgm",
        raw_vgm_b=-0.18,
        raw_vgm_cap_s_c=0.15,
    )
    module.run_ladder(
        candidate,
        artifact_dir=tmp_path,
        degree=1,
        N0=8,
        refinement_min=3,
        refinement_max=4,
        k_yy_scale=1.0,
        args=SimpleNamespace(
            varphi=0.10,
            no_sigma_min_diagnostics=True,
            enforce_trace_bounds=False,
        ),
    )

    assert captured["gas_mobility"] == "capped-raw-vgm"
    assert captured["raw_vgm_b"] == pytest.approx(-0.18)
    assert captured["raw_vgm_cap_s_c"] == pytest.approx(0.15)


def test_refit_cache_key_includes_capped_raw_vgm_cap_parameter(monkeypatch) -> None:
    module = _load_module("test_constitutive_model_search_capped_vgm_refit_cache")

    def fake_solve_outlet(**kwargs):
        return {
            "Vgas_model": float(kwargs["raw_vgm_cap_s_c"]),
            "Vwater_model": 2.0 * float(kwargs["raw_vgm_cap_s_c"]),
        }

    monkeypatch.setattr(module.refit, "_solve_outlet", fake_solve_outlet)
    cache = {}
    averaged = [{"Pw_psig_avg": 40.0, "Vgas_exp": 1.0, "Vwater_exp": 1.0}]
    common = {
        "model": "capped-raw-vgm",
        "p_fin": 140.0,
        "averaged": averaged,
        "k": 3,
        "varphi": 0.10,
        "num_refinements": 0,
        "coefficient_cache": cache,
        "raw_vgm_b": -0.18,
    }
    first = module.refit.RelativeObjectiveEvaluator(
        **common,
        raw_vgm_cap_s_c=0.15,
    )
    second = module.refit.RelativeObjectiveEvaluator(
        **common,
        raw_vgm_cap_s_c=0.20,
    )

    gas_first, water_first = first._coefficients(1.0)
    gas_second, water_second = second._coefficients(1.0)

    assert gas_first.tolist() == pytest.approx([0.15])
    assert water_first.tolist() == pytest.approx([0.30])
    assert gas_second.tolist() == pytest.approx([0.20])
    assert water_second.tolist() == pytest.approx([0.40])
    assert len(cache) == 2


def test_recommendation_prefers_reviewer_gate_when_available() -> None:
    module = _load_module("test_constitutive_model_search_reviewer_recommendation")

    recommendation = module._recommendation(
        [
            {
                "candidate": "baseline-rational-b0p25-vgm",
                "reviewer_gate_pass": True,
                "staged_gate_pass": True,
                "production_gate_pass": False,
            },
            {
                "candidate": "raw-vgm-b0-shifted-bc-beta0p0",
                "diagnostic_candidate": False,
                "fit_gate_pass": True,
                "shape_pass": True,
                "production_gate_pass": True,
                "reviewer_gate_pass": False,
                "weighted_objective": 0.7249,
            },
        ],
        "baseline-rational-b0p25-vgm",
    )

    assert recommendation == "KEEP_RATIONAL_BASELINE"


def test_reviewer_gate_treats_d4_as_advisory() -> None:
    module = _load_module("test_constitutive_model_search_d4_advisory")
    baseline = "baseline-rational-b0p25-vgm"
    candidate = "capped-vgm-bm0p18-sc0p15"
    profile_rows = [
        {
            "candidate": baseline,
            "shape_pass": True,
            "shape_standard_admissible": True,
            "fit_gate_pass": True,
        },
        {
            "candidate": candidate,
            "shape_pass": True,
            "shape_standard_admissible": True,
            "fit_gate_pass": True,
        },
    ]
    rate_rows = []
    for stage, degrees in (("staged", (1,)), ("production", (1, 2, 3, 4))):
        for degree in degrees:
            for variable_key in module.STAGED_GATE_KEYS:
                rate_rows.append(
                    {
                        "candidate": baseline,
                        "stage": stage,
                        "degree": degree,
                        "variable_key": variable_key,
                        "rate": 1.0,
                    }
                )
                rate_rows.append(
                    {
                        "candidate": candidate,
                        "stage": stage,
                        "degree": degree,
                        "variable_key": variable_key,
                        "rate": 0.5 if degree == 4 else 1.0,
                    }
                )

    module._annotate_reviewer_gates(
        profile_rows=profile_rows,
        rate_rows=rate_rows,
        baseline_token=baseline,
        screen_degree=1,
        production_degrees=(1, 2, 3, 4),
    )

    capped = profile_rows[1]
    assert capped["reviewer_production_rate_pass"] is True
    assert capped["reviewer_advisory_d4_rate_pass"] is False
    assert capped["reviewer_gate_pass"] is True


def test_power_law_candidate_shape_check_passes_corey_exponents() -> None:
    module = _load_module("test_constitutive_model_search_power_shape")

    candidate = module.Candidate(
        token="power-nL2-nG2-leverett-j",
        label="power",
        family="power-law",
        gas_mobility="power-law",
        liquid_mobility="power-law",
        liquid_power=2.0,
        gas_power=2.0,
        capillary_model="leverett-j",
    )
    row = module.physical_shape_check(candidate)

    assert row["shape_pass"] is True
    assert row["endpoint_q_theory"] == pytest.approx(2.0)
    assert row["liquid_mobility"] == "power-law"
