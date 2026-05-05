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
