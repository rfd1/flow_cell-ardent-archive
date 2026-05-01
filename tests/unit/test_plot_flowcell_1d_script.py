"""Focused tests for the legacy 1D manuscript plotter."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from flowcell.legacy_1d_artifacts import (
    convergence_bottom_velocity_name,
    convergence_csv_name,
    convergence_fit_diagnostics_name,
    convergence_plot_name,
)


def _load_module(module_name: str, relative_path: str):
    path = Path(__file__).resolve().parents[2] / relative_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _build_plot_dataframe(*, plateau_field: str | None = None) -> pd.DataFrame:
    refinement = np.arange(3, 10, dtype=int)
    rates = {
        "P": 1.00,
        "Vp": 0.85,
        "Ug": 0.95,
        "dUg": 0.70,
        "Pi": 1.10,
        "Vpi": 0.90,
        "Ul": 0.65,
        "dUl": 0.60,
        "E_Ugbot": 0.75,
    }
    data: dict[str, object] = {
        "refinement": refinement,
        "comparison_refinement": refinement + 1,
        "error_mode": ["adjacent-level"] * len(refinement),
        "h-min": 2.0 ** (-refinement),
        "Nv": 100 + 16 * np.arange(len(refinement)),
        "E_MBG": 2.0 ** (4.0 - 0.50 * refinement),
        "E_MBL": 2.0 ** (3.0 - 0.45 * refinement),
        "Ul_norm": 2.0 ** (2.0 - 0.35 * refinement),
    }
    for field, rate in rates.items():
        values = 2.0 ** (6.0 - rate * refinement)
        if plateau_field == field:
            values[-4:] = values[-4]
        data[field] = values
    return pd.DataFrame(data)


def _write_dataframe(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def test_build_manuscript_plots_writes_figures_and_diagnostics(monkeypatch, tmp_path) -> None:
    module = _load_module("test_plot_flowcell_1d_success", "scripts/plot_flowcell_1d.py")
    simulation_dir = tmp_path / "sim"
    figure_dir = tmp_path / "fig"
    simulation_dir.mkdir()
    figure_dir.mkdir()
    monkeypatch.setattr(module, "SIMULATION_DIR", simulation_dir)
    monkeypatch.setattr(module, "FIGURE_DIR", figure_dir)

    csv_path = simulation_dir / convergence_csv_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=10,
    )
    _write_dataframe(csv_path, _build_plot_dataframe())

    module.build_manuscript_plots(ks=(1,), N=8, refinement_min=3, refinement_max=10)

    assert (figure_dir / convergence_plot_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=10,
    )).exists()
    assert (figure_dir / convergence_bottom_velocity_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=10,
    )).exists()
    diagnostics_path = simulation_dir / convergence_fit_diagnostics_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=10,
    )
    diagnostics = pd.read_csv(diagnostics_path)
    assert set(diagnostics["field"]) == {"P", "Pi", "Vp", "Vpi", "Ug", "Ul", "dUg", "dUl", "E_Ugbot"}
    # The liquid-gradient adjacent-level diagnostic for dUl ((N^W)') is
    # intentionally suppressed because the continuous solution has
    # (N^W)' == 0 by mass conservation and the differences sit on the
    # cancellation floor. Every other primary field should still be fit.
    primary = diagnostics[diagnostics["field"] != "dUl"]
    suppressed = diagnostics[diagnostics["field"] == "dUl"]
    assert primary["fit_displayed"].all()
    assert (~primary["precision_limited"]).all()
    assert not suppressed["fit_displayed"].any()
    assert (suppressed["precision_limit_reason"] == "slope_suppressed").all()


def test_build_manuscript_plots_rejects_incomplete_ladder(monkeypatch, tmp_path) -> None:
    module = _load_module("test_plot_flowcell_1d_incomplete", "scripts/plot_flowcell_1d.py")
    simulation_dir = tmp_path / "sim"
    figure_dir = tmp_path / "fig"
    simulation_dir.mkdir()
    figure_dir.mkdir()
    monkeypatch.setattr(module, "SIMULATION_DIR", simulation_dir)
    monkeypatch.setattr(module, "FIGURE_DIR", figure_dir)

    df = _build_plot_dataframe().iloc[:3].copy()
    csv_path = simulation_dir / convergence_csv_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=10,
    )
    _write_dataframe(csv_path, df)

    with pytest.raises(ValueError, match="Expected manuscript-quality convergence data"):
        module.build_manuscript_plots(ks=(1,), N=8, refinement_min=3, refinement_max=10)


def test_build_manuscript_plots_marks_precision_limited_series(monkeypatch, tmp_path) -> None:
    module = _load_module("test_plot_flowcell_1d_plateau", "scripts/plot_flowcell_1d.py")
    simulation_dir = tmp_path / "sim"
    figure_dir = tmp_path / "fig"
    simulation_dir.mkdir()
    figure_dir.mkdir()
    monkeypatch.setattr(module, "SIMULATION_DIR", simulation_dir)
    monkeypatch.setattr(module, "FIGURE_DIR", figure_dir)

    csv_path = simulation_dir / convergence_csv_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=10,
    )
    _write_dataframe(csv_path, _build_plot_dataframe(plateau_field="P"))

    module.build_manuscript_plots(ks=(1,), N=8, refinement_min=3, refinement_max=10)

    diagnostics_path = simulation_dir / convergence_fit_diagnostics_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=10,
    )
    diagnostics = pd.read_csv(diagnostics_path)
    p_row = diagnostics.loc[diagnostics["field"] == "P"].iloc[0]
    pi_row = diagnostics.loc[diagnostics["field"] == "Pi"].iloc[0]
    assert not bool(p_row["fit_displayed"])
    assert bool(p_row["precision_limited"])
    assert str(p_row["precision_limit_reason"]).startswith("plateau@r=")
    assert bool(pi_row["fit_displayed"])
