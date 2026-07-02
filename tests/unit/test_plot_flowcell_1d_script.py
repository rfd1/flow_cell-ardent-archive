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

from flowcell_1d.legacy_1d_artifacts import (
    convergence_bottom_velocity_name,
    convergence_csv_name,
    convergence_fit_diagnostics_name,
    convergence_plot_name,
    convergence_water_derivative_norm_name,
)


MANUSCRIPT_GAS_NAME_KWARGS = {
    "gas_mobility": "capped-raw-vgm",
    "raw_vgm_b": -0.18,
    "raw_vgm_cap_s_c": 0.15,
}


def _load_module(module_name: str, relative_path: str):
    path = Path(__file__).resolve().parents[2] / relative_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _build_plot_dataframe(
    *,
    plateau_field: str | None = None,
    floor_field: str | None = None,
    unstable_field: str | None = None,
) -> pd.DataFrame:
    refinement = np.arange(3, 10, dtype=int)
    rates = {
        "P": 1.00,
        "Vp": 0.85,
        "Ug": 0.95,
        "dUg": 0.70,
        "Pi": 1.10,
        "Vpi": 0.90,
        "Ul": 0.65,
        "dUl": -0.60,
        "E_Ugbot": 0.75,
        "E_NN_out": 0.80,
        "E_NW_out": 0.55,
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
        if floor_field == field:
            values[-1] = 1.0e-16
        if unstable_field == field:
            local_rates = np.array([1.0, 2.1, 1.0, 2.1, 1.0, 2.1])
            values = [2.0 ** 6]
            for local_rate in local_rates:
                values.append(values[-1] / (2.0 ** local_rate))
            values = np.asarray(values, dtype=float)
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
        **MANUSCRIPT_GAS_NAME_KWARGS,
    )
    _write_dataframe(csv_path, _build_plot_dataframe())

    plot_calls: list[dict[str, object]] = []
    original_plot_series = module._plot_series

    def recording_plot_series(**kwargs):
        plot_calls.append(
            {
                "field": kwargs["field"],
                "label": kwargs["label"],
                "show_r_squared": kwargs["show_r_squared"],
            }
        )
        return original_plot_series(**kwargs)

    monkeypatch.setattr(module, "_plot_series", recording_plot_series)
    module.build_manuscript_plots(ks=(1,), N=8, refinement_min=3, refinement_max=10)

    assert (figure_dir / convergence_plot_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=10,
        **MANUSCRIPT_GAS_NAME_KWARGS,
    )).exists()
    assert (figure_dir / convergence_bottom_velocity_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=10,
        **MANUSCRIPT_GAS_NAME_KWARGS,
    )).exists()
    assert (figure_dir / convergence_water_derivative_norm_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=10,
        **MANUSCRIPT_GAS_NAME_KWARGS,
    )).exists()
    diagnostics_path = simulation_dir / convergence_fit_diagnostics_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=10,
        **MANUSCRIPT_GAS_NAME_KWARGS,
    )
    diagnostics = pd.read_csv(diagnostics_path)
    assert set(diagnostics["field"]) == {
        "P",
        "Pi",
        "Vp",
        "Vpi",
        "Ug",
        "Ul",
        "dUg",
        "E_Ugbot",
        "E_NN_out",
        "E_NW_out",
        "Ul_norm",
    }
    expected_columns = {
        "fit_status",
        "fit_window_policy",
        "r_squared",
        "rate_ci_low",
        "rate_ci_high",
        "fit_refinement_min",
        "fit_refinement_max",
        "local_rate_min",
        "local_rate_max",
        "local_rate_median",
        "full_window_fit_status",
        "full_window_num_points_fit",
        "full_window_display_rate",
        "full_window_slope_error",
        "full_window_r_squared",
        "full_window_rate_ci_low",
        "full_window_rate_ci_high",
        "full_window_fit_refinement_min",
        "full_window_fit_refinement_max",
        "full_window_local_rate_min",
        "full_window_local_rate_max",
        "full_window_local_rate_median",
    }
    assert expected_columns.issubset(diagnostics.columns)
    assert set(diagnostics["fit_window_policy"]) == {"latest_4_retained_points"}
    displayed_rows = diagnostics[diagnostics["field"] != "Ul_norm"]
    assert displayed_rows["fit_displayed"].all()
    assert (~diagnostics["precision_limited"]).all()
    assert diagnostics["r_squared"].between(0.0, 1.0).all()
    ul_norm_row = diagnostics[diagnostics["field"] == "Ul_norm"].iloc[0]
    assert not bool(ul_norm_row["fit_displayed"])
    assert int(ul_norm_row["num_points_fit"]) == 4
    assert float(ul_norm_row["fit_refinement_min"]) == 6.0
    assert float(ul_norm_row["fit_refinement_max"]) == 9.0
    assert int(ul_norm_row["full_window_num_points_fit"]) == 7
    assert float(ul_norm_row["full_window_fit_refinement_min"]) == 3.0
    assert float(ul_norm_row["full_window_fit_refinement_max"]) == 9.0

    call_by_field = {str(call["field"]): call for call in plot_calls}
    assert call_by_field["Ug"]["label"] == "$N^\\mathrm{G}$"
    assert call_by_field["Ul"]["label"] == "$N^\\mathrm{W}$"
    assert call_by_field["dUg"]["label"] == "$\\left(N^\\mathrm{G}\\right)^\\prime$"
    assert "dUl" not in call_by_field
    assert call_by_field["Ul_norm"]["label"] == "$\\left\\|\\left(N^\\mathrm{W}\\right)^\\prime\\right\\|_{L^2}$"
    assert call_by_field["E_Ugbot"]["label"] == "$N^\\mathrm{G}(0)$"
    assert call_by_field["P"]["show_r_squared"] is True
    assert call_by_field["Ug"]["show_r_squared"] is True
    assert call_by_field["dUg"]["show_r_squared"] is True
    assert call_by_field["Ul_norm"]["show_r_squared"] is False
    assert call_by_field["E_Ugbot"]["show_r_squared"] is True


def test_build_manuscript_plots_threads_capped_vgm_filename_parameters(monkeypatch, tmp_path) -> None:
    module = _load_module("test_plot_flowcell_1d_capped_vgm", "scripts/plot_flowcell_1d.py")
    simulation_dir = tmp_path / "sim"
    figure_dir = tmp_path / "fig"
    simulation_dir.mkdir()
    figure_dir.mkdir()
    monkeypatch.setattr(module, "SIMULATION_DIR", simulation_dir)
    monkeypatch.setattr(module, "FIGURE_DIR", figure_dir)

    kwargs = {
        "varphi": 0.10,
        "k": 1,
        "N": 8,
        "refinement_min": 3,
        "refinement_max": 10,
        "gas_mobility": "capped-raw-vgm",
        "raw_vgm_b": -0.18,
        "raw_vgm_cap_s_c": 0.15,
    }
    _write_dataframe(simulation_dir / convergence_csv_name(**kwargs), _build_plot_dataframe())

    module.build_manuscript_plots(
        ks=(1,),
        N=8,
        refinement_min=3,
        refinement_max=10,
        gas_mobility="capped-raw-vgm",
        raw_vgm_b=-0.18,
        raw_vgm_cap_s_c=0.15,
    )

    assert (figure_dir / convergence_plot_name(**kwargs)).exists()
    assert (figure_dir / convergence_bottom_velocity_name(**kwargs)).exists()
    assert (figure_dir / convergence_water_derivative_norm_name(**kwargs)).exists()
    assert (simulation_dir / convergence_fit_diagnostics_name(**kwargs)).exists()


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
        **MANUSCRIPT_GAS_NAME_KWARGS,
    )
    _write_dataframe(csv_path, df)

    with pytest.raises(ValueError, match="Expected manuscript-quality convergence data"):
        module.build_manuscript_plots(ks=(1,), N=8, refinement_min=3, refinement_max=10)


def test_parameter_identification_plot_uses_humid_gas_label_and_excludes_singleton() -> None:
    module = _load_module(
        "test_compare_legacy_1d_groups",
        "experiments/compare_to_flow_cell/compare_legacy_1d.py",
    )
    df = pd.DataFrame(
        {
            "Pw (psig)": [6.0, 63.5, 63.5, 63.5, 42.0, 42.0, 42.0, 21.75, 21.75, 21.75],
        }
    )
    gas = pd.Series(np.arange(len(df), dtype=float), index=df.index)
    water = pd.Series(np.arange(len(df), dtype=float) + 100.0, index=df.index)

    replicates, summary = module._calibration_groups(df, gas, water)

    assert module.GAS_AXIS_LABEL.startswith("Total humid gas")
    assert module.PRESSURE_AXIS_LABEL == "Water inlet gauge pressure (psig)"
    assert len(replicates) == 9
    assert len(summary) == 3
    assert 6.0 not in set(replicates["Pw_psig"])
    assert summary["Pw_psig"].tolist() == [63.5, 42.0, 21.75]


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
        **MANUSCRIPT_GAS_NAME_KWARGS,
    )
    _write_dataframe(csv_path, _build_plot_dataframe(plateau_field="P"))

    module.build_manuscript_plots(ks=(1,), N=8, refinement_min=3, refinement_max=10)

    diagnostics_path = simulation_dir / convergence_fit_diagnostics_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=10,
        **MANUSCRIPT_GAS_NAME_KWARGS,
    )
    diagnostics = pd.read_csv(diagnostics_path)
    p_row = diagnostics.loc[diagnostics["field"] == "P"].iloc[0]
    pi_row = diagnostics.loc[diagnostics["field"] == "Pi"].iloc[0]
    assert bool(p_row["fit_displayed"])
    assert bool(p_row["precision_limited"])
    assert str(p_row["precision_limit_reason"]).startswith("plateau@r=")
    assert "precision_limited" in str(p_row["fit_status"])
    assert "few_points" in str(p_row["fit_status"])
    assert bool(pi_row["fit_displayed"])


def test_fit_refinement_series_defaults_to_latest_four_retained_points() -> None:
    module = _load_module("test_plot_flowcell_1d_latest_four_fit", "scripts/plot_flowcell_1d.py")
    refinement = np.arange(3, 10, dtype=float)
    values = 2.0 ** (8.0 - 0.5 * refinement)
    values[-4:] = 2.0 ** (8.0 - 1.25 * refinement[-4:])

    decision = module._fit_refinement_series(refinement, values)

    assert decision.fit_displayed
    assert decision.num_points_fit == 4
    assert decision.fit_refinement_min == 6.0
    assert decision.fit_refinement_max == 9.0
    assert decision.full_window_num_points_fit == 7
    assert decision.full_window_fit_refinement_min == 3.0
    assert decision.full_window_fit_refinement_max == 9.0
    assert decision.display_rate == pytest.approx(1.25)
    assert decision.full_window_display_rate != pytest.approx(decision.display_rate)


def test_fit_refinement_series_selects_latest_four_after_precision_trimming() -> None:
    module = _load_module("test_plot_flowcell_1d_latest_four_after_trim", "scripts/plot_flowcell_1d.py")
    refinement = np.arange(3, 10, dtype=float)
    values = 2.0 ** (8.0 - refinement)
    values[-1] = 1.0e-16

    decision = module._fit_refinement_series(refinement, values)

    assert decision.fit_displayed
    assert decision.precision_limited
    assert str(decision.precision_limit_reason).startswith("abs_floor@r=9")
    assert decision.num_points_fit == 4
    assert decision.fit_refinement_min == 5.0
    assert decision.fit_refinement_max == 8.0
    assert decision.full_window_num_points_fit == 6
    assert decision.full_window_fit_refinement_min == 3.0
    assert decision.full_window_fit_refinement_max == 8.0


def test_build_manuscript_plots_trims_terminal_precision_floor(monkeypatch, tmp_path) -> None:
    module = _load_module("test_plot_flowcell_1d_floor_trim", "scripts/plot_flowcell_1d.py")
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
        **MANUSCRIPT_GAS_NAME_KWARGS,
    )
    _write_dataframe(csv_path, _build_plot_dataframe(floor_field="P"))

    module.build_manuscript_plots(ks=(1,), N=8, refinement_min=3, refinement_max=10)

    diagnostics_path = simulation_dir / convergence_fit_diagnostics_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=10,
        **MANUSCRIPT_GAS_NAME_KWARGS,
    )
    diagnostics = pd.read_csv(diagnostics_path)
    p_row = diagnostics.loc[diagnostics["field"] == "P"].iloc[0]
    assert bool(p_row["fit_displayed"])
    assert bool(p_row["precision_limited"])
    assert "precision_limited" in str(p_row["fit_status"])
    assert "trimmed" in str(p_row["fit_status"])
    assert str(p_row["precision_limit_reason"]).startswith("abs_floor@r=")
    assert int(p_row["num_points_fit"]) == 4
    assert int(p_row["full_window_num_points_fit"]) == 6
    assert 0.0 <= float(p_row["r_squared"]) <= 1.0


def test_build_manuscript_plots_reports_unstable_local_rates(monkeypatch, tmp_path) -> None:
    module = _load_module("test_plot_flowcell_1d_unstable", "scripts/plot_flowcell_1d.py")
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
        **MANUSCRIPT_GAS_NAME_KWARGS,
    )
    _write_dataframe(csv_path, _build_plot_dataframe(unstable_field="P"))

    module.build_manuscript_plots(ks=(1,), N=8, refinement_min=3, refinement_max=10)

    diagnostics_path = simulation_dir / convergence_fit_diagnostics_name(
        varphi=0.10,
        k=1,
        N=8,
        refinement_min=3,
        refinement_max=10,
        **MANUSCRIPT_GAS_NAME_KWARGS,
    )
    diagnostics = pd.read_csv(diagnostics_path)
    p_row = diagnostics.loc[diagnostics["field"] == "P"].iloc[0]
    assert bool(p_row["fit_displayed"])
    assert "unstable_local_rates" in str(p_row["fit_status"])
    assert float(p_row["local_rate_max"]) - float(p_row["local_rate_min"]) > 1.0


def test_build_manuscript_plots_omits_r_squared_annotations_for_high_degrees(
    monkeypatch,
    tmp_path,
) -> None:
    module = _load_module("test_plot_flowcell_1d_high_degree_annotations", "scripts/plot_flowcell_1d.py")
    simulation_dir = tmp_path / "sim"
    figure_dir = tmp_path / "fig"
    simulation_dir.mkdir()
    figure_dir.mkdir()
    monkeypatch.setattr(module, "SIMULATION_DIR", simulation_dir)
    monkeypatch.setattr(module, "FIGURE_DIR", figure_dir)

    csv_path = simulation_dir / convergence_csv_name(
        varphi=0.10,
        k=3,
        N=8,
        refinement_min=3,
        refinement_max=10,
        **MANUSCRIPT_GAS_NAME_KWARGS,
    )
    _write_dataframe(csv_path, _build_plot_dataframe())

    plot_calls: list[dict[str, object]] = []
    original_plot_series = module._plot_series

    def recording_plot_series(**kwargs):
        plot_calls.append(
            {
                "field": kwargs["field"],
                "show_r_squared": kwargs["show_r_squared"],
            }
        )
        return original_plot_series(**kwargs)

    monkeypatch.setattr(module, "_plot_series", recording_plot_series)

    module.build_manuscript_plots(ks=(3,), N=8, refinement_min=3, refinement_max=10)

    assert plot_calls
    assert not any(bool(call["show_r_squared"]) for call in plot_calls)
