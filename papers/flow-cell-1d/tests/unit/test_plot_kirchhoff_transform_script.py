"""Focused tests for the Kirchhoff-transform plotter."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import pytest


def _load_module():
    path = Path(__file__).resolve().parents[2] / "scripts/plot_kirchhoff_transform.py"
    spec = importlib.util.spec_from_file_location("test_plot_kirchhoff_transform", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_manuscript_transform_parameters_match_table_values() -> None:
    module = _load_module()

    params = module.manuscript_transform_parameters()

    assert params.R == pytest.approx(0.0977053791380622)
    assert params.p_gw == pytest.approx(0.03458887914673194)
    assert params.nu == pytest.approx(24.07614246994489)
    assert params.saturation_floor == pytest.approx(1.0e-8)


def test_observed_saturation_interval_reads_manuscript_csv(tmp_path) -> None:
    module = _load_module()
    simulation_dir = tmp_path / "sim"
    simulation_dir.mkdir()
    path = module.manuscript_convergence_csvs(simulation_dir)[0]
    path.write_text(
        "\n".join(
            [
                "s_min,s_max,s_out",
                "0.98,0.999,0.985",
                "0.97,1.0,0.99",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert module.observed_saturation_interval(simulation_dir) == pytest.approx((0.97, 1.0))


def test_build_kirchhoff_transform_plot_writes_png(tmp_path) -> None:
    module = _load_module()
    output_dir = tmp_path / "figures"
    simulation_dir = tmp_path / "simulations"
    output_dir.mkdir()
    simulation_dir.mkdir()

    output = module.build_kirchhoff_transform_plot(
        output_dir=output_dir,
        simulation_dir=simulation_dir,
        table_size=257,
    )

    assert output == output_dir / "kirchhoff-transform-phi-psi.png"
    assert output.exists()
    assert output.stat().st_size > 0
