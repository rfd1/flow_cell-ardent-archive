"""Unit coverage for the flow-cell-1D manuscript artifact verifier."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


def _load_module():
    path = Path(__file__).resolve().parents[2] / "scripts/verify_manuscript_artifacts.py"
    spec = importlib.util.spec_from_file_location("test_verify_manuscript_artifacts_module", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_expected_generated_names_match_current_manuscript_contract() -> None:
    module = _load_module()

    names = module._expected_generated_pngs()

    assert "parameter-identification-results-rational-relative-w10-final.png" in names
    assert "convergence-flow-cell-varphi0.10-k=3-all-N=2-rmin=2-rmax=8-lambda-g-b=0.25.png" in names
    assert "output-flowcell-phi=0.10-k=4-unstructured-rmin=0-rmax=5-lambda-g-b=0.25-velocity-bottom.png" in names
    assert len(names) == 9


def test_sigma_table_parser_reads_scientific_notation() -> None:
    module = _load_module()
    tex = r"""
        1 & 8 & 3 & 24 & $1.12\times 10^{-7}$ & $7.31\times 10^{-8}$ \\
        4 & 8 & 0 & 17 & $1.26\times 10^{-7}$ & $1.26\times 10^{-7}$ \\
    """

    rows = module._extract_sigma_table(tex)

    assert rows[(1, 8, 3)]["newton_iterations"] == 24
    assert rows[(1, 8, 3)]["sigma_min_star"] == pytest.approx(1.12e-7)
    assert rows[(1, 8, 3)]["min_k_sigma_min"] == pytest.approx(7.31e-8)
    assert rows[(4, 8, 0)]["newton_iterations"] == 17


def test_convergence_regeneration_uses_scratch_simulation_dir(monkeypatch, tmp_path) -> None:
    module = _load_module()
    source_dir = tmp_path / "source"
    output_dir = tmp_path / "figures"
    source_dir.mkdir()
    output_dir.mkdir()

    for name in module._expected_convergence_csvs():
        (source_dir / name).write_text("refinement,comparison_refinement,error_mode\n", encoding="utf-8")

    def fake_load_module(_module_name: str, _path: Path):
        def build_manuscript_plots(*, ks, N, varphi, refinement_min, refinement_max, gas_mobility, lambda_g_b):
            assert fake_module.SIMULATION_DIR != source_dir
            case = {
                "varphi": varphi,
                "k": ks[0],
                "N": N,
                "refinement_min": refinement_min,
                "refinement_max": refinement_max,
                "gas_mobility": gas_mobility,
                "lambda_g_b": lambda_g_b,
            }
            (fake_module.SIMULATION_DIR / module.convergence_fit_diagnostics_name(**case)).write_text(
                "field,display_rate\n",
                encoding="utf-8",
            )
            (fake_module.FIGURE_DIR / module.convergence_plot_name(**case)).write_text("png", encoding="utf-8")
            (fake_module.FIGURE_DIR / module.convergence_bottom_velocity_name(**case)).write_text(
                "png",
                encoding="utf-8",
            )

        fake_module = SimpleNamespace(
            SIMULATION_DIR=Path("unset"),
            FIGURE_DIR=Path("unset"),
            build_manuscript_plots=build_manuscript_plots,
        )
        return fake_module

    monkeypatch.setattr(module, "_load_module", fake_load_module)

    results = module._regenerate_convergence_figures(source_dir, output_dir)

    assert [result.status for result in results] == ["PASS"]
    assert not list(source_dir.glob("*fit-diagnostics.csv"))


def test_parameter_fit_source_is_compared_to_inline_values(tmp_path) -> None:
    module = _load_module()
    simulation_dir = tmp_path / "sim"
    compare_dir = simulation_dir / "compare_to_flow_cell"
    compare_dir.mkdir(parents=True)
    (compare_dir / "fit-results-relative-w10-final.csv").write_text(
        "\n".join(
            [
                "model,final_k_yy_scale,final_pi_scale,gas_term,water_term,objective",
                "rational,0.767916693882,0.713415360447,0.066915356420,0.047451873366,0.716605437568",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tex = r"""
    $K^\star=0.767916693882$ and $\Pi^\star=0.713415360447$,
    At this point, the gas term in \eqref{eq:81} is
    $0.066915356420$, the water term is $0.047451873366$, and the weighted
    objective value is $0.716605437568$.
    """

    results = module._check_parameter_fit_sources(tex, simulation_dir)

    assert [result.status for result in results] == ["PASS"]
