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

    assert "parameter-identification-results-capped-vgm-bm0p18-sc0p15-relative-w10-final.png" in names
    assert (
        "convergence-flow-cell-varphi0.10-k=3-all-N=2-rmin=2-rmax=8-"
        "gas=capped-raw-vgm-raw-vgm-b=-0.18-raw-vgm-cap-s-c=0.15.png"
    ) in names
    assert (
        "output-flowcell-phi=0.10-k=4-unstructured-rmin=0-rmax=5-"
        "gas=capped-raw-vgm-raw-vgm-b=-0.18-raw-vgm-cap-s-c=0.15-velocity-bottom.png"
    ) in names
    assert (
        "output-flowcell-phi=0.10-k=4-unstructured-rmin=0-rmax=5-"
        "gas=capped-raw-vgm-raw-vgm-b=-0.18-raw-vgm-cap-s-c=0.15-water-derivative-norm.png"
    ) in names
    assert "kirchhoff-transform-phi-psi.png" in names
    assert len(names) == 14


def test_parameter_table_parser_accepts_clear_pressure_and_capillary_labels() -> None:
    module = _load_module()
    tex = r"""
        $K_{yy}$ & 5.7016 \\
        $P_\mathrm{F}$ & 10.5264 \\
        $P_\text{in}$ & 3.7218 \\
        $P_\text{out}$ & 1.0000 \\
        $P_\text{G}^\text{w}$ & 0.0346 \\
        $p_e/p_\mathrm{out}$ & 0.0977 \\
        $\nu$ & 24.0761 \\
        $m$ & 0.59 \\
        $b_\text{G}$ & $-0.18$ \\
        $s_\text{c}$ & 0.15 \\
        $s_\ell$ & 0.995 \\
    """

    values = module._extract_parameter_table(tex)

    assert values["K_yy"] == (5.7016, "5.7016")
    assert values["P_feed"] == (10.5264, "10.5264")
    assert values["P_w"] == (3.7218, "3.7218")
    assert values["P_atm"] == (1.0, "1.0000")
    assert values["P_gw"] == (0.0346, "0.0346")
    assert values["R"] == (0.0977, "0.0977")
    assert values["nu"] == (24.0761, "24.0761")
    assert values["raw_vgm_b"] == (-0.18, "$-0.18$")
    assert values["raw_vgm_cap_s_c"] == (0.15, "0.15")
    assert values["s_star"] == (0.995, "0.995")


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
        def build_manuscript_plots(
            *,
            ks,
            N,
            varphi,
            refinement_min,
            refinement_max,
            gas_mobility,
            lambda_g_b,
            raw_vgm_b,
            raw_vgm_cap_s_c,
        ):
            assert fake_module.SIMULATION_DIR != source_dir
            assert gas_mobility == "capped-raw-vgm"
            assert raw_vgm_b == pytest.approx(-0.18)
            assert raw_vgm_cap_s_c == pytest.approx(0.15)
            case = {
                "varphi": varphi,
                "k": ks[0],
                "N": N,
                "refinement_min": refinement_min,
                "refinement_max": refinement_max,
                "gas_mobility": gas_mobility,
                "lambda_g_b": lambda_g_b,
                "raw_vgm_b": raw_vgm_b,
                "raw_vgm_cap_s_c": raw_vgm_cap_s_c,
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
            (fake_module.FIGURE_DIR / module.convergence_water_derivative_norm_name(**case)).write_text(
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


def test_kirchhoff_transform_regeneration_uses_plot_script(monkeypatch, tmp_path) -> None:
    module = _load_module()
    simulation_dir = tmp_path / "sim"
    output_dir = tmp_path / "figures"
    simulation_dir.mkdir()
    output_dir.mkdir()
    calls = []

    def fake_load_module(_module_name: str, _path: Path):
        def build_kirchhoff_transform_plot(*, output_dir, simulation_dir):
            calls.append((output_dir, simulation_dir))
            (output_dir / module.kirchhoff_transform_plot_name()).write_text(
                "png",
                encoding="utf-8",
            )

        return SimpleNamespace(build_kirchhoff_transform_plot=build_kirchhoff_transform_plot)

    monkeypatch.setattr(module, "_load_module", fake_load_module)

    results = module._regenerate_kirchhoff_transform_figure(simulation_dir, output_dir)

    assert [result.status for result in results] == ["PASS"]
    assert calls == [(output_dir, simulation_dir)]
    assert (output_dir / "kirchhoff-transform-phi-psi.png").exists()


def test_parameter_fit_source_is_compared_to_inline_values(tmp_path) -> None:
    module = _load_module()
    simulation_dir = tmp_path / "sim"
    compare_dir = simulation_dir / "compare_to_flow_cell"
    compare_dir.mkdir(parents=True)
    (compare_dir / "fit-results-capped-vgm-bm0p18-sc0p15-relative-w10-final.csv").write_text(
        "\n".join(
            [
                "model,final_k_yy_scale,final_pi_scale,gas_term,water_term,objective",
                "capped-raw-vgm,0.732947860062,0.713111062761,0.066715664927,0.059653970795,0.726810620062",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tex = r"""
    $K^\star=0.732947860062$ and $\mathcal{Q}_\pi^\star=0.713111062761$,
    At this point, the gas term in \eqref{eq:81} is
    $0.066715664927$, the water term is $0.059653970795$, and the weighted
    objective value is $0.726810620062$.
    """

    results = module._check_parameter_fit_sources(tex, simulation_dir)

    assert [result.status for result in results] == ["PASS"]


def test_gas_profile_table_is_compared_to_profile_csv(tmp_path) -> None:
    module = _load_module()
    simulation_dir = tmp_path / "sim"
    profile_dir = simulation_dir / "model-selection" / "capped-vgm-bm0p18-sc0p15"
    profile_dir.mkdir(parents=True)
    (profile_dir / "candidate_profile.csv").write_text(
        "\n".join(
            [
                "candidate,K_star,Q_pi_star,weighted_objective,fit_objective_relative_to_baseline,production_gate_pass,production_advisory_d4_gate_pass",
                "capped-vgm-bm0p18-sc0p15,0.7329478600621666,0.7131110627608628,0.7268106200619411,1.0235860830787757,True,False",
                "baseline-rational-b0p25-vgm,0.7671489589352832,0.7140738089553609,0.710063014803617,1.0,False,True",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tex = r"""
    \begin{tabular}{lrrrrcc}
    capped VGM & 0.7329 & 0.7131 & 0.7268 & 1.0236 & pass & fail \\
    rational baseline & 0.7671 & 0.7141 & 0.7101 & 1.0000 & baseline & baseline \\
    \end{tabular}
    \label{tab:gas-profile}
    """

    results = module._check_gas_profile_table(tex, simulation_dir)

    assert [result.status for result in results] == ["PASS"]


def test_missing_gas_profile_table_is_optional(tmp_path) -> None:
    module = _load_module()
    simulation_dir = tmp_path / "sim"
    simulation_dir.mkdir()

    results = module._check_gas_profile_table("No model-selection table here.", simulation_dir)

    assert [(result.status, result.name) for result in results] == [("WARN", "gas-profile table")]


def test_convergence_smoke_checks_saturation_outlets_and_sigma(tmp_path) -> None:
    module = _load_module()
    simulation_dir = tmp_path / "sim"
    simulation_dir.mkdir()
    for name in module._expected_convergence_csvs():
        (simulation_dir / name).write_text(
            "\n".join(
                [
                    "s_min,s_max,s_out,ug_out,ul_out",
                    "0.1,0.9,0.5,2.0,3.0",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
    (simulation_dir / "sigma-min-summary-flowcell-phi=0.10-N=8-label=test.csv").write_text(
        "\n".join(
            [
                "d,N,r,min_k_sigma_min,sigma_min_star,run_label",
                "1,8,3,1e-9,2e-9,test",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    results = module._check_convergence_smoke(simulation_dir, "test")

    assert [result.status for result in results] == ["PASS"]
