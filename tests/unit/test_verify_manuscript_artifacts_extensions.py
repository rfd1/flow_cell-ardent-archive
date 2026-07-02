"""Unit coverage for the frozen-linearization and admissibility verifier extensions."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


def _load_module():
    path = Path(__file__).resolve().parents[2] / "scripts/verify_manuscript_artifacts.py"
    spec = importlib.util.spec_from_file_location(
        "test_verify_manuscript_artifacts_extensions_module", path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_sigma_table_parser_reads_appended_frozen_columns() -> None:
    module = _load_module()
    tex = r"""
        1 & 8 & 3 & 22 & $1.24\times 10^{-7}$ & $6.31\times 10^{-8}$ & $1.90\times 10^{-7}$ & $5.78\times 10^{3}$ & 113.1 \\
        1 & 8 & 4 & 2 & $4.17\times 10^{-8}$ & $3.52\times 10^{-8}$ & $4.79\times 10^{-8}$ & $5.81\times 10^{3}$ & -- \\
    """

    rows = module._extract_sigma_table(tex)

    assert rows[(1, 8, 3)]["newton_iterations"] == 22
    assert rows[(1, 8, 3)]["sigma_min_star"] == pytest.approx(1.24e-7)
    assert rows[(1, 8, 3)]["min_k_sigma_min"] == pytest.approx(6.31e-8)
    assert rows[(1, 8, 3)]["sigma_min_A0_star"] == pytest.approx(1.90e-7)
    assert rows[(1, 8, 3)]["E_norm_star"] == pytest.approx(5.78e3)
    assert rows[(1, 8, 3)]["rho_star"] == pytest.approx(113.1)
    assert rows[(1, 8, 4)]["rho_star"] is None


def test_sigma_table_parser_still_reads_legacy_six_column_rows() -> None:
    module = _load_module()
    tex = r"""
        4 & 8 & 0 & 17 & $1.26\times 10^{-7}$ & $1.26\times 10^{-7}$ \\
    """

    rows = module._extract_sigma_table(tex)

    assert rows[(4, 8, 0)]["newton_iterations"] == 17
    assert rows[(4, 8, 0)]["sigma_min_star"] == pytest.approx(1.26e-7)
    assert "sigma_min_A0_star" not in rows[(4, 8, 0)]
    assert "rho_star" not in rows[(4, 8, 0)]


def _write_sigma_summary(simulation_dir: Path, rho_values: tuple[str, str]) -> None:
    (simulation_dir / "sigma-min-summary-flowcell-phi=0.10-N=8-label=test.csv").write_text(
        "\n".join(
            [
                "d,N,r,newton_iterations,sigma_min_star,min_k_sigma_min,"
                "sigma_min_A0_star,perturbation_norm_star,"
                "picard_coupling_spectral_radius_star,run_label",
                f"1,8,3,22,1.24e-7,6.31e-8,1.90e-7,5.78e3,{rho_values[0]},test",
                f"1,8,4,2,4.17e-8,3.52e-8,4.79e-8,5.81e3,{rho_values[1]},test",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


SIGMA_TEX = r"""
    1 & 8 & 3 & 22 & $1.24\times 10^{-7}$ & $6.31\times 10^{-8}$ & $1.90\times 10^{-7}$ & $5.78\times 10^{3}$ & 113.1 \\
    1 & 8 & 4 & 2 & $4.17\times 10^{-8}$ & $3.52\times 10^{-8}$ & $4.79\times 10^{-8}$ & $5.81\times 10^{3}$ & -- \\
"""


def test_sigma_table_check_compares_frozen_columns_and_rho(tmp_path) -> None:
    module = _load_module()
    simulation_dir = tmp_path / "sim"
    simulation_dir.mkdir()
    _write_sigma_summary(simulation_dir, ("113.12", ""))

    results = module._check_sigma_table(SIGMA_TEX, simulation_dir, "test")

    assert [result.status for result in results] == ["PASS"]


def test_sigma_table_check_fails_when_dash_hides_a_measured_rho(tmp_path) -> None:
    module = _load_module()
    simulation_dir = tmp_path / "sim"
    simulation_dir.mkdir()
    _write_sigma_summary(simulation_dir, ("113.12", "119.5"))

    results = module._check_sigma_table(SIGMA_TEX, simulation_dir, "test")

    assert any(result.status == "FAIL" for result in results)
    assert any("rho printed as --" in result.detail for result in results)


def test_sigma_table_check_fails_when_frozen_columns_disagree(tmp_path) -> None:
    module = _load_module()
    simulation_dir = tmp_path / "sim"
    simulation_dir.mkdir()
    (simulation_dir / "sigma-min-summary-flowcell-phi=0.10-N=8-label=test.csv").write_text(
        "\n".join(
            [
                "d,N,r,newton_iterations,sigma_min_star,min_k_sigma_min,"
                "sigma_min_A0_star,perturbation_norm_star,"
                "picard_coupling_spectral_radius_star,run_label",
                "1,8,3,22,1.24e-7,6.31e-8,2.50e-7,5.78e3,113.12,test",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tex = r"""
        1 & 8 & 3 & 22 & $1.24\times 10^{-7}$ & $6.31\times 10^{-8}$ & $1.90\times 10^{-7}$ & $5.78\times 10^{3}$ & 113.1 \\
    """

    results = module._check_sigma_table(tex, simulation_dir, "test")

    assert any(
        result.status == "FAIL" and "sigma_min_A0_star" in result.detail
        for result in results
    )


def test_admissibility_row_parser_reads_plain_scientific_and_percent_cells() -> None:
    module = _load_module()
    block = r"""
        1 & 8 & 3 & $0.9790$ & $5.84\times 10^{-5}$ & $1.0118$ & $0.0023$ & $100.7$ & $-2.38\%$ \\
        4 & 8 & 4 & $0.9783$ & $2.67\times 10^{-13}$ & $0.9654$ & $1.06\times 10^{-11}$ & $100.0$ & $-2.52\%$ \\
    """

    rows = module._extract_admissibility_table(block)

    first = rows[(1, 8, 3)]
    assert first["smin"][0] == pytest.approx(0.9790)
    assert first["one_minus_smax"][0] == pytest.approx(5.84e-5)
    assert first["one_minus_smax"][1] == pytest.approx(0.5e-2 * 1.0e-5)
    assert first["pressure_gap"][0] == pytest.approx(1.0118)
    assert first["gas_floor"][0] == pytest.approx(0.0023)
    assert first["water_floor"][0] == pytest.approx(100.7)
    assert first["water_floor"][1] == pytest.approx(0.05)
    assert first["defect"][0] == pytest.approx(-2.38)
    last = rows[(4, 8, 4)]
    assert last["one_minus_smax"][0] == pytest.approx(2.67e-13)
    assert last["gas_floor"][0] == pytest.approx(1.06e-11)


def _write_admissibility_sources(module, simulation_dir: Path) -> list[tuple[int, int, int]]:
    header = (
        "refinement,s_min,s_max,pressure_gap_min,gas_weight_min_dense,"
        "water_weight_min_dense,dry_nitrogen_balance_defect_relative"
    )
    keys: list[tuple[int, int, int]] = []
    for case in module.CONVERGENCE_CASES:
        name = module.convergence_csv_name(
            varphi=0.10,
            k=case.degree,
            N=case.N,
            refinement_min=case.refinement_min,
            refinement_max=case.refinement_max,
            gas_mobility=module.MANUSCRIPT_GAS_MOBILITY,
            lambda_g_b=module.MANUSCRIPT_LAMBDA_G_B,
            raw_vgm_b=module.MANUSCRIPT_RAW_VGM_B,
            raw_vgm_cap_s_c=module.MANUSCRIPT_RAW_VGM_CAP_S_C,
        )
        (simulation_dir / name).write_text(
            "\n".join(
                [
                    header,
                    f"{case.refinement_min},0.979039,0.9999416,1.011782,"
                    "0.002311,100.702986,-0.023789",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        keys.append((case.degree, case.N, case.refinement_min))
    return keys


def test_admissibility_table_check_compares_convergence_csvs(tmp_path) -> None:
    module = _load_module()
    simulation_dir = tmp_path / "sim"
    simulation_dir.mkdir()
    keys = _write_admissibility_sources(module, simulation_dir)
    rows = "\n".join(
        rf"{d} & {N} & {r} & $0.9790$ & $5.84\times 10^{{-5}}$ & $1.0118$ & "
        rf"$0.0023$ & $100.7$ & $-2.38\%$ \\"
        for d, N, r in keys
    )
    tex = (
        "\\begin{tabular}{ccccccccc}\n"
        + rows
        + "\n\\end{tabular}\n\\label{tab:admissibility-margins}\n"
    )

    results = module._check_admissibility_table(tex, simulation_dir)

    assert [result.status for result in results] == ["PASS"]


def test_admissibility_table_check_flags_value_mismatch(tmp_path) -> None:
    module = _load_module()
    simulation_dir = tmp_path / "sim"
    simulation_dir.mkdir()
    keys = _write_admissibility_sources(module, simulation_dir)
    rows = []
    for index, (d, N, r) in enumerate(keys):
        pgap = "$1.5000$" if index == 0 else "$1.0118$"
        rows.append(
            rf"{d} & {N} & {r} & $0.9790$ & $5.84\times 10^{{-5}}$ & {pgap} & "
            rf"$0.0023$ & $100.7$ & $-2.38\%$ \\"
        )
    tex = (
        "\\begin{tabular}{ccccccccc}\n"
        + "\n".join(rows)
        + "\n\\end{tabular}\n\\label{tab:admissibility-margins}\n"
    )

    results = module._check_admissibility_table(tex, simulation_dir)

    assert any(
        result.status == "FAIL" and "pressure_gap" in result.detail
        for result in results
    )


def test_parameter_table_parser_reads_curvature_rows() -> None:
    module = _load_module()
    tex = r"""
        $s_\ell$ & 0.995 \\
        $M_1$ & 5000 \\
        $M_2$ & 10000 \\
    """

    values = module._extract_parameter_table(tex)

    assert values["vgm_M1"] == (5000.0, "5000")
    assert values["vgm_M2"] == (10000.0, "10000")
    assert values["s_star"] == (0.995, "0.995")


def test_regularization_sensitivity_check_skips_when_files_absent(tmp_path) -> None:
    module = _load_module()
    simulation_dir = tmp_path / "sim"
    simulation_dir.mkdir()

    results = module._check_regularization_sensitivity("", simulation_dir)

    assert [result.status for result in results] == ["PASS"]
    assert "skipped" in results[0].detail


def test_regularization_sensitivity_check_validates_summary_when_present(tmp_path) -> None:
    module = _load_module()
    simulation_dir = tmp_path / "sim"
    simulation_dir.mkdir()
    (simulation_dir / module.REGULARIZATION_SENSITIVITY_SWEEP_CSV.name).write_text(
        "config_id,refinement\nbaseline,3\n",
        encoding="utf-8",
    )
    header = ",".join(module.REGULARIZATION_SENSITIVITY_SUMMARY_COLUMNS)
    rows = [
        f"config-{index},0.15,0.995,5000.0,10000.0,0.0,0.0,1,True"
        for index in range(9)
    ]
    (simulation_dir / module.REGULARIZATION_SENSITIVITY_SUMMARY_CSV.name).write_text(
        "\n".join([header, *rows]) + "\n",
        encoding="utf-8",
    )

    results = module._check_regularization_sensitivity("", simulation_dir)

    assert [result.status for result in results] == ["PASS"]
    assert "9 configuration rows" in results[0].detail


def test_regularization_sensitivity_check_fails_on_short_summary(tmp_path) -> None:
    module = _load_module()
    simulation_dir = tmp_path / "sim"
    simulation_dir.mkdir()
    (simulation_dir / module.REGULARIZATION_SENSITIVITY_SWEEP_CSV.name).write_text(
        "config_id,refinement\nbaseline,3\n",
        encoding="utf-8",
    )
    header = ",".join(module.REGULARIZATION_SENSITIVITY_SUMMARY_COLUMNS)
    (simulation_dir / module.REGULARIZATION_SENSITIVITY_SUMMARY_CSV.name).write_text(
        header + "\nbaseline,0.15,0.995,5000.0,10000.0,0.0,0.0,1,True\n",
        encoding="utf-8",
    )

    results = module._check_regularization_sensitivity("", simulation_dir)

    assert [result.status for result in results] == ["FAIL"]


def test_vgm_regularization_defaults_match_manuscript_constants() -> None:
    module = _load_module()

    results = module._check_vgm_regularization_defaults()

    assert [result.status for result in results] == ["PASS"]
    assert module.MANUSCRIPT_VGM_M1 == 5000.0
    assert module.MANUSCRIPT_VGM_M2 == 10000.0
    assert module.MANUSCRIPT_VGM_SC == 0.995
