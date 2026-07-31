"""Verify manuscript_tipm figures, SI figures, and inline data.

This script is intentionally non-solving.  It checks the artifacts used by
``submission/manuscript_tipm.tex`` and ``latex/supplementary_information.tex``
against the current plot/code contracts and, when source CSVs are available,
regenerates the plot-only figures into a temporary directory and compares the
rendered pixels against the manuscript and SI figures.

Typical usage after a full manuscript run:

    python scripts/verify_manuscript_artifacts.py

Usage against an isolated run directory:

    python scripts/verify_manuscript_artifacts.py \
        --simulation-dir artifacts/experiments/RUN/simulations/flow-cell-1d \
        --sigma-label manuscript-kirchhoff-capped-vgm-bm0p18-sc0p15-phi010
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import importlib.util
import math
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Iterable

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_1d.legacy_1d_artifacts import (  # noqa: E402
    compare_figure_name,
    convergence_bottom_velocity_name,
    convergence_csv_name,
    convergence_fit_diagnostics_name,
    convergence_plot_name,
    convergence_water_derivative_norm_name,
    kirchhoff_transform_plot_name,
)
from flowcell_1d.kirchhoff_transform import KirchhoffTransform  # noqa: E402
from flowcell_1d.units import (  # noqa: E402
    GPU_to_SI,
    R_SI_UNITS,
    bar_to_Pa,
    celcius_to_kelvin,
    inches_to_meters,
    mil_to_meters,
    psig_to_Pa,
)


@dataclass(frozen=True)
class ConvergenceCase:
    degree: int
    N: int
    refinement_min: int
    refinement_max: int


@dataclass(frozen=True)
class CheckResult:
    status: str
    name: str
    detail: str


CONVERGENCE_CASES = (
    ConvergenceCase(degree=1, N=8, refinement_min=3, refinement_max=10),
    ConvergenceCase(degree=2, N=8, refinement_min=1, refinement_max=8),
    ConvergenceCase(degree=3, N=2, refinement_min=2, refinement_max=8),
    ConvergenceCase(degree=4, N=8, refinement_min=0, refinement_max=5),
)

MANUSCRIPT_GAS_MOBILITY = "capped-raw-vgm"
MANUSCRIPT_LAMBDA_G_B = -0.1
MANUSCRIPT_RAW_VGM_B = -0.18
MANUSCRIPT_RAW_VGM_CAP_S_C = 0.15
MANUSCRIPT_SATURATION_FLOOR = 1.0e-8
MANUSCRIPT_VGM_M1 = 5000.0
MANUSCRIPT_VGM_M2 = 10000.0
MANUSCRIPT_VGM_SC = 0.995
PARAMETER_MODEL = "capped-raw-vgm"
PARAMETER_CANDIDATE = "capped-vgm-bm0p18-sc0p15"
PARAMETER_RESULTS_CSV = Path("compare_to_flow_cell/results-capped-vgm-bm0p18-sc0p15-relative-w10-final.csv")
PARAMETER_FIT_BASENAMES = (
    "fit-results-capped-vgm-bm0p18-sc0p15-relative-w10-final.csv",
)
PARAMETER_FIGURE = compare_figure_name(PARAMETER_RESULTS_CSV)
MODEL_SELECTION_PROFILE_CSV = Path("model-selection/capped-vgm-bm0p18-sc0p15/candidate_profile.csv")
REGULARIZATION_SENSITIVITY_SWEEP_CSV = Path(
    "regularization-sensitivity-capped-vgm-bm0p18-sc0p15-w10.csv"
)
REGULARIZATION_SENSITIVITY_SUMMARY_CSV = Path(
    "regularization-sensitivity-summary-capped-vgm-bm0p18-sc0p15-w10.csv"
)
REGULARIZATION_SENSITIVITY_SUMMARY_COLUMNS = (
    "config_id",
    "s_c",
    "s_ell",
    "M1",
    "M2",
    "max_abs_rel_dQG",
    "max_abs_rel_dQL",
    "worst_condition_index",
    "all_converged",
)
REGULARIZATION_SENSITIVITY_MIN_ROWS = 9
STATIC_GRAPHICS = frozenset({"flow-cell-sketch.png"})


def _load_module(module_name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _default_value_map(function: ast.FunctionDef) -> dict[str, object]:
    defaults = [None] * (len(function.args.args) - len(function.args.defaults))
    defaults.extend(function.args.defaults)
    values: dict[str, object] = {}
    for arg, default in zip(function.args.args, defaults):
        if arg.arg == "self" or default is None:
            continue
        values[arg.arg] = ast.literal_eval(default)
    return values


def _parameter_defaults_from_ast() -> dict[str, object]:
    tree = ast.parse((PROJECT_ROOT / "src/flowcell_1d/flow_cell.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Parameters":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    return _default_value_map(item)
    raise RuntimeError("Could not find Parameters.__init__ defaults")


def _vgm_defaults_from_ast() -> dict[str, object]:
    tree = ast.parse((PROJECT_ROOT / "src/flowcell_1d/van_genuchten_m.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "VGM_Expressions":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    return _default_value_map(item)
    raise RuntimeError("Could not find VGM_Expressions.__init__ defaults")


def _get_p_wg(T: float) -> float:
    # Mirrors flow_cell.get_p_wg without importing the DOLFINx-dependent module.
    return 875278.0 - 5958.08 * T + 10.18 * T * T


def _current_parameter_values() -> dict[str, float]:
    try:
        from flowcell_1d.flow_cell import Parameters  # type: ignore

        params = Parameters()
        params.scale()
        values = {
            "K_yy": float(params.K_yy),
            "P_feed": float(params.P_feed),
            "P_w": float(params.P_w),
            "P_atm": float(params.P_atm),
            "P_gw": float(params.P_gw),
            "R": float(params.R),
            "nu": float(params.v),
            "m": float(params.m),
        }
    except ModuleNotFoundError:
        defaults = _parameter_defaults_from_ast()
        p_f = psig_to_Pa(float(defaults["p_f__psig"]))
        p_w = psig_to_Pa(float(defaults["p_w__psig"]))
        p_atm = psig_to_Pa(float(defaults["p_atm__psig"]))
        p_ref = p_atm
        T = celcius_to_kelvin(20.0)
        d_f = p_ref / (R_SI_UNITS * T)
        pi = GPU_to_SI(131.3)
        h = 2.0 * mil_to_meters(12.0)
        l_y = inches_to_meters(30.0)
        values = {
            "K_yy": p_ref * h * float(defaults["k_yy"]) / (
                R_SI_UNITS * T * 1.81e-5 * l_y * l_y * pi
            ),
            "P_feed": p_f / p_ref,
            "P_w": p_w / p_ref,
            "P_atm": p_atm / p_ref,
            "P_gw": _get_p_wg(T) / p_ref,
            "R": bar_to_Pa(float(defaults["r_bar"])) / p_ref,
            "nu": (1.81e-5 / d_f) / (1.0e-3 / 55300.0),
            "m": float(defaults["m"]),
        }
        del d_f

    vgm_defaults = _vgm_defaults_from_ast()
    values["varphi"] = 0.1
    values["s_star"] = float(vgm_defaults["sc"])
    values["raw_vgm_b"] = float(MANUSCRIPT_RAW_VGM_B)
    values["raw_vgm_cap_s_c"] = float(MANUSCRIPT_RAW_VGM_CAP_S_C)
    values["vgm_M1"] = float(MANUSCRIPT_VGM_M1)
    values["vgm_M2"] = float(MANUSCRIPT_VGM_M2)
    return values


def _current_nu_value() -> float:
    try:
        from flowcell_1d.flow_cell import Parameters  # type: ignore

        params = Parameters()
        params.scale()
        return float(params.v)
    except ModuleNotFoundError:
        defaults = _parameter_defaults_from_ast()
        p_atm = psig_to_Pa(float(defaults["p_atm__psig"]))
        p_ref = p_atm
        T = celcius_to_kelvin(20.0)
        d_f = p_ref / (R_SI_UNITS * T)
        return (1.81e-5 / d_f) / (1.0e-3 / 55300.0)


def _check_kirchhoff_admissible_interval_certificate() -> list[CheckResult]:
    values = _current_parameter_values()
    try:
        transform = KirchhoffTransform(
            a=0.5,
            b=0.5,
            m=values["m"],
            R=values["R"],
            p_gw=values["P_gw"],
            nu=_current_nu_value(),
            saturation_floor=MANUSCRIPT_SATURATION_FLOOR,
            gas_mobility=PARAMETER_MODEL,
            corey_b=MANUSCRIPT_LAMBDA_G_B,
            raw_vgm_b=MANUSCRIPT_RAW_VGM_B,
            raw_vgm_cap_s_c=MANUSCRIPT_RAW_VGM_CAP_S_C,
            cgw_gradient_model="full",
        )
    except Exception as exc:
        return [
            CheckResult(
                "FAIL",
                "Kirchhoff admissible interval certificate",
                f"manuscript transform failed admissible-interval certification: {exc}",
            )
        ]

    certificate = transform.spline_certificate
    if not np.isfinite(transform.phi_floor) or not np.isfinite(transform.phi_top):
        return [
            CheckResult(
                "FAIL",
                "Kirchhoff admissible interval certificate",
                "tabulated Phi interval has non-finite endpoints",
            )
        ]
    return [
        CheckResult(
            "PASS",
            "Kirchhoff admissible interval certificate",
            (
                f"Phi interval=[{transform.phi_floor:.6g}, {transform.phi_top:.6g}], "
                f"spline min saturation={certificate.min_saturation:.6g}, "
                f"spline min derivative={certificate.min_derivative:.6g}"
            ),
        )
    ]


def _parse_graphicspath(tex: str, tex_dir: Path) -> list[Path]:
    match = re.search(r"\\graphicspath\{(?P<body>(?:\{[^{}]+\})+)\}", tex)
    if not match:
        return [tex_dir]
    paths = re.findall(r"\{([^{}]+)\}", match.group("body"))
    return [(tex_dir / path).resolve() for path in paths]


def _parse_includegraphics(tex: str) -> list[tuple[int, str]]:
    pattern = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{(?P<name>[^{}]+)\}")
    includes: list[tuple[int, str]] = []
    for match in pattern.finditer(tex):
        line = tex.count("\n", 0, match.start()) + 1
        includes.append((line, match.group("name")))
    return includes


def _resolve_graphic(name: str, search_paths: Iterable[Path]) -> Path | None:
    candidate = Path(name)
    suffixes = ("", ".png", ".pdf", ".jpg", ".jpeg") if candidate.suffix == "" else ("",)
    for root in search_paths:
        for suffix in suffixes:
            path = root / f"{name}{suffix}"
            if path.exists():
                return path.resolve()
    return None


def _expected_convergence_pngs() -> set[str]:
    names: set[str] = set()
    for case in CONVERGENCE_CASES:
        kwargs = {
            "varphi": 0.10,
            "k": case.degree,
            "N": case.N,
            "refinement_min": case.refinement_min,
            "refinement_max": case.refinement_max,
            "gas_mobility": MANUSCRIPT_GAS_MOBILITY,
            "lambda_g_b": MANUSCRIPT_LAMBDA_G_B,
            "raw_vgm_b": MANUSCRIPT_RAW_VGM_B,
            "raw_vgm_cap_s_c": MANUSCRIPT_RAW_VGM_CAP_S_C,
        }
        names.add(convergence_plot_name(**kwargs))
        names.add(convergence_bottom_velocity_name(**kwargs))
        names.add(convergence_water_derivative_norm_name(**kwargs))
    return names


def _expected_convergence_csvs(*, include_diagnostics: bool = False) -> set[str]:
    names: set[str] = set()
    for case in CONVERGENCE_CASES:
        kwargs = {
            "varphi": 0.10,
            "k": case.degree,
            "N": case.N,
            "refinement_min": case.refinement_min,
            "refinement_max": case.refinement_max,
            "gas_mobility": MANUSCRIPT_GAS_MOBILITY,
            "lambda_g_b": MANUSCRIPT_LAMBDA_G_B,
            "raw_vgm_b": MANUSCRIPT_RAW_VGM_B,
            "raw_vgm_cap_s_c": MANUSCRIPT_RAW_VGM_CAP_S_C,
        }
        names.add(convergence_csv_name(**kwargs))
        if include_diagnostics:
            names.add(convergence_fit_diagnostics_name(**kwargs))
    return names


def _expected_generated_pngs() -> set[str]:
    return _expected_convergence_pngs() | {PARAMETER_FIGURE, kirchhoff_transform_plot_name()}


def _image_pixels(path: Path) -> np.ndarray:
    import matplotlib.image as mpimg

    return np.asarray(mpimg.imread(path))


def _pixels_equal(left: Path, right: Path) -> bool:
    left_pixels = _image_pixels(left)
    right_pixels = _image_pixels(right)
    return left_pixels.shape == right_pixels.shape and np.array_equal(left_pixels, right_pixels)


def _format_status(result: CheckResult) -> str:
    return f"[{result.status}] {result.name}: {result.detail}"


def _latex_float(text: str) -> float:
    stripped = text.strip().replace(" ", "").replace("$", "")
    stripped = stripped.replace(r"\,", "")
    match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\\times10\^\{([+-]?\d+)\}", stripped)
    if match:
        return float(match.group(1)) * 10.0 ** int(match.group(2))
    return float(stripped)


def _sig_digits_tolerance(text: str) -> float:
    mantissa = text.split(r"\times", maxsplit=1)[0].strip().replace("$", "")
    if "." in mantissa:
        decimals = len(mantissa.split(".", maxsplit=1)[1])
        return 0.5 * 10.0 ** (-decimals)
    return 0.5


def _latex_value_and_tolerance(text: str) -> tuple[float, float]:
    """Return the parsed value and a half-ulp tolerance at the printed precision.

    Scientific cells such as ``$5.84\\times 10^{-5}$`` scale the sig-digit
    tolerance of the mantissa by the printed power of ten.
    """
    value = _latex_float(text)
    tolerance = _sig_digits_tolerance(text)
    stripped = text.strip().replace(" ", "").replace("$", "").replace(r"\,", "")
    match = re.search(r"\\times10\^\{([+-]?\d+)\}", stripped)
    if match:
        tolerance *= 10.0 ** int(match.group(1))
    return value, tolerance


def _extract_parameter_table(tex: str) -> dict[str, tuple[float, str]]:
    labels = {
        r"$K_{yy}$": "K_yy",
        r"$K$": "K_yy",
        r"$P_\mathrm{F}$": "P_feed",
        r"$\mathsf{P_w}$": "P_w",
        r"$P_\text{in}$": "P_w",
        r"$\mathsf{P_{atm}}$": "P_atm",
        r"$P_\text{atm}$": "P_atm",
        r"$P_\text{out}$": "P_atm",
        r"$P_\text{G}^\text{w}$": "P_gw",
        r"$R$": "R",
        r"$r/p_\mathrm{F}$": "R",
        r"$r/p_\mathrm{out}$": "R",
        r"$p_e/p_\mathrm{F}$": "R",
        r"$p_e/p_\mathrm{out}$": "R",
        r"$\nu$": "nu",
        r"$m$": "m",
        r"$b_\text{G}$": "raw_vgm_b",
        r"$s_\text{c}$": "raw_vgm_cap_s_c",
        r"$\varphi$": "varphi",
        r"$s_\star$": "s_star",
        r"$s_\text{L}^\star$": "s_star",
        r"$s_\ell$": "s_star",
        r"$M_1$": "vgm_M1",
        r"$M_2$": "vgm_M2",
    }
    values: dict[str, tuple[float, str]] = {}
    for line in tex.splitlines():
        if "&" not in line or r"\\" not in line:
            continue
        label, rest = line.split("&", maxsplit=1)
        label = label.strip()
        if label not in labels:
            continue
        raw_value = rest.split(r"\\", maxsplit=1)[0].strip()
        values[labels[label]] = (_latex_float(raw_value), raw_value)
    return values


def _check_parameter_table(tex: str) -> list[CheckResult]:
    actual = _extract_parameter_table(tex)
    expected = _current_parameter_values()
    results: list[CheckResult] = []
    for key, expected_value in expected.items():
        if key not in actual:
            results.append(CheckResult("FAIL", f"parameter table {key}", "missing from Table 1"))
            continue
        table_value, raw_value = actual[key]
        tolerance = _sig_digits_tolerance(raw_value) + 1.0e-12
        diff = abs(table_value - expected_value)
        if diff <= tolerance:
            results.append(
                CheckResult(
                    "PASS",
                    f"parameter table {key}",
                    f"{table_value:g} matches current code value {expected_value:.12g}",
                )
            )
        else:
            results.append(
                CheckResult(
                    "FAIL",
                    f"parameter table {key}",
                    f"{table_value:g} differs from current code value {expected_value:.12g}",
                )
            )
    return results


SIGMA_ROW_RE = re.compile(
    r"^\s*(?P<d>\d+)\s*&\s*(?P<N>\d+)\s*&\s*(?P<r>\d+)\s*&\s*"
    r"(?P<iterations>\d+)\s*&\s*\$(?P<star>[^$]+)\$\s*&\s*"
    r"\$(?P<mink>[^$]+)\$"
    r"(?:\s*&\s*\$(?P<a0star>[^$]+)\$\s*&\s*\$(?P<enorm>[^$]+)\$\s*&\s*"
    r"(?P<rho>--|[+-]?\d+(?:\.\d+)?))?"
)


def _extract_sigma_table(tex: str) -> dict[tuple[int, int, int], dict[str, float | int | None]]:
    rows: dict[tuple[int, int, int], dict[str, float | int | None]] = {}
    for line in tex.splitlines():
        match = SIGMA_ROW_RE.match(line)
        if not match:
            continue
        key = (int(match.group("d")), int(match.group("N")), int(match.group("r")))
        entry: dict[str, float | int | None] = {
            "newton_iterations": int(match.group("iterations")),
            "sigma_min_star": _latex_float(match.group("star")),
            "min_k_sigma_min": _latex_float(match.group("mink")),
        }
        if match.group("a0star") is not None:
            entry["sigma_min_A0_star"] = _latex_float(match.group("a0star"))
            entry["E_norm_star"] = _latex_float(match.group("enorm"))
            rho_text = match.group("rho").strip()
            entry["rho_star"] = None if rho_text == "--" else float(rho_text)
        rows[key] = entry
    return rows


def _read_sigma_sources(simulation_dir: Path, sigma_label: str) -> pd.DataFrame | None:
    if not simulation_dir.exists():
        return None
    if sigma_label:
        pattern = f"sigma-min-summary-flowcell-phi=0.10-N=*-label={sigma_label}.csv"
        paths = sorted(simulation_dir.glob(pattern))
    else:
        paths = sorted(simulation_dir.glob("sigma-min-summary-flowcell-phi=0.10-N=*-label=*.csv"))
    if not paths:
        return None
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["_source"] = str(path)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    if not sigma_label:
        labels = sorted(str(label) for label in data["run_label"].dropna().unique())
        if len(labels) > 1:
            raise ValueError(
                "multiple sigma labels found; pass --sigma-label. Labels: "
                + ", ".join(labels)
            )
    return data


def _check_sigma_table(tex: str, simulation_dir: Path, sigma_label: str) -> list[CheckResult]:
    table_rows = _extract_sigma_table(tex)
    if not table_rows:
        return [CheckResult("FAIL", "sigma table", "could not parse manuscript sigma-min table")]
    try:
        data = _read_sigma_sources(simulation_dir, sigma_label)
    except ValueError as exc:
        return [CheckResult("FAIL", "sigma sources", str(exc))]
    if data is None:
        return [
            CheckResult(
                "FAIL",
                "sigma sources",
                f"no sigma summary CSVs found in {simulation_dir}",
            )
        ]

    source_rows: dict[tuple[int, int, int], pd.Series] = {}
    for _, row in data.iterrows():
        key = (int(row["d"]), int(row["N"]), int(row["r"]))
        source_rows[key] = row

    missing = sorted(set(table_rows) - set(source_rows))
    extra = sorted(set(source_rows) - set(table_rows))
    results: list[CheckResult] = []
    if missing:
        results.append(
            CheckResult(
                "FAIL",
                "sigma table coverage",
                "missing source rows for " + ", ".join(f"d={d},N={N},r={r}" for d, N, r in missing[:8]),
            )
        )
    if extra:
        results.append(
            CheckResult(
                "WARN",
                "sigma source coverage",
                "source has extra rows for " + ", ".join(f"d={d},N={N},r={r}" for d, N, r in extra[:8]),
            )
        )

    mismatches: list[str] = []
    for key in sorted(set(table_rows) & set(source_rows)):
        table = table_rows[key]
        row = source_rows[key]
        if int(table["newton_iterations"]) != int(row["newton_iterations"]):
            mismatches.append(
                f"d={key[0]},N={key[1]},r={key[2]} iterations "
                f"{table['newton_iterations']} != {int(row['newton_iterations'])}"
            )
        for column in ("sigma_min_star", "min_k_sigma_min"):
            left = float(table[column])
            right = float(row[column])
            if not math.isclose(left, right, rel_tol=5.0e-3, abs_tol=0.0):
                mismatches.append(
                    f"d={key[0]},N={key[1]},r={key[2]} {column} "
                    f"{left:.3e} != {right:.3e}"
                )
        for column, source_column in (
            ("sigma_min_A0_star", "sigma_min_A0_star"),
            ("E_norm_star", "perturbation_norm_star"),
        ):
            if column not in table:
                continue
            if source_column not in row.index:
                mismatches.append(
                    f"d={key[0]},N={key[1]},r={key[2]} source CSV lacks {source_column}"
                )
                continue
            left = float(table[column])
            right = float(row[source_column])
            if not math.isclose(left, right, rel_tol=5.0e-3, abs_tol=0.0):
                mismatches.append(
                    f"d={key[0]},N={key[1]},r={key[2]} {column} "
                    f"{left:.3e} != {right:.3e}"
                )
        if "rho_star" in table:
            if "picard_coupling_spectral_radius_star" not in row.index:
                mismatches.append(
                    f"d={key[0]},N={key[1]},r={key[2]} source CSV lacks "
                    "picard_coupling_spectral_radius_star"
                )
            else:
                table_rho = table["rho_star"]
                source_rho = float(row["picard_coupling_spectral_radius_star"])
                if table_rho is None:
                    if not math.isnan(source_rho):
                        mismatches.append(
                            f"d={key[0]},N={key[1]},r={key[2]} rho printed as -- "
                            f"but source has {source_rho:.6g}"
                        )
                elif math.isnan(source_rho):
                    mismatches.append(
                        f"d={key[0]},N={key[1]},r={key[2]} rho "
                        f"{float(table_rho):.6g} printed but source is NaN"
                    )
                elif not math.isclose(float(table_rho), source_rho, rel_tol=5.0e-3, abs_tol=0.0):
                    mismatches.append(
                        f"d={key[0]},N={key[1]},r={key[2]} rho "
                        f"{float(table_rho):.6g} != {source_rho:.6g}"
                    )
    if mismatches:
        results.append(
            CheckResult("FAIL", "sigma table values", "; ".join(mismatches[:8]))
        )
    if not results:
        results.append(
            CheckResult("PASS", "sigma table", f"{len(table_rows)} rows match source CSVs")
        )
    return results


ADMISSIBILITY_ROW_RE = re.compile(
    r"^\s*(?P<d>\d+)\s*&\s*(?P<N>\d+)\s*&\s*(?P<r>\d+)\s*&\s*"
    r"\$(?P<smin>[^$]+)\$\s*&\s*\$(?P<one_minus_smax>[^$]+)\$\s*&\s*"
    r"\$(?P<pressure_gap>[^$]+)\$\s*&\s*\$(?P<gas_floor>[^$]+)\$\s*&\s*"
    r"\$(?P<water_floor>[^$]+)\$\s*\\\\"
)

ADMISSIBILITY_CELLS = (
    "smin",
    "one_minus_smax",
    "pressure_gap",
    "gas_floor",
    "water_floor",
)


def _extract_admissibility_table(
    block: str,
) -> dict[tuple[int, int, int], dict[str, tuple[float, float]]]:
    """Parse (value, tolerance) pairs per cell from tab:admissibility-margins rows."""
    rows: dict[tuple[int, int, int], dict[str, tuple[float, float]]] = {}
    for line in block.splitlines():
        match = ADMISSIBILITY_ROW_RE.match(line)
        if not match:
            continue
        key = (int(match.group("d")), int(match.group("N")), int(match.group("r")))
        rows[key] = {
            cell: _latex_value_and_tolerance(match.group(cell))
            for cell in ADMISSIBILITY_CELLS
        }
    return rows


def _read_admissibility_sources(
    simulation_dir: Path,
) -> tuple[dict[tuple[int, int, int], pd.Series], list[str]]:
    source_rows: dict[tuple[int, int, int], pd.Series] = {}
    missing_files: list[str] = []
    for case in CONVERGENCE_CASES:
        name = convergence_csv_name(
            varphi=0.10,
            k=case.degree,
            N=case.N,
            refinement_min=case.refinement_min,
            refinement_max=case.refinement_max,
            gas_mobility=MANUSCRIPT_GAS_MOBILITY,
            lambda_g_b=MANUSCRIPT_LAMBDA_G_B,
            raw_vgm_b=MANUSCRIPT_RAW_VGM_B,
            raw_vgm_cap_s_c=MANUSCRIPT_RAW_VGM_CAP_S_C,
        )
        path = simulation_dir / name
        if not path.exists():
            missing_files.append(name)
            continue
        data = pd.read_csv(path)
        for _, row in data.iterrows():
            source_rows[(case.degree, case.N, int(row["refinement"]))] = row
    return source_rows, missing_files


def _check_admissibility_table(tex: str, simulation_dir: Path) -> list[CheckResult]:
    block = _extract_table_block(tex, "tab:admissibility-margins")
    if block is None:
        return [
            CheckResult(
                "FAIL",
                "admissibility table",
                "could not find tab:admissibility-margins",
            )
        ]
    table_rows = _extract_admissibility_table(block)
    if not table_rows:
        return [CheckResult("FAIL", "admissibility table", "could not parse rows")]

    source_rows, missing_files = _read_admissibility_sources(simulation_dir)
    if missing_files:
        return [
            CheckResult(
                "FAIL",
                "admissibility sources",
                "missing convergence CSV(s): " + ", ".join(missing_files),
            )
        ]

    results: list[CheckResult] = []
    missing = sorted(set(table_rows) - set(source_rows))
    extra = sorted(set(source_rows) - set(table_rows))
    if missing:
        results.append(
            CheckResult(
                "FAIL",
                "admissibility table coverage",
                "missing source rows for "
                + ", ".join(f"d={d},N={N},r={r}" for d, N, r in missing[:8]),
            )
        )
    if extra:
        results.append(
            CheckResult(
                "WARN",
                "admissibility source coverage",
                "source has extra rows for "
                + ", ".join(f"d={d},N={N},r={r}" for d, N, r in extra[:8]),
            )
        )

    comparisons = (
        ("smin", "s_min", 1.0),
        ("one_minus_smax", "s_max", 1.0),
        ("pressure_gap", "pressure_gap_min", 1.0),
        ("gas_floor", "gas_weight_min_dense", 1.0),
        ("water_floor", "water_weight_min_dense", 1.0),
    )
    mismatches: list[str] = []
    for key in sorted(set(table_rows) & set(source_rows)):
        table = table_rows[key]
        row = source_rows[key]
        missing_columns = [
            column for _, column, _ in comparisons if column not in row.index
        ]
        if missing_columns:
            mismatches.append(
                f"d={key[0]},N={key[1]},r={key[2]} source CSV lacks "
                + ", ".join(missing_columns)
            )
            continue
        for cell, column, scale in comparisons:
            table_value, tolerance = table[cell]
            source_value = float(row[column])
            if cell == "one_minus_smax":
                source_value = 1.0 - source_value
            if abs(scale * table_value - source_value) > scale * tolerance + 1.0e-12:
                mismatches.append(
                    f"d={key[0]},N={key[1]},r={key[2]} {cell} "
                    f"{table_value:.6g} != {source_value / scale:.6g}"
                )
    if mismatches:
        results.append(
            CheckResult("FAIL", "admissibility table values", "; ".join(mismatches[:8]))
        )
    if not results:
        results.append(
            CheckResult(
                "PASS",
                "admissibility table",
                f"{len(table_rows)} rows match convergence CSVs",
            )
        )
    return results


def _check_vgm_regularization_defaults() -> list[CheckResult]:
    expected = {
        "M1": MANUSCRIPT_VGM_M1,
        "M2": MANUSCRIPT_VGM_M2,
        "sc": MANUSCRIPT_VGM_SC,
    }
    try:
        defaults = _vgm_defaults_from_ast()
    except Exception as exc:
        return [CheckResult("FAIL", "VGM regularization defaults", str(exc))]
    mismatches: list[str] = []
    for name, expected_value in expected.items():
        if name not in defaults:
            mismatches.append(f"{name} missing from VGM_Expressions.__init__ defaults")
            continue
        if float(defaults[name]) != float(expected_value):
            mismatches.append(
                f"{name} default {float(defaults[name]):g} != manuscript {expected_value:g}"
            )
    if mismatches:
        return [CheckResult("FAIL", "VGM regularization defaults", "; ".join(mismatches))]
    return [
        CheckResult(
            "PASS",
            "VGM regularization defaults",
            f"VGM_Expressions defaults M1={expected['M1']:g}, "
            f"M2={expected['M2']:g}, sc={expected['sc']:g} match manuscript constants",
        )
    ]


def _check_regularization_sensitivity(tex: str, simulation_dir: Path) -> list[CheckResult]:
    del tex  # Reserved for value comparisons once the study numbers are cited.
    sweep = simulation_dir / REGULARIZATION_SENSITIVITY_SWEEP_CSV
    summary = simulation_dir / REGULARIZATION_SENSITIVITY_SUMMARY_CSV
    missing = [path.name for path in (sweep, summary) if not path.exists()]
    if missing:
        return [
            CheckResult(
                "PASS",
                "regularization sensitivity study",
                "skipped: missing " + ", ".join(missing) + " (study may not have run yet)",
            )
        ]
    data = pd.read_csv(summary)
    missing_columns = [
        column
        for column in REGULARIZATION_SENSITIVITY_SUMMARY_COLUMNS
        if column not in data.columns
    ]
    if missing_columns:
        return [
            CheckResult(
                "FAIL",
                "regularization sensitivity study",
                f"{summary.name} missing columns {missing_columns}",
            )
        ]
    if len(data) < REGULARIZATION_SENSITIVITY_MIN_ROWS:
        return [
            CheckResult(
                "FAIL",
                "regularization sensitivity study",
                f"{summary.name} has {len(data)} rows; "
                f"expected at least {REGULARIZATION_SENSITIVITY_MIN_ROWS}",
            )
        ]
    return [
        CheckResult(
            "PASS",
            "regularization sensitivity study",
            f"{sweep.name} and {summary.name} present; "
            f"summary has {len(data)} configuration rows",
        )
    ]


def _check_pdf_mtime(pdf: Path, tex_path: Path, included_paths: Iterable[Path]) -> CheckResult:
    if not pdf.exists():
        return CheckResult("FAIL", "PDF", f"missing {pdf}")
    newest_input = max([tex_path, *included_paths], key=lambda path: path.stat().st_mtime)
    if pdf.stat().st_mtime + 1.0 < newest_input.stat().st_mtime:
        return CheckResult("FAIL", "PDF freshness", f"{pdf} is older than {newest_input}")
    return CheckResult("PASS", "PDF freshness", f"{pdf} is newer than TeX and included graphics")


def _check_graphics(tex: str, tex_path: Path) -> tuple[list[CheckResult], list[Path], set[str]]:
    tex_dir = tex_path.parent
    search_paths = _parse_graphicspath(tex, tex_dir)
    includes = _parse_includegraphics(tex)
    results: list[CheckResult] = []
    resolved: list[Path] = []
    include_names = {name for _, name in includes}

    for line, name in includes:
        path = _resolve_graphic(name, search_paths)
        if path is None:
            results.append(CheckResult("FAIL", f"graphic line {line}", f"{name} does not resolve"))
        else:
            resolved.append(path)
            results.append(CheckResult("PASS", f"graphic line {line}", f"{name} -> {path}"))

    return results, resolved, include_names


def _check_generated_figure_contract(include_names: set[str], figure_dir: Path) -> list[CheckResult]:
    results: list[CheckResult] = []
    expected_generated = _expected_generated_pngs()
    generated_includes = {name for name in include_names if name not in STATIC_GRAPHICS}
    missing_generated = sorted(expected_generated - generated_includes)
    unexpected_generated = sorted(generated_includes - expected_generated)
    if missing_generated:
        results.append(CheckResult("FAIL", "generated figure contract", "missing " + ", ".join(missing_generated)))
    if unexpected_generated:
        results.append(CheckResult("FAIL", "generated figure contract", "unexpected " + ", ".join(unexpected_generated)))
    if not missing_generated and not unexpected_generated:
        results.append(CheckResult("PASS", "generated figure contract", f"{len(expected_generated)} generated figures match current filename helpers"))

    for name in expected_generated:
        path = figure_dir / name
        if path.exists():
            results.append(CheckResult("PASS", f"tracked generated figure {name}", "exists"))
        else:
            results.append(CheckResult("FAIL", f"tracked generated figure {name}", f"missing {path}"))

    return results


def _check_submission_figure_copies(
    include_names: set[str],
    tex_dir: Path,
    figure_dir: Path,
) -> list[CheckResult]:
    """Check the flat figure copies beside the manuscript against their canonical originals.

    The uploaded package has to be self-contained, so the manuscript directory holds
    its own copies of the figures rather than reaching into ``artifacts/``. Those
    copies are duplicates, so compare them byte for byte and fail when they drift.
    """
    if tex_dir == figure_dir:
        return []

    results: list[CheckResult] = []
    for name in sorted(include_names):
        local = tex_dir / name
        canonical = figure_dir / name
        if not local.exists():
            results.append(CheckResult("FAIL", f"submission copy {name}", f"missing {local}"))
        elif not canonical.exists():
            results.append(CheckResult("FAIL", f"submission copy {name}", f"missing original {canonical}"))
        elif local.read_bytes() == canonical.read_bytes():
            results.append(CheckResult("PASS", f"submission copy {name}", f"identical to {canonical}"))
        else:
            results.append(
                CheckResult("FAIL", f"submission copy {name}", f"differs from {canonical}; re-copy it")
            )
    return results


def _parse_submission_files(makefile: Path) -> list[str] | None:
    """Read the ``SUBMISSION_FILES`` list out of the Makefile.

    The assignment is a ``?=`` with backslash continuations; ``$(DOC)`` is expanded
    from the ``DOC ?=`` line above it.
    """
    if not makefile.exists():
        return None
    text = makefile.read_text(encoding="utf-8")

    doc_match = re.search(r"^DOC\s*\?=\s*(?P<value>\S+)\s*$", text, re.MULTILINE)
    doc = doc_match.group("value") if doc_match else ""

    match = re.search(
        r"^SUBMISSION_FILES\s*\?=\s*(?P<value>(?:[^\n\\]*\\\n)*[^\n]*)$",
        text,
        re.MULTILINE,
    )
    if match is None:
        return None

    value = match.group("value").replace("\\\n", " ").replace("$(DOC)", doc)
    return value.split()


def _submission_required_files(include_names: set[str], tex: str, tex_dir: Path, tex_name: str) -> set[str]:
    """Derive the files the uploaded package needs from the manuscript source itself."""
    required = {tex_name} | set(include_names)

    documentclass = re.search(
        r"\\documentclass(?:\[(?P<options>[^\]]*)\])?\{(?P<name>[^{}]+)\}",
        tex,
    )
    if documentclass is not None:
        # Only a vendored class ships with the package; a TeX Live class does not.
        name = documentclass.group("name")
        if (tex_dir / f"{name}.cls").exists():
            required.add(f"{name}.cls")
        # sn-jnl picks its .bst from the sn-* class option (sn-basic -> sn-basic.bst).
        for option in (documentclass.group("options") or "").split(","):
            option = option.strip()
            if option.startswith("sn-") and (tex_dir / f"{option}.bst").exists():
                required.add(f"{option}.bst")

    for match in re.finditer(r"\\bibliography\{(?P<names>[^{}]+)\}", tex):
        for name in match.group("names").split(","):
            required.add(f"{name.strip()}.bib")

    return required


def _check_submission_manifest(
    include_names: set[str],
    tex: str,
    tex_path: Path,
    makefile: Path,
) -> list[CheckResult]:
    """Check the upload manifest against what the manuscript actually needs.

    ``make submission-zip`` packages the hand-written ``SUBMISSION_FILES`` list. A file
    listed there but absent fails the zip loudly; a file the manuscript needs but the
    list omits would ship a broken package silently. Derive the required set from the
    manuscript source so the two cannot drift.

    The manifest describes the main text only, so this is a no-op for any other document.
    """
    if tex_path.parent != PROJECT_ROOT / "submission":
        return []

    listed = _parse_submission_files(makefile)
    if listed is None:
        return [CheckResult("FAIL", "submission manifest", f"no SUBMISSION_FILES in {makefile}")]

    required = _submission_required_files(include_names, tex, tex_path.parent, tex_path.name)

    results: list[CheckResult] = []
    for name in sorted(required - set(listed)):
        results.append(
            CheckResult("FAIL", f"submission manifest {name}", f"needed by {tex_path.name}; add it to SUBMISSION_FILES")
        )
    for name in sorted(set(listed) - required):
        detail = "not required by the manuscript; remove it from SUBMISSION_FILES"
        if not (tex_path.parent / name).exists():
            detail = f"missing {tex_path.parent / name}"
        results.append(CheckResult("FAIL", f"submission manifest {name}", detail))

    if not results:
        results.append(
            CheckResult("PASS", "submission manifest", f"{len(listed)} files match what {tex_path.name} needs")
        )
    return results


def _regenerate_convergence_figures(simulation_dir: Path, output_dir: Path) -> list[CheckResult]:
    missing = [name for name in _expected_convergence_csvs() if not (simulation_dir / name).exists()]
    if missing:
        return [
            CheckResult(
                "FAIL",
                "convergence source CSVs",
                f"missing {len(missing)} CSV(s) in {simulation_dir}: " + ", ".join(sorted(missing)[:6]),
            )
        ]

    scratch_simulation_dir = output_dir.parent / "simulations"
    scratch_simulation_dir.mkdir(parents=True, exist_ok=True)
    for name in _expected_convergence_csvs(include_diagnostics=True):
        source = simulation_dir / name
        if source.exists():
            shutil.copy2(source, scratch_simulation_dir / name)

    plot_module = _load_module(
        "verify_plot_flowcell_1d",
        PROJECT_ROOT / "scripts/plot_flowcell_1d.py",
    )
    plot_module.SIMULATION_DIR = scratch_simulation_dir
    plot_module.FIGURE_DIR = output_dir
    for case in CONVERGENCE_CASES:
        plot_module.build_manuscript_plots(
            ks=(case.degree,),
            N=case.N,
            varphi=0.10,
            refinement_min=case.refinement_min,
            refinement_max=case.refinement_max,
            gas_mobility=MANUSCRIPT_GAS_MOBILITY,
            lambda_g_b=MANUSCRIPT_LAMBDA_G_B,
            raw_vgm_b=MANUSCRIPT_RAW_VGM_B,
            raw_vgm_cap_s_c=MANUSCRIPT_RAW_VGM_CAP_S_C,
        )
    return [CheckResult("PASS", "convergence regeneration", f"wrote plot-only figures to {output_dir}")]


def _regenerate_parameter_figure(simulation_dir: Path, output_dir: Path) -> list[CheckResult]:
    results_file = simulation_dir / PARAMETER_RESULTS_CSV
    if not results_file.exists():
        return [
            CheckResult(
                "FAIL",
                "parameter-identification source CSV",
                f"missing {results_file}",
            )
        ]
    compare_module = _load_module(
        "verify_compare_legacy_1d",
        PROJECT_ROOT / "experiments/compare_to_flow_cell/compare_legacy_1d.py",
    )
    compare_module.FIGURE_DIR = output_dir
    compare_module.main(results_file)
    return [CheckResult("PASS", "parameter-identification regeneration", f"wrote {PARAMETER_FIGURE}")]


def _regenerate_kirchhoff_transform_figure(
    simulation_dir: Path,
    output_dir: Path,
) -> list[CheckResult]:
    plot_module = _load_module(
        "verify_plot_kirchhoff_transform",
        PROJECT_ROOT / "scripts/plot_kirchhoff_transform.py",
    )
    plot_module.build_kirchhoff_transform_plot(
        output_dir=output_dir,
        simulation_dir=simulation_dir,
    )
    return [
        CheckResult(
            "PASS",
            "Kirchhoff transform regeneration",
            f"wrote {kirchhoff_transform_plot_name()}",
        )
    ]


def _compare_regenerated_figures(generated_dir: Path, figure_dir: Path) -> list[CheckResult]:
    results: list[CheckResult] = []
    for name in sorted(_expected_generated_pngs()):
        expected = generated_dir / name
        actual = figure_dir / name
        if not expected.exists():
            results.append(CheckResult("FAIL", f"regenerated {name}", f"missing {expected}"))
            continue
        if not actual.exists():
            results.append(CheckResult("FAIL", f"tracked {name}", f"missing {actual}"))
            continue
        if _pixels_equal(actual, expected):
            results.append(CheckResult("PASS", f"figure pixels {name}", "tracked figure matches regenerated pixels"))
        else:
            results.append(CheckResult("FAIL", f"figure pixels {name}", "tracked figure differs from regenerated pixels"))
    return results


FIT_VALUE_PATTERNS = {
    "k_yy_scale": re.compile(r"K\^\\star=([0-9.eE+-]+)"),
    "pi_scale": re.compile(r"(?:\\Pi\^\\star|\\mathcal\{Q\}_(?:0|\\pi)\^\\star)=([0-9.eE+-]+)"),
    "gas_term": re.compile(r"gas term in\s+\\eqref\{eq:81\}\s+is\s+\$([0-9.eE+-]+)\$", re.DOTALL),
    "water_term": re.compile(r"water term is\s+\$([0-9.eE+-]+)\$", re.DOTALL),
    "objective": re.compile(r"objective value is\s+\$([0-9.eE+-]+)\$", re.DOTALL),
}


def _extract_fit_values(tex: str) -> dict[str, tuple[float, float]]:
    """Return parsed inline fit values with half-ulp printed-precision tolerances."""
    values: dict[str, tuple[float, float]] = {}
    for key, pattern in FIT_VALUE_PATTERNS.items():
        match = pattern.search(tex)
        if match:
            raw = match.group(1)
            values[key] = (float(raw), _sig_digits_tolerance(raw))
    return values


def _find_parameter_fit_sources(simulation_dir: Path) -> list[Path]:
    compare_dir = simulation_dir / "compare_to_flow_cell"
    if not compare_dir.exists():
        return []
    return [compare_dir / name for name in PARAMETER_FIT_BASENAMES if (compare_dir / name).exists()]


def _check_parameter_fit_sources(tex: str, simulation_dir: Path) -> list[CheckResult]:
    paths = _find_parameter_fit_sources(simulation_dir)
    if not paths:
        return [
            CheckResult(
                "FAIL",
                "parameter-fit inline values",
                "no fit summary CSV found for K*, Pi*, gas/water terms, and objective",
            )
        ]

    fit_values = _extract_fit_values(tex)
    missing_text = sorted(set(FIT_VALUE_PATTERNS) - set(fit_values))
    results: list[CheckResult] = []
    if missing_text:
        results.append(
            CheckResult(
                "FAIL",
                "parameter-fit inline values",
                "could not parse " + ", ".join(missing_text),
            )
        )

    source = paths[0]
    data = pd.read_csv(source)
    if "model" in data.columns:
        rows = data[data["model"].astype(str) == PARAMETER_MODEL]
    else:
        rows = data
    if rows.empty:
        return [
            CheckResult("FAIL", "parameter-fit source", f"no {PARAMETER_MODEL} row in {source}")
        ]
    row = rows.iloc[0]
    source_values = {
        "k_yy_scale": float(row["final_k_yy_scale"]),
        "pi_scale": float(row["final_pi_scale"]),
        "gas_term": float(row["gas_term"]),
        "water_term": float(row["water_term"]),
        "objective": float(row["objective"]),
    }
    mismatches = []
    for key, source_value in source_values.items():
        if key not in fit_values:
            continue
        printed_value, printed_tolerance = fit_values[key]
        if abs(printed_value - source_value) > printed_tolerance + 1.0e-12:
            mismatches.append(
                f"{key} {printed_value:.12g} != {source_value:.12g} "
                f"(printed-precision tol {printed_tolerance:.2g})"
            )
    if mismatches:
        results.append(
            CheckResult(
                "FAIL",
                "parameter-fit inline values",
                "; ".join(mismatches),
            )
        )
    if not results:
        results.append(
            CheckResult(
                "PASS",
                "parameter-fit inline values",
                f"matches {PARAMETER_MODEL} row in {source}",
            )
        )
    return results


def _extract_table_block(tex: str, label: str) -> str | None:
    label_token = rf"\label{{{label}}}"
    label_index = tex.find(label_token)
    if label_index < 0:
        return None
    begin = tex.rfind(r"\begin{tabular}", 0, label_index)
    end = tex.find(r"\end{tabular}", begin)
    if begin < 0 or end < 0:
        return None
    return tex[begin:end]


GAS_PROFILE_ROW_RE = re.compile(
    r"^\s*(?P<model>capped VGM|rational baseline)\s*&\s*"
    r"(?P<k>[+-]?\d+(?:\.\d+)?)\s*&\s*"
    r"(?P<q0>[+-]?\d+(?:\.\d+)?)\s*&\s*"
    r"(?P<objective>[+-]?\d+(?:\.\d+)?)\s*&\s*"
    r"(?P<ratio>[+-]?\d+(?:\.\d+)?)\s*&\s*"
    r"(?P<hard>pass|fail|baseline)\s*&\s*"
    r"(?P<advisory>pass|fail|baseline)\s*\\\\",
    re.MULTILINE,
)


def _csv_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    raise ValueError(f"Cannot parse boolean value {value!r}")


def _check_gas_profile_table(tex: str, simulation_dir: Path) -> list[CheckResult]:
    block = _extract_table_block(tex, "tab:gas-profile")
    if block is None:
        return [CheckResult("WARN", "gas-profile table", "not present in current manuscript")]
    table_rows = []
    for match in GAS_PROFILE_ROW_RE.finditer(block):
        table_rows.append(
            {
                "model": match.group("model"),
                "final_k_yy_scale": float(match.group("k")),
                "final_pi_scale": float(match.group("q0")),
                "objective": float(match.group("objective")),
                "ratio": float(match.group("ratio")),
                "hard": match.group("hard"),
                "advisory": match.group("advisory"),
            }
        )
    if not table_rows:
        return [CheckResult("FAIL", "gas-profile table", "could not parse rows")]

    source = simulation_dir / MODEL_SELECTION_PROFILE_CSV
    if not source.exists():
        return [CheckResult("FAIL", "gas-profile source", f"missing {source}")]
    data = pd.read_csv(source)
    source_candidates = {
        "capped VGM": PARAMETER_CANDIDATE,
        "rational baseline": "baseline-rational-b0p25-vgm",
    }
    source_rows = {str(row["candidate"]): row for _, row in data.iterrows()}
    mismatches: list[str] = []
    for table in table_rows:
        model = str(table["model"])
        candidate = source_candidates[model]
        if candidate not in source_rows:
            mismatches.append(f"missing source candidate {candidate}")
            continue
        row = source_rows[candidate]
        for table_column, source_column in (
            ("final_k_yy_scale", "K_star"),
            ("final_pi_scale", "Q_pi_star"),
            ("objective", "weighted_objective"),
            ("ratio", "fit_objective_relative_to_baseline"),
        ):
            if not math.isclose(float(table[table_column]), float(row[source_column]), abs_tol=5.1e-5):
                mismatches.append(
                    f"{model} {table_column} "
                    f"{table[table_column]:.4g} != {float(row[source_column]):.6g}"
                )
        if model == "capped VGM":
            hard_status = "pass" if _csv_bool(row["production_gate_pass"]) else "fail"
            advisory_status = "pass" if _csv_bool(row["production_advisory_d4_gate_pass"]) else "fail"
            if table["hard"] != hard_status:
                mismatches.append(f"capped VGM hard gate {table['hard']} != {hard_status}")
            if table["advisory"] != advisory_status:
                mismatches.append(f"capped VGM advisory d4 {table['advisory']} != {advisory_status}")
        else:
            if table["hard"] != "baseline" or table["advisory"] != "baseline":
                mismatches.append("rational baseline row must be labelled baseline/baseline")
    if mismatches:
        return [CheckResult("FAIL", "gas-profile table", "; ".join(mismatches[:8]))]
    return [CheckResult("PASS", "gas-profile table", f"{len(table_rows)} rows match profile CSV")]


def _check_convergence_smoke(simulation_dir: Path, sigma_label: str) -> list[CheckResult]:
    missing = [name for name in _expected_convergence_csvs() if not (simulation_dir / name).exists()]
    if missing:
        return [
            CheckResult(
                "FAIL",
                "convergence smoke",
                "missing " + ", ".join(sorted(missing)[:6]),
            )
        ]

    saturation_min = float("inf")
    saturation_max = float("-inf")
    outlet_product_min = float("inf")
    for name in sorted(_expected_convergence_csvs()):
        data = pd.read_csv(simulation_dir / name)
        required = ("s_min", "s_max", "s_out", "ug_out", "ul_out")
        missing_columns = [column for column in required if column not in data.columns]
        if missing_columns:
            return [
                CheckResult(
                    "FAIL",
                    "convergence smoke",
                    f"{name} missing columns {missing_columns}",
                )
            ]
        values = data[list(required)].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            return [CheckResult("FAIL", "convergence smoke", f"{name} contains nonfinite outlet/saturation values")]
        saturation_min = min(saturation_min, float(data["s_min"].min()), float(data["s_out"].min()))
        saturation_max = max(saturation_max, float(data["s_max"].max()), float(data["s_out"].max()))
        outlet_product_min = min(outlet_product_min, float((data["ug_out"] * data["ul_out"]).min()))
    if saturation_min < -1.0e-10 or saturation_max > 1.0 + 1.0e-8:
        return [
            CheckResult(
                "FAIL",
                "convergence smoke",
                f"saturation range [{saturation_min:.6g}, {saturation_max:.6g}] outside [0, 1]",
            )
        ]
    if outlet_product_min <= 0.0:
        return [
            CheckResult(
                "FAIL",
                "convergence smoke",
                f"outlet gas/liquid product has nonpositive minimum {outlet_product_min:.6g}",
            )
        ]

    sigma = _read_sigma_sources(simulation_dir, sigma_label)
    if sigma is None:
        return [CheckResult("FAIL", "convergence smoke", "missing sigma-min summary CSVs")]
    sigma_values = sigma[["min_k_sigma_min", "sigma_min_star"]].to_numpy(dtype=float)
    if not np.isfinite(sigma_values).all() or float(np.min(sigma_values)) <= 0.0:
        return [CheckResult("FAIL", "convergence smoke", "nonpositive or nonfinite sigma-min value")]

    return [
        CheckResult(
            "PASS",
            "convergence smoke",
            (
                f"saturation=[{saturation_min:.6g},{saturation_max:.6g}], "
                f"min ug*ul={outlet_product_min:.6g}, min sigma={float(np.min(sigma_values)):.6g}"
            ),
        )
    ]


def _run_checks(args: argparse.Namespace) -> list[CheckResult]:
    tex_path = args.tex.resolve()
    tex = tex_path.read_text(encoding="utf-8")
    supplement_tex_path = args.supplement_tex.resolve()
    supplement_tex = supplement_tex_path.read_text(encoding="utf-8") if supplement_tex_path.exists() else ""
    figure_dir = args.figure_dir.resolve()
    simulation_dir = args.simulation_dir.resolve()
    pdf = args.pdf.resolve()
    supplement_pdf = args.supplement_pdf.resolve()

    results: list[CheckResult] = []
    combined_tex = tex + "\n" + supplement_tex
    all_include_names: set[str] = set()

    graphics_results, included_paths, include_names = _check_graphics(tex, tex_path)
    results.extend(graphics_results)
    all_include_names.update(include_names)

    supplement_included_paths: list[Path] = []
    if supplement_tex:
        supplement_graphics_results, supplement_included_paths, supplement_include_names = _check_graphics(
            supplement_tex,
            supplement_tex_path,
        )
        results.extend(supplement_graphics_results)
        all_include_names.update(supplement_include_names)
    else:
        results.append(CheckResult("FAIL", "supplement TeX", f"missing {supplement_tex_path}"))

    results.extend(_check_generated_figure_contract(all_include_names, figure_dir))
    results.extend(_check_submission_figure_copies(include_names, tex_path.parent, figure_dir))
    results.extend(_check_submission_manifest(include_names, tex, tex_path, PROJECT_ROOT / "Makefile"))
    results.extend(_check_parameter_table(tex))
    results.extend(_check_vgm_regularization_defaults())
    results.extend(_check_sigma_table(combined_tex, simulation_dir, args.sigma_label))
    results.extend(_check_admissibility_table(combined_tex, simulation_dir))
    results.extend(_check_parameter_fit_sources(tex, simulation_dir))
    results.extend(_check_gas_profile_table(combined_tex, simulation_dir))
    results.extend(_check_regularization_sensitivity(combined_tex, simulation_dir))
    results.extend(_check_kirchhoff_admissible_interval_certificate())
    results.extend(_check_convergence_smoke(simulation_dir, args.sigma_label))

    if args.skip_regeneration:
        results.append(CheckResult("WARN", "plot regeneration", "skipped by --skip-regeneration"))
    else:
        with tempfile.TemporaryDirectory(prefix="flowcell-1d-artifact-check-") as tmp:
            generated_dir = Path(tmp) / "figures"
            generated_dir.mkdir(parents=True, exist_ok=True)
            regeneration_results = _regenerate_convergence_figures(simulation_dir, generated_dir)
            results.extend(regeneration_results)
            if not any(result.status == "FAIL" for result in regeneration_results):
                results.extend(_regenerate_parameter_figure(simulation_dir, generated_dir))
            else:
                # Still try the parameter figure: it is independent of the convergence CSVs.
                results.extend(_regenerate_parameter_figure(simulation_dir, generated_dir))
            results.extend(_regenerate_kirchhoff_transform_figure(simulation_dir, generated_dir))
            results.extend(_compare_regenerated_figures(generated_dir, figure_dir))
            if args.keep_generated:
                args.keep_generated.mkdir(parents=True, exist_ok=True)
                for path in generated_dir.iterdir():
                    shutil.copy2(path, args.keep_generated / path.name)
                results.append(CheckResult("PASS", "kept regenerated figures", str(args.keep_generated)))

    results.append(_check_pdf_mtime(pdf, tex_path, included_paths))
    if supplement_tex:
        results.append(_check_pdf_mtime(supplement_pdf, supplement_tex_path, supplement_included_paths))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", type=Path, default=PROJECT_ROOT / "submission/manuscript_tipm.tex")
    parser.add_argument("--supplement-tex", type=Path, default=PROJECT_ROOT / "latex/supplementary_information.tex")
    parser.add_argument("--figure-dir", type=Path, default=PROJECT_ROOT / "artifacts/figures/flow-cell-1d")
    parser.add_argument("--simulation-dir", type=Path, default=PROJECT_ROOT / "artifacts/simulations/flow-cell-1d")
    parser.add_argument("--pdf", type=Path, default=PROJECT_ROOT / "artifacts/papers/manuscript_tipm.pdf")
    parser.add_argument(
        "--supplement-pdf",
        type=Path,
        default=PROJECT_ROOT / "artifacts/papers/supplementary_information.pdf",
    )
    parser.add_argument(
        "--sigma-label",
        default="",
        help="Run label for sigma-min summaries. Required when multiple labels are present.",
    )
    parser.add_argument(
        "--skip-regeneration",
        action="store_true",
        help="Only check names, sources, tables, and PDF freshness; do not rebuild plot-only figures.",
    )
    parser.add_argument(
        "--keep-generated",
        type=Path,
        default=None,
        help="Optional directory where regenerated comparison figures should be copied.",
    )
    args = parser.parse_args(argv)

    with contextlib.redirect_stdout(sys.stderr):
        results = _run_checks(args)

    for result in results:
        print(_format_status(result))

    failures = [result for result in results if result.status == "FAIL"]
    print(
        f"Summary: {len(results) - len(failures)} non-failing checks, "
        f"{len(failures)} failing checks."
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
