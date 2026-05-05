"""Verify manuscript_tipm figures, SI figures, and inline data.

This script is intentionally non-solving.  It checks the artifacts used by
``latex/manuscript_tipm.tex`` and ``latex/supplementary_information.tex``
against the current plot/code contracts and, when source CSVs are available,
regenerates the plot-only figures into a temporary directory and compares the
rendered pixels against the manuscript and SI figures.

Typical usage after a full manuscript run:

    python scripts/verify_manuscript_artifacts.py

Usage against an isolated run directory:

    python scripts/verify_manuscript_artifacts.py \
        --simulation-dir artifacts/experiments/RUN/simulations/flow-cell-1d \
        --sigma-label manuscript-kirchhoff-rational-phi010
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

MANUSCRIPT_LAMBDA_G_B = 0.25
MANUSCRIPT_SATURATION_FLOOR = 1.0e-8
PARAMETER_MODEL = "rational"
PARAMETER_RESULTS_CSV = Path("compare_to_flow_cell/results-rational-relative-w10-final.csv")
PARAMETER_FIT_BASENAMES = (
    "fit-results-rational-b0p25-relative-w10-final.csv",
    "fit-results-rational-b025-relative-w10-final.csv",
    "fit-results-relative-w10-final.csv",
    "fit-results-rel-w10-bounded-refit.csv",
)
PARAMETER_FIGURE = compare_figure_name(PARAMETER_RESULTS_CSV)
RATIONAL_PROFILE_CSV = Path("compare_to_flow_cell/fit-profile-rational-lambda-g-b-relative-w10-final.csv")
VGM_TAIL_DIAGNOSTIC_CSV = Path("output-flowcell-phi=0.10-k=1-unstructured-rmax=6-gas=vgm-tail.csv")
STATIC_GRAPHICS = frozenset({"flow-cell-sketch.png"})
VGM_TAIL_FIELDS = ("P", "Pi", "Vp", "Vpi", "Ug", "dUg", "Ul", "dUl", "E_Ugbot")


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
            "P_w": float(params.P_w),
            "P_atm": float(params.P_atm),
            "P_gw": float(params.P_gw),
            "R": float(params.R),
            "m": float(params.m),
        }
    except ModuleNotFoundError:
        defaults = _parameter_defaults_from_ast()
        p_f = psig_to_Pa(float(defaults["p_f__psig"]))
        p_w = psig_to_Pa(float(defaults["p_w__psig"]))
        p_atm = psig_to_Pa(float(defaults["p_atm__psig"]))
        T = celcius_to_kelvin(20.0)
        d_f = p_f / (R_SI_UNITS * T)
        pi = GPU_to_SI(131.3)
        h = 2.0 * mil_to_meters(12.0)
        l_y = inches_to_meters(30.0)
        values = {
            "K_yy": p_f * h * float(defaults["k_yy"]) / (
                R_SI_UNITS * T * 1.81e-5 * l_y * l_y * pi
            ),
            "P_w": p_w / p_f,
            "P_atm": p_atm / p_f,
            "P_gw": _get_p_wg(T) / p_f,
            "R": bar_to_Pa(float(defaults["r_bar"])) / p_f,
            "m": float(defaults["m"]),
        }
        del d_f

    vgm_defaults = _vgm_defaults_from_ast()
    values["varphi"] = 0.1
    values["s_star"] = float(vgm_defaults["sc"])
    values["lambda_g_b"] = float(MANUSCRIPT_LAMBDA_G_B)
    return values


def _current_nu_value() -> float:
    try:
        from flowcell_1d.flow_cell import Parameters  # type: ignore

        params = Parameters()
        params.scale()
        return float(params.v)
    except ModuleNotFoundError:
        defaults = _parameter_defaults_from_ast()
        p_f = psig_to_Pa(float(defaults["p_f__psig"]))
        T = celcius_to_kelvin(20.0)
        d_f = p_f / (R_SI_UNITS * T)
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
            "gas_mobility": "rational",
            "lambda_g_b": MANUSCRIPT_LAMBDA_G_B,
        }
        names.add(convergence_plot_name(**kwargs))
        names.add(convergence_bottom_velocity_name(**kwargs))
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
            "gas_mobility": "rational",
            "lambda_g_b": MANUSCRIPT_LAMBDA_G_B,
        }
        names.add(convergence_csv_name(**kwargs))
        if include_diagnostics:
            names.add(convergence_fit_diagnostics_name(**kwargs))
    return names


def _expected_generated_pngs() -> set[str]:
    return _expected_convergence_pngs() | {PARAMETER_FIGURE}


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
    stripped = text.strip().replace(" ", "")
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


def _extract_parameter_table(tex: str) -> dict[str, tuple[float, str]]:
    labels = {
        r"$K_{yy}$": "K_yy",
        r"$\mathsf{P_w}$": "P_w",
        r"$P_\text{in}$": "P_w",
        r"$\mathsf{P_{atm}}$": "P_atm",
        r"$P_\text{atm}$": "P_atm",
        r"$P_\text{G}^\text{w}$": "P_gw",
        r"$R$": "R",
        r"$r/p_\mathrm{F}$": "R",
        r"$p_e/p_\mathrm{F}$": "R",
        r"$m$": "m",
        r"$\lambda_{\text{G},b}$": "lambda_g_b",
        r"$\varphi$": "varphi",
        r"$s_\star$": "s_star",
        r"$s_\text{L}^\star$": "s_star",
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
        values[labels[label]] = (float(raw_value), raw_value)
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
)


def _extract_sigma_table(tex: str) -> dict[tuple[int, int, int], dict[str, float | int]]:
    rows: dict[tuple[int, int, int], dict[str, float | int]] = {}
    for line in tex.splitlines():
        match = SIGMA_ROW_RE.match(line)
        if not match:
            continue
        key = (int(match.group("d")), int(match.group("N")), int(match.group("r")))
        rows[key] = {
            "newton_iterations": int(match.group("iterations")),
            "sigma_min_star": _latex_float(match.group("star")),
            "min_k_sigma_min": _latex_float(match.group("mink")),
        }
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
    if mismatches:
        results.append(
            CheckResult("FAIL", "sigma table values", "; ".join(mismatches[:8]))
        )
    if not results:
        results.append(
            CheckResult("PASS", "sigma table", f"{len(table_rows)} rows match source CSVs")
        )
    return results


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
            gas_mobility="rational",
            lambda_g_b=MANUSCRIPT_LAMBDA_G_B,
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


def _extract_fit_values(tex: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for key, pattern in FIT_VALUE_PATTERNS.items():
        match = pattern.search(tex)
        if match:
            values[key] = float(match.group(1))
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
        if not math.isclose(fit_values[key], source_value, rel_tol=5.0e-10, abs_tol=5.0e-10):
            mismatches.append(f"{key} {fit_values[key]:.12g} != {source_value:.12g}")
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
    r"^\s*(?P<lambda>[+-]?\d+(?:\.\d+)?)\s*&\s*"
    r"(?P<k>[+-]?\d+(?:\.\d+)?)\s*&\s*"
    r"(?P<q0>[+-]?\d+(?:\.\d+)?)\s*&\s*"
    r"(?P<gas>[+-]?\d+(?:\.\d+)?)\s*&\s*"
    r"(?P<water>[+-]?\d+(?:\.\d+)?)\s*&\s*"
    r"(?P<objective>[+-]?\d+(?:\.\d+)?)\s*&\s*"
    r"(?P<gate>pass|fail)\s*\\\\",
    re.MULTILINE,
)


def _check_gas_profile_table(tex: str, simulation_dir: Path) -> list[CheckResult]:
    block = _extract_table_block(tex, "tab:gas-profile")
    if block is None:
        return [CheckResult("FAIL", "gas-profile table", "could not locate table block")]
    table_rows = []
    for match in GAS_PROFILE_ROW_RE.finditer(block):
        table_rows.append(
            {
                "lambda_g_b": float(match.group("lambda")),
                "final_k_yy_scale": float(match.group("k")),
                "final_pi_scale": float(match.group("q0")),
                "gas_term": float(match.group("gas")),
                "water_term": float(match.group("water")),
                "objective": float(match.group("objective")),
                "gate": match.group("gate"),
            }
        )
    if not table_rows:
        return [CheckResult("FAIL", "gas-profile table", "could not parse rows")]

    source = simulation_dir / RATIONAL_PROFILE_CSV
    if not source.exists():
        return [CheckResult("FAIL", "gas-profile source", f"missing {source}")]
    data = pd.read_csv(source)
    source_rows = {round(float(row["lambda_g_b"]), 12): row for _, row in data.iterrows()}
    mismatches: list[str] = []
    for table in table_rows:
        key = round(table["lambda_g_b"], 12)
        if key not in source_rows:
            mismatches.append(f"missing lambda_g_b={table['lambda_g_b']:g}")
            continue
        row = source_rows[key]
        for table_column, source_column in (
            ("final_k_yy_scale", "final_k_yy_scale"),
            ("final_pi_scale", "final_pi_scale"),
            ("gas_term", "gas_term"),
            ("water_term", "water_term"),
            ("objective", "objective"),
        ):
            if not math.isclose(float(table[table_column]), float(row[source_column]), abs_tol=5.1e-5):
                mismatches.append(
                    f"lambda_g_b={table['lambda_g_b']:g} {table_column} "
                    f"{table[table_column]:.4g} != {float(row[source_column]):.6g}"
                )
        source_gate = str(row["convergence_gate_status"])
        if table["gate"] != source_gate:
            mismatches.append(
                f"lambda_g_b={table['lambda_g_b']:g} gate {table['gate']} != {source_gate}"
            )
    if mismatches:
        return [CheckResult("FAIL", "gas-profile table", "; ".join(mismatches[:8]))]
    return [CheckResult("PASS", "gas-profile table", f"{len(table_rows)} rows match profile CSV")]


def _extract_vgm_tail_table_values(tex: str) -> list[float] | None:
    block = _extract_table_block(tex, "tab:vgm-tail-diagnostic")
    if block is None:
        return None
    for line in block.splitlines():
        if line.count("&") != len(VGM_TAIL_FIELDS) - 1:
            continue
        raw_cells = [cell.strip() for cell in line.split("&")]
        raw_cells[-1] = raw_cells[-1].split(r"\\", maxsplit=1)[0].strip()
        try:
            return [float(cell) for cell in raw_cells]
        except ValueError:
            continue
    return None


def _rate(refinement: np.ndarray, values: np.ndarray) -> float:
    positive = np.isfinite(values) & (np.abs(values) > 0.0)
    if np.count_nonzero(positive) < 2:
        return float("nan")
    slope, _intercept = np.polyfit(refinement[positive], np.log2(np.abs(values[positive])), 1)
    return float(-slope)


def _check_vgm_tail_table(tex: str, simulation_dir: Path) -> list[CheckResult]:
    table_values = _extract_vgm_tail_table_values(tex)
    if table_values is None:
        return [CheckResult("FAIL", "VGM-tail table", "could not parse diagnostic row")]
    source = simulation_dir / VGM_TAIL_DIAGNOSTIC_CSV
    if not source.exists():
        return [CheckResult("FAIL", "VGM-tail source", f"missing {source}")]
    data = pd.read_csv(source)
    refinement = data["refinement"].to_numpy(dtype=float)
    source_values = [_rate(refinement, data[field].to_numpy(dtype=float)) for field in VGM_TAIL_FIELDS]
    mismatches = []
    for field, table_value, source_value in zip(VGM_TAIL_FIELDS, table_values, source_values):
        if not math.isclose(table_value, source_value, abs_tol=5.1e-4):
            mismatches.append(f"{field} {table_value:.3g} != {source_value:.6g}")
    if mismatches:
        return [CheckResult("FAIL", "VGM-tail table", "; ".join(mismatches))]
    return [CheckResult("PASS", "VGM-tail table", "rates match staged diagnostic CSV")]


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
    results.extend(_check_parameter_table(tex))
    results.extend(_check_sigma_table(combined_tex, simulation_dir, args.sigma_label))
    results.extend(_check_parameter_fit_sources(tex, simulation_dir))
    results.extend(_check_gas_profile_table(combined_tex, simulation_dir))
    results.extend(_check_vgm_tail_table(combined_tex, simulation_dir))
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
    parser.add_argument("--tex", type=Path, default=PROJECT_ROOT / "latex/manuscript_tipm.tex")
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
