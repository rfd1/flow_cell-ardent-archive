"""Search physically motivated flow-cell constitutive model variants."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments" / "compare_to_flow_cell"
EXPLORATORY_ARTIFACTS_DIR = PROJECT_ROOT / "scratch" / "exploratory-artifacts"

for path in (SRC_DIR, EXPERIMENT_DIR, BASE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from flowcell_1d.constitutive_variants import (
    DEFAULT_CAPILLARY_BC_BETA,
    DEFAULT_GAS_M,
    DEFAULT_GAS_POWER,
    DEFAULT_LIQUID_MOBILITY,
    DEFAULT_LIQUID_POWER,
    DEFAULT_RAW_VGM_B,
    DEFAULT_RAW_VGM_CAP_S_C,
    capillary_shape_prime_numeric,
    capped_raw_vgm_certificate,
    capped_raw_vgm_endpoint_theory,
    capped_raw_vgm_gas_mobility_numeric,
    finite_slope_diffusion_numeric,
    power_law_gas_mobility_numeric,
    power_law_liquid_mobility_numeric,
    power_law_vgm_diffusion_numeric,
    raw_vgm_endpoint_theory,
    raw_vgm_gas_mobility_numeric,
    vgm_m_endpoint_theory,
    vgm_m_gas_numeric,
)
from flowcell_1d.legacy_1d_artifacts import (
    CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    CONVERGENCE_DEFAULT_LAMBDA_G_B,
)
from flowcell_1d.van_genuchten_m import lm_l_below_cut
from flowcell_1d.vgm_gas_regularization import rational_gas_mobility_numeric

import run_flow_cell_1d_convergence as convergence
import run_relative_bounded_refit as refit


SATURATION_TOL = 1.0e-10
THETAS = (1.0e-2, 5.0e-3, 1.0e-3, 1.0e-4, 3.35e-5)
FIT_GATE_DEFAULT = 1.10
STAGED_GATE_KEYS = ("P", "Pi", "NN", "NW", "NN_inlet")
VARIABLES: tuple[tuple[str, str], ...] = (
    ("P", "P"),
    ("Pi", "Pi"),
    ("VP", "Vp"),
    ("VPi", "Vpi"),
    ("NN", "Ug"),
    ("dNN", "dUg"),
    ("NW", "Ul"),
    ("dNW", "dUl"),
    ("NN_inlet", "E_Ugbot"),
)
SUMMARY_PROFILE_KEYS = {
    "saturation_min",
    "saturation_max",
    "outlet_sign_pass",
    "newton_all_converged",
    "clipping_used",
    "recovery_clip_low_margin_min",
    "recovery_clip_high_margin_min",
    "bulk_recovery_clip_low_margin_min",
    "bulk_recovery_clip_high_margin_min",
    "trace_recovery_clip_low_margin_min",
    "trace_recovery_clip_high_margin_min",
    "s_trace_active_min",
    "s_trace_active_max",
    "s_trace_active_mean_min",
    "s_trace_full_mean_legacy_min",
    "sigma_min_solution_min",
    "sigma_min_iterate_min",
}
PRODUCTION_WINDOWS = {
    1: {"N0": 8, "rmin": 3, "rmax": 10},
    2: {"N0": 8, "rmin": 1, "rmax": 8},
    3: {"N0": 2, "rmin": 2, "rmax": 8},
    4: {"N0": 8, "rmin": 0, "rmax": 5},
}


@dataclass(frozen=True)
class Candidate:
    token: str
    label: str
    family: str
    gas_mobility: str
    liquid_mobility: str = DEFAULT_LIQUID_MOBILITY
    liquid_power: float = DEFAULT_LIQUID_POWER
    gas_power: float = DEFAULT_GAS_POWER
    raw_vgm_b: float = DEFAULT_RAW_VGM_B
    raw_vgm_cap_s_c: float = DEFAULT_RAW_VGM_CAP_S_C
    lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B
    gas_m: float = DEFAULT_GAS_M
    capillary_model: str = CONVERGENCE_DEFAULT_CAPILLARY_MODEL
    capillary_bc_beta: float = DEFAULT_CAPILLARY_BC_BETA
    citation_strength: str = "internal-baseline"
    rationale: str = ""


def _timestamped_artifact_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return EXPLORATORY_ARTIFACTS_DIR / f"constitutive_model_search_{stamp}"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    _ensure_dir(path.parent)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _as_float(value: Any) -> float:
    if value in ("", None):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _bool_value(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "pass"}
    return bool(value)


def _json_float_list(values: list[float] | np.ndarray) -> str:
    return json.dumps([float(value) for value in values], separators=(",", ":"))


def _unique_join(items: list[str]) -> str:
    return "; ".join(dict.fromkeys(item for item in items if item))


def _parse_float_csv(text: str) -> tuple[float, ...]:
    values = tuple(float(item.strip()) for item in str(text).split(",") if item.strip())
    if not values:
        raise ValueError("expected at least one float")
    return values


def _parse_float_pair_csv(text: str) -> tuple[tuple[float, float], ...]:
    pairs: list[tuple[float, float]] = []
    for item in str(text).split(";"):
        token = item.strip()
        if not token:
            continue
        parts = [float(part.strip()) for part in token.split(",") if part.strip()]
        if len(parts) != 2:
            raise ValueError(
                "expected semicolon-separated nL,nG pairs, "
                f"got {token!r}"
            )
        pairs.append((parts[0], parts[1]))
    if not pairs:
        raise ValueError("expected at least one nL,nG pair")
    return tuple(pairs)


def _parse_int_csv(text: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in str(text).split(",") if item.strip())
    if not values:
        raise ValueError("expected at least one integer")
    return values


def _token_float(value: float) -> str:
    return str(float(value)).replace("-", "m").replace(".", "p")


def _raw_vgm_capillary_options() -> tuple[tuple[str, float, str, str], ...]:
    return (
        ("vgm", DEFAULT_CAPILLARY_BC_BETA, "vgm", "VGM capillary"),
        ("leverett-j", DEFAULT_CAPILLARY_BC_BETA, "leverett-j", "Leverett-J capillary"),
        (
            "shifted-brooks-corey",
            0.0,
            "shifted-bc-beta0p0",
            "shifted Brooks-Corey beta=0",
        ),
        (
            "shifted-brooks-corey",
            0.5,
            "shifted-bc-beta0p5",
            "shifted Brooks-Corey beta=0.5",
        ),
        (
            "shifted-brooks-corey",
            1.0,
            "shifted-bc-beta1p0",
            "shifted Brooks-Corey beta=1",
        ),
    )


def _raw_vgm_b_candidates() -> list[Candidate]:
    rows: list[Candidate] = []
    for raw_b in (0.0, -0.18, 1.0):
        b_token = str(int(raw_b)) if float(raw_b).is_integer() else _token_float(raw_b)
        if math.isclose(raw_b, 0.0):
            b_label = "b=0"
            citation_strength = "least-degenerate monotone raw VGM diagnostic"
            rationale = (
                "Raw VGM gas mobility with the least degenerate globally "
                "monotone nonwetting connectivity exponent from the theory note."
            )
        elif raw_b < 0.0:
            b_label = "b=-0.18"
            citation_strength = "high-saturation diagnostic, not globally normalized"
            rationale = (
                "Raw VGM gas mobility with q_G=1 finite endpoint slope; the "
                "theory note predicts global overshoot and loss of monotonicity "
                "because b<0, so this is marked diagnostic."
            )
        else:
            b_label = f"b={raw_b:g}"
            citation_strength = "bounded-curvature monotone raw VGM diagnostic"
            rationale = (
                "Raw VGM gas mobility with bounded endpoint curvature but "
                "stronger high-saturation gas degeneracy."
            )
        for capillary_model, beta, capillary_token, capillary_label in _raw_vgm_capillary_options():
            capillary_suffix = "" if capillary_model == "vgm" else f"-{capillary_token}"
            label_suffix = "" if capillary_model == "vgm" else f" + {capillary_label}"
            rows.append(
                Candidate(
                    token=f"raw-vgm-b{b_token}{capillary_suffix}",
                    label=f"raw VGM gas {b_label}{label_suffix}",
                    family="raw-vgm-b",
                    gas_mobility="raw-vgm",
                    raw_vgm_b=float(raw_b),
                    capillary_model=capillary_model,
                    capillary_bc_beta=float(beta),
                    citation_strength=citation_strength,
                    rationale=rationale,
                )
            )
    return rows


def _capped_vgm_bm0p18_candidates() -> list[Candidate]:
    return [
        Candidate(
            token="capped-vgm-bm0p18-sc0p15",
            label="C2-capped raw VGM gas b=-0.18, s_c=0.15 + VGM capillary",
            family="capped-vgm-bm0p18",
            gas_mobility="capped-raw-vgm",
            raw_vgm_b=-0.18,
            raw_vgm_cap_s_c=0.15,
            citation_strength="capped/normalized VGM manuscript candidate",
            rationale=(
                "Raw VGM b=-0.18 gives q_G=1 at the wet endpoint; "
                "a local C2 dry-end cap removes the raw-law overshoot above one."
            ),
        )
    ]


def _candidate_kwargs(candidate: Candidate) -> dict[str, Any]:
    return {
        "gas_mobility": candidate.gas_mobility,
        "liquid_mobility": candidate.liquid_mobility,
        "liquid_power": float(candidate.liquid_power),
        "gas_power": float(candidate.gas_power),
        "raw_vgm_b": float(candidate.raw_vgm_b),
        "raw_vgm_cap_s_c": float(candidate.raw_vgm_cap_s_c),
        "lambda_g_b": float(candidate.lambda_g_b),
        "gas_m": float(candidate.gas_m),
        "capillary_model": candidate.capillary_model,
        "capillary_bc_beta": float(candidate.capillary_bc_beta),
    }


def _refit_kwargs(candidate: Candidate) -> dict[str, Any]:
    kwargs = _candidate_kwargs(candidate)
    kwargs["model"] = kwargs.pop("gas_mobility")
    return kwargs


def build_candidates(args: argparse.Namespace) -> list[Candidate]:
    candidates: list[Candidate] = [
        Candidate(
            token="baseline-rational-b0p25-vgm",
            label="baseline rational b=0.25 + VGM capillary",
            family="baseline",
            gas_mobility="rational",
            lambda_g_b=0.25,
            citation_strength="material-matched baseline",
            rationale="Historical rational baseline retained for comparison against the capped VGM manuscript closure.",
        )
    ]
    if getattr(args, "candidate_set", "broad") == "trace-debug":
        candidates.extend(
            [
                Candidate(
                    token="vgm-m-mg0p25-vgm",
                    label="VGM gas m_G=0.25 + VGM capillary",
                    family="vgm-m",
                    gas_mobility="vgm-m",
                    gas_m=0.25,
                    citation_strength="asymptotic/general porous-media only",
                    rationale="Original VGM gas algebra with separate gas-shape m_G.",
                ),
                Candidate(
                    token="vgm-linear-mg0p25-leverett-j",
                    label="vgm-linear-mg0p25 + Leverett-J capillary",
                    family="leverett-j",
                    gas_mobility="vgm-m-linear",
                    gas_m=0.25,
                    capillary_model="leverett-j",
                    citation_strength="GDL-adjacent capillary",
                    rationale="PEMFC/GDL Leverett-Udell finite-slope capillary closure.",
                ),
                Candidate(
                    token="rational-linear-leverett-j",
                    label="rational-linear + Leverett-J capillary",
                    family="leverett-j",
                    gas_mobility="rational",
                    lambda_g_b=0.0,
                    capillary_model="leverett-j",
                    citation_strength="GDL-adjacent capillary",
                    rationale="PEMFC/GDL Leverett-Udell finite-slope capillary closure.",
                ),
                Candidate(
                    token="power-nL2-nG2-leverett-j",
                    label="power-law n_L=2, n_G=2 + Leverett-J capillary",
                    family="power-law",
                    gas_mobility="power-law",
                    liquid_mobility="power-law",
                    liquid_power=2.0,
                    gas_power=2.0,
                    capillary_model="leverett-j",
                    citation_strength="generic porous-media closure",
                    rationale=(
                        "Corey/Brooks-Corey style relative mobility with a "
                        "finite-slope Leverett-J capillary diagnostic."
                    ),
                ),
            ]
        )
        seen: set[str] = set()
        return [candidate for candidate in candidates if not (candidate.token in seen or seen.add(candidate.token))]
    if getattr(args, "candidate_set", "broad") == "raw-vgm-b-sweep":
        candidates.extend(_raw_vgm_b_candidates())
        seen: set[str] = set()
        return [candidate for candidate in candidates if not (candidate.token in seen or seen.add(candidate.token))]
    if getattr(args, "candidate_set", "broad") == "capped-vgm-bm0p18":
        candidates.extend(_capped_vgm_bm0p18_candidates())
        seen: set[str] = set()
        return [candidate for candidate in candidates if not (candidate.token in seen or seen.add(candidate.token))]
    mg_values = _parse_float_csv(args.mg_values)
    if args.include_literature_m_sweep:
        for m_g in mg_values:
            candidates.append(
                Candidate(
                    token=f"vgm-m-mg{_token_float(m_g)}-vgm",
                    label=f"VGM gas m_G={m_g:g} + VGM capillary",
                    family="vgm-m",
                    gas_mobility="vgm-m",
                    gas_m=float(m_g),
                    citation_strength=(
                        "asymptotic/general porous-media only"
                        if math.isclose(float(m_g), 0.25)
                        else "parameter sweep"
                    ),
                    rationale="Original VGM gas algebra with separate gas-shape m_G.",
                )
            )
    if args.include_linear_endpoint_vgm_m:
        for m_g in mg_values:
            candidates.append(
                Candidate(
                    token=f"vgm-m-linear-mg{_token_float(m_g)}-vgm",
                    label=f"linear-endpoint VGM gas m_G={m_g:g} + VGM capillary",
                    family="vgm-m-linear",
                    gas_mobility="vgm-m-linear",
                    gas_m=float(m_g),
                    citation_strength="asymptotic VGM-derived",
                    rationale="VGM pore-shape factor with endpoint exponent forced to one.",
                )
            )
    linear_gas_pairs = [
        ("rational-linear", "rational", 0.0, DEFAULT_GAS_M),
        ("vgm-linear-mg0p25", "vgm-m-linear", CONVERGENCE_DEFAULT_LAMBDA_G_B, 0.25),
    ]
    if args.include_leverett_j:
        for prefix, gas_mobility, lambda_g_b, gas_m in linear_gas_pairs:
            candidates.append(
                Candidate(
                    token=f"{prefix}-leverett-j",
                    label=f"{prefix} + Leverett-J capillary",
                    family="leverett-j",
                    gas_mobility=gas_mobility,
                    lambda_g_b=float(lambda_g_b),
                    gas_m=float(gas_m),
                    capillary_model="leverett-j",
                    citation_strength="GDL-adjacent capillary",
                    rationale="PEMFC/GDL Leverett-Udell finite-slope capillary closure.",
                )
            )
    if args.include_shifted_brooks_corey:
        for beta in (0.0, 0.5, 1.0):
            for prefix, gas_mobility, lambda_g_b, gas_m in linear_gas_pairs:
                candidates.append(
                    Candidate(
                        token=f"{prefix}-shifted-bc-beta{_token_float(beta)}",
                        label=f"{prefix} + shifted Brooks-Corey beta={beta:g}",
                        family="shifted-brooks-corey",
                        gas_mobility=gas_mobility,
                        lambda_g_b=float(lambda_g_b),
                        gas_m=float(gas_m),
                        capillary_model="shifted-brooks-corey",
                        capillary_bc_beta=float(beta),
                        citation_strength="physically motivated finite-slope diagnostic",
                        rationale="Finite-slope p_c(1)=0 J-like shifted Brooks-Corey diagnostic.",
                    )
                )
    if getattr(args, "include_power_law_mobilities", False):
        capillary_options = [
            ("vgm", DEFAULT_CAPILLARY_BC_BETA, "VGM capillary"),
            ("leverett-j", DEFAULT_CAPILLARY_BC_BETA, "Leverett-J capillary"),
            ("shifted-brooks-corey", 0.5, "shifted Brooks-Corey beta=0.5"),
        ]
        for liquid_power, gas_power in _parse_float_pair_csv(args.power_law_exponents):
            for capillary_model, beta, capillary_label in capillary_options:
                beta_token = (
                    ""
                    if capillary_model != "shifted-brooks-corey"
                    else f"-beta{_token_float(beta)}"
                )
                candidates.append(
                    Candidate(
                        token=(
                            f"power-nL{_token_float(liquid_power)}-"
                            f"nG{_token_float(gas_power)}-{capillary_model}{beta_token}"
                        ),
                        label=(
                            f"power-law n_L={liquid_power:g}, n_G={gas_power:g} "
                            f"+ {capillary_label}"
                        ),
                        family="power-law",
                        gas_mobility="power-law",
                        liquid_mobility="power-law",
                        liquid_power=float(liquid_power),
                        gas_power=float(gas_power),
                        capillary_model=capillary_model,
                        capillary_bc_beta=float(beta),
                        citation_strength="generic porous-media closure",
                        rationale=(
                            "Corey/Brooks-Corey style power-law relative "
                            "mobilities for an effective spacer-scale closure."
                        ),
                    )
                )
    seen: set[str] = set()
    unique: list[Candidate] = []
    for candidate in candidates:
        if candidate.token not in seen:
            seen.add(candidate.token)
            unique.append(candidate)
    return unique


def _gas_values(candidate: Candidate, saturation: np.ndarray) -> np.ndarray:
    if candidate.gas_mobility == "rational":
        return rational_gas_mobility_numeric(saturation, candidate.lambda_g_b)
    if candidate.gas_mobility == "raw-vgm":
        return raw_vgm_gas_mobility_numeric(
            saturation,
            b=candidate.raw_vgm_b,
            m=DEFAULT_GAS_M,
        )
    if candidate.gas_mobility == "capped-raw-vgm":
        return capped_raw_vgm_gas_mobility_numeric(
            saturation,
            b=candidate.raw_vgm_b,
            m=DEFAULT_GAS_M,
            s_c=candidate.raw_vgm_cap_s_c,
        )
    if candidate.gas_mobility == "vgm-m":
        return vgm_m_gas_numeric(saturation, m_g=candidate.gas_m)
    if candidate.gas_mobility == "vgm-m-linear":
        return vgm_m_gas_numeric(saturation, m_g=candidate.gas_m, linear_endpoint=True)
    if candidate.gas_mobility == "power-law":
        return power_law_gas_mobility_numeric(saturation, power=candidate.gas_power)
    raise ValueError(f"unsupported search gas mobility {candidate.gas_mobility!r}")


def _liquid_values(candidate: Candidate, saturation: np.ndarray) -> np.ndarray:
    if candidate.liquid_mobility == "power-law":
        return power_law_liquid_mobility_numeric(saturation, power=candidate.liquid_power)
    return lm_l_below_cut(np.clip(saturation, 1.0e-12, 1.0), 0.5, 0.59)


def physical_shape_check(candidate: Candidate) -> dict[str, Any]:
    failures: list[str] = []
    warnings: list[str] = []
    diagnostic_reasons: list[str] = []
    grid = np.unique(
        np.concatenate(
            (
                np.linspace(0.0, 0.99, 6000, endpoint=False),
                1.0 - np.geomspace(1.0e-12, 1.0e-2, 6000),
                np.asarray([1.0]),
            )
        )
    )
    values = _gas_values(candidate, grid)
    if not np.all(np.isfinite(values)):
        failures.append("non-finite gas mobility")
    if abs(float(values[0]) - 1.0) > 5.0e-10:
        failures.append(f"lambda_G(0)={float(values[0]):.6e}")
    if abs(float(values[-1])) > 5.0e-10:
        failures.append(f"lambda_G(1)={float(values[-1]):.6e}")
    if float(np.nanmin(values)) < -1.0e-10:
        failures.append("negative gas mobility")
    gas_overshoot = float(np.nanmax(values) - 1.0)
    if gas_overshoot > 1.0e-8:
        if candidate.gas_mobility == "raw-vgm" and candidate.raw_vgm_b < 0.0:
            diagnostic_reasons.append(
                "raw VGM b<0: theory note predicts lambda_G initially overshoots above one"
            )
        else:
            failures.append(f"lambda_G overshoots one by {gas_overshoot:.6e}")
    if float(np.nanmax(np.diff(values))) > 1.0e-8:
        if candidate.gas_mobility == "raw-vgm" and candidate.raw_vgm_b < 0.0:
            diagnostic_reasons.append(
                "raw VGM b<0: theory note predicts loss of global monotone decrease"
            )
        else:
            failures.append("gas mobility is not monotone decreasing")
    theta = np.asarray(THETAS, dtype=float)
    endpoint_values = _gas_values(candidate, 1.0 - theta)
    finite = np.isfinite(endpoint_values) & (endpoint_values > 0.0)
    if np.count_nonzero(finite) >= 2:
        slope, intercept = np.polyfit(np.log(theta[finite]), np.log(endpoint_values[finite]), 1)
        endpoint_q = float(slope)
        endpoint_coefficient = float(np.exp(intercept))
    else:
        endpoint_q = float("nan")
        endpoint_coefficient = float("nan")
    if candidate.gas_mobility == "rational":
        endpoint_q_theory = 1.0
        endpoint_coefficient_theory = 1.0 + float(candidate.lambda_g_b)
    elif candidate.gas_mobility in {"vgm-m", "vgm-m-linear"}:
        endpoint_q_theory, endpoint_coefficient_theory = vgm_m_endpoint_theory(
            m_g=candidate.gas_m,
            linear_endpoint=candidate.gas_mobility == "vgm-m-linear",
        )
    elif candidate.gas_mobility == "raw-vgm":
        endpoint_q_theory, endpoint_coefficient_theory = raw_vgm_endpoint_theory(
            b=candidate.raw_vgm_b,
            m=DEFAULT_GAS_M,
        )
    elif candidate.gas_mobility == "capped-raw-vgm":
        endpoint_q_theory, endpoint_coefficient_theory = capped_raw_vgm_endpoint_theory(
            b=candidate.raw_vgm_b,
            m=DEFAULT_GAS_M,
            s_c=candidate.raw_vgm_cap_s_c,
        )
    elif candidate.gas_mobility == "power-law":
        endpoint_q_theory = float(candidate.gas_power)
        endpoint_coefficient_theory = 1.0
    else:
        endpoint_q_theory = float("nan")
        endpoint_coefficient_theory = float("nan")
    endpoint_close_to_linear = np.isfinite(endpoint_q) and abs(endpoint_q - 1.0) <= 0.15
    endpoint_theory_close_to_linear = (
        np.isfinite(endpoint_q_theory) and abs(endpoint_q_theory - 1.0) <= 0.15
    )
    if (
        candidate.gas_mobility not in {"power-law", "raw-vgm", "capped-raw-vgm"}
        and not (endpoint_close_to_linear or endpoint_theory_close_to_linear)
    ):
        failures.append(f"gas endpoint exponent not close to one: q={endpoint_q:.4g}")
    if (
        candidate.gas_mobility == "power-law"
        and (not np.isfinite(endpoint_q_theory) or endpoint_q_theory <= 0.0)
    ):
        failures.append(f"gas power-law exponent must be positive: q={endpoint_q_theory:.4g}")

    capillary_diffusion_min = float("nan")
    capillary_prime_min = float("nan")
    capillary_finite_slope = candidate.capillary_model != "vgm"
    liquid = _liquid_values(candidate, grid)
    if not np.all(np.isfinite(liquid)):
        failures.append("non-finite liquid mobility")
    if abs(float(liquid[0])) > 5.0e-8:
        failures.append(f"lambda_L(0)={float(liquid[0]):.6e}")
    if abs(float(liquid[-1]) - 1.0) > 5.0e-8:
        failures.append(f"lambda_L(1)={float(liquid[-1]):.6e}")
    if float(np.nanmin(liquid)) < -1.0e-10:
        failures.append("negative liquid mobility")
    if float(np.nanmin(np.diff(liquid))) < -1.0e-8:
        failures.append("liquid mobility is not monotone increasing")
    if candidate.capillary_model == "vgm":
        if candidate.liquid_mobility == "power-law":
            D = power_law_vgm_diffusion_numeric(
                grid[1:],
                liquid_power=candidate.liquid_power,
                R=0.0089,
                m=0.59,
            )
            capillary_diffusion_min = float(np.nanmin(D))
            if capillary_diffusion_min <= 0.0:
                failures.append("power-law/VGM D=-lambda_L p_c' is not positive")
            warnings.append("VGM capillary uses a high-saturation diffusion continuation")
        else:
            warnings.append("VGM capillary derivative remains singular near s=1")
    else:
        interior_grid = grid[1:]
        theta_grid = 1.0 - interior_grid
        prime = capillary_shape_prime_numeric(
            theta_grid,
            capillary_model=candidate.capillary_model,
            beta=candidate.capillary_bc_beta,
        )
        capillary_prime_min = float(np.nanmin(prime))
        if capillary_prime_min <= 0.0:
            failures.append("finite-slope capillary derivative is not positive")
        lambda_l = _liquid_values(candidate, interior_grid)
        D = finite_slope_diffusion_numeric(
            interior_grid,
            lambda_l,
            R=0.0089,
            capillary_model=candidate.capillary_model,
            beta=candidate.capillary_bc_beta,
        )
        capillary_diffusion_min = float(np.nanmin(D))
        if capillary_diffusion_min <= 0.0:
            failures.append("D=-lambda_L p_c' is not positive")

    cap_certificate_fields: dict[str, Any] = {
        "cap_lambda_sc": float("nan"),
        "cap_A": float("nan"),
        "cap_alpha": float("nan"),
        "cap_beta": float("nan"),
        "cap_a": float("nan"),
        "cap_b": float("nan"),
        "cap_c": float("nan"),
        "cap_q_min": float("nan"),
        "cap_q_argmin": float("nan"),
        "cap_certificate_pass": False,
        "cap_splice_value_residual": float("nan"),
        "cap_splice_first_residual": float("nan"),
        "cap_splice_second_residual": float("nan"),
    }
    if candidate.gas_mobility == "capped-raw-vgm":
        try:
            certificate = capped_raw_vgm_certificate(
                b=candidate.raw_vgm_b,
                m=DEFAULT_GAS_M,
                s_c=candidate.raw_vgm_cap_s_c,
            )
            cap_certificate_fields.update(
                {
                    "cap_lambda_sc": certificate.lambda_sc,
                    "cap_A": certificate.A,
                    "cap_alpha": certificate.alpha,
                    "cap_beta": certificate.beta,
                    "cap_a": certificate.cap_a,
                    "cap_b": certificate.cap_b,
                    "cap_c": certificate.cap_c,
                    "cap_q_min": certificate.q_min,
                    "cap_q_argmin": certificate.q_argmin,
                    "cap_certificate_pass": certificate.certificate_pass,
                    "cap_splice_value_residual": certificate.splice_value_residual,
                    "cap_splice_first_residual": certificate.splice_first_residual,
                    "cap_splice_second_residual": certificate.splice_second_residual,
                }
            )
            if not certificate.certificate_pass:
                failures.append("capped raw VGM dry-end monotonicity/C2 certificate failed")
        except Exception as exc:
            failures.append(f"capped raw VGM certificate failed: {exc}")

    if diagnostic_reasons:
        warnings.append(_unique_join(diagnostic_reasons))
    standard_shape_pass = not failures and not diagnostic_reasons
    return {
        "candidate": candidate.token,
        "label": candidate.label,
        "family": candidate.family,
        "gas_mobility": candidate.gas_mobility,
        "liquid_mobility": candidate.liquid_mobility,
        "liquid_power": float(candidate.liquid_power),
        "gas_power": float(candidate.gas_power),
        "raw_vgm_b": float(candidate.raw_vgm_b),
        "raw_vgm_cap_s_c": float(candidate.raw_vgm_cap_s_c),
        "lambda_g_b": float(candidate.lambda_g_b),
        "gas_m": float(candidate.gas_m),
        "capillary_model": candidate.capillary_model,
        "capillary_bc_beta": float(candidate.capillary_bc_beta),
        "shape_pass": not failures,
        "shape_standard_admissible": standard_shape_pass,
        "diagnostic_candidate": bool(diagnostic_reasons),
        "diagnostic_reason": _unique_join(diagnostic_reasons),
        "shape_failure_reason": _unique_join(failures),
        "shape_warnings": _unique_join(warnings),
        "min_lambda_G": float(np.nanmin(values)),
        "max_lambda_G": float(np.nanmax(values)),
        "gas_overshoot_above_one": gas_overshoot,
        "endpoint_q_fit": endpoint_q,
        "endpoint_coefficient_fit": endpoint_coefficient,
        "endpoint_q_theory": endpoint_q_theory,
        "endpoint_coefficient_theory": endpoint_coefficient_theory,
        "capillary_finite_slope": capillary_finite_slope,
        "capillary_prime_min": capillary_prime_min,
        "capillary_diffusion_min": capillary_diffusion_min,
        "citation_strength": candidate.citation_strength,
        "rationale": candidate.rationale,
        **cap_certificate_fields,
    }


def fit_rate(refinement: np.ndarray, values: np.ndarray) -> dict[str, Any]:
    refinement = np.asarray(refinement, dtype=float)
    values = np.asarray(values, dtype=float)
    mask = np.isfinite(refinement) & np.isfinite(values) & (np.abs(values) > 0.0)
    if np.count_nonzero(mask) < 2:
        return {
            "slope": float("nan"),
            "r2": float("nan"),
            "local_rates": [],
            "fit_points": int(np.count_nonzero(mask)),
            "comments": "too few positive finite points",
        }
    x = refinement[mask]
    y = np.log2(np.abs(values[mask]))
    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * x + intercept
    residual = y - predicted
    total = y - float(np.mean(y))
    ss_res = float(np.sum(residual * residual))
    ss_tot = float(np.sum(total * total))
    r2 = 1.0 if ss_tot == 0.0 else 1.0 - ss_res / ss_tot
    local_rates = np.log2(np.abs(values[mask][:-1]) / np.abs(values[mask][1:]))
    comments: list[str] = []
    display_rate = float(-slope)
    if not np.isfinite(display_rate) or display_rate <= 0.0:
        comments.append("nonpositive_rate")
    if np.isfinite(r2) and r2 < 0.97:
        comments.append("low_r2")
    if local_rates.size and float(np.max(local_rates) - np.min(local_rates)) > 1.0:
        comments.append("unstable_local_rates")
    return {
        "slope": display_rate,
        "r2": float(np.clip(r2, -np.inf, 1.0)),
        "local_rates": [float(value) for value in local_rates],
        "fit_points": int(np.count_nonzero(mask)),
        "comments": _unique_join(comments),
    }


def summarize_convergence(csv_path: Path, sigma_rows: list[dict[str, Any]]) -> dict[str, Any]:
    df = pd.read_csv(csv_path)
    refinement = df["refinement"].to_numpy(dtype=float)
    summary: dict[str, Any] = {
        "csv": str(csv_path),
        "saturation_min": float(df["s_min"].min()),
        "saturation_max": float(df["s_max"].max()),
        "newton_all_converged": bool(df["newton_converged"].astype(bool).all()) if "newton_converged" in df else True,
        "outlet_sign_pass": bool(
            float(df["ug_out"].min()) * float(df["ug_out"].max()) > 0.0
            and float(df["ul_out"].min()) * float(df["ul_out"].max()) > 0.0
        ),
    }
    low_margin = float(df["recovery_clip_low_margin"].min()) if "recovery_clip_low_margin" in df else float("nan")
    high_margin = float(df["recovery_clip_high_margin"].min()) if "recovery_clip_high_margin" in df else float("nan")
    if "bulk_recovery_clip_low_margin" in df:
        summary["bulk_recovery_clip_low_margin_min"] = float(df["bulk_recovery_clip_low_margin"].min())
    if "bulk_recovery_clip_high_margin" in df:
        summary["bulk_recovery_clip_high_margin_min"] = float(df["bulk_recovery_clip_high_margin"].min())
    if "trace_recovery_clip_low_margin" in df:
        summary["trace_recovery_clip_low_margin_min"] = float(df["trace_recovery_clip_low_margin"].min())
    if "trace_recovery_clip_high_margin" in df:
        summary["trace_recovery_clip_high_margin_min"] = float(df["trace_recovery_clip_high_margin"].min())
    if "s_trace_active_min" in df:
        summary["s_trace_active_min"] = float(df["s_trace_active_min"].min())
        summary["s_trace_active_max"] = float(df["s_trace_active_max"].max())
        summary["s_trace_active_mean_min"] = float(df["s_trace_active_mean"].min())
    if "s_trace_full_mean_legacy" in df:
        summary["s_trace_full_mean_legacy_min"] = float(df["s_trace_full_mean_legacy"].min())
    summary["clipping_used"] = bool(
        (np.isfinite(low_margin) and low_margin < -SATURATION_TOL)
        or (np.isfinite(high_margin) and high_margin < -SATURATION_TOL)
    )
    summary["recovery_clip_low_margin_min"] = low_margin
    summary["recovery_clip_high_margin_min"] = high_margin
    for profile_key, csv_name in VARIABLES:
        rate_info = fit_rate(refinement, df[csv_name].to_numpy(dtype=float))
        summary[f"rate_{profile_key}"] = rate_info["slope"]
        summary[f"rate_{profile_key}_r2"] = rate_info["r2"]
        summary[f"rate_{profile_key}_local"] = _json_float_list(rate_info["local_rates"])
        summary[f"rate_{profile_key}_comments"] = rate_info["comments"]
    if sigma_rows:
        summary["sigma_min_solution_min"] = float(np.min([_as_float(row.get("sigma_min_star")) for row in sigma_rows]))
        summary["sigma_min_iterate_min"] = float(np.min([_as_float(row.get("min_k_sigma_min")) for row in sigma_rows]))
    else:
        summary["sigma_min_solution_min"] = float("nan")
        summary["sigma_min_iterate_min"] = float("nan")
    return summary


def convergence_gate(summary: dict[str, Any]) -> tuple[bool, str]:
    failures: list[str] = []
    for key in STAGED_GATE_KEYS:
        rate = _as_float(summary.get(f"rate_{key}"))
        if not np.isfinite(rate) or rate < 0.9:
            failures.append(f"{key} rate < 0.9")
    if _as_float(summary.get("saturation_min")) < -SATURATION_TOL:
        failures.append("saturation below 0")
    if _as_float(summary.get("saturation_max")) > 1.0 + SATURATION_TOL:
        failures.append("saturation above 1")
    if not _bool_value(summary.get("newton_all_converged", False)):
        failures.append("Newton did not converge on all rows")
    if not _bool_value(summary.get("outlet_sign_pass", False)):
        failures.append("outlet signs are not stable")
    if _bool_value(summary.get("clipping_used", False)):
        failures.append("inverse recovery clipping used")
    sigma_solution = _as_float(summary.get("sigma_min_solution_min"))
    sigma_iterate = _as_float(summary.get("sigma_min_iterate_min"))
    if np.isfinite(sigma_solution) and sigma_solution <= convergence.SIGMA_MIN_HARD_FAIL_THRESHOLD:
        failures.append("solution sigma_min below hard threshold")
    if np.isfinite(sigma_iterate) and sigma_iterate <= convergence.SIGMA_MIN_HARD_FAIL_THRESHOLD:
        failures.append("iterate sigma_min below hard threshold")
    return not failures, _unique_join(failures)


def run_ladder(
    candidate: Candidate,
    *,
    artifact_dir: Path,
    degree: int,
    N0: int,
    refinement_min: int,
    refinement_max: int,
    k_yy_scale: float,
    args: argparse.Namespace,
) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    sim_dir = _ensure_dir(artifact_dir / "simulations" / candidate.token / f"d{degree}")
    old_sim_dir = convergence.SIMULATION_DIR
    convergence.SIMULATION_DIR = sim_dir
    try:
        csv_path, sigma_rows = convergence.write_convergence_csv(
            N=int(N0),
            k=int(degree),
            varphi=float(args.varphi),
            refinement_min=int(refinement_min),
            refinement_max=int(refinement_max),
            sigma_min_diagnostics=not bool(args.no_sigma_min_diagnostics),
            sigma_min_refinement_max=int(refinement_max),
            sigma_run_label=candidate.token,
            k_yy_scale=float(k_yy_scale),
            enforce_trace_bounds=bool(args.enforce_trace_bounds),
            **_candidate_kwargs(candidate),
        )
        if sigma_rows:
            convergence.write_sigma_summary(
                sigma_rows,
                N=int(N0),
                varphi=float(args.varphi),
                label=candidate.token,
            )
        return csv_path, [dict(row) for row in sigma_rows], summarize_convergence(csv_path, [dict(row) for row in sigma_rows])
    finally:
        convergence.SIMULATION_DIR = old_sim_dir


def literature_rows(candidates: list[Candidate]) -> list[dict[str, Any]]:
    anchors = [
        {
            "topic": "RO/spacer hydraulic permeability",
            "source": "Spiral-wound/RO spacer transport literature",
            "url": "https://www.sciencedirect.com/topics/engineering/feed-spacer",
            "citation_strength": "same-device context",
            "note": "Supports treating the spacer as an effective hydraulic medium but does not provide material-matched two-phase relative-permeability curves.",
        },
        {
            "topic": "Corey/Brooks-Corey power-law relative permeability",
            "source": "Classical multiphase porous-media closure family",
            "url": "https://doi.org/10.2118/45-01-01",
            "citation_strength": "generic porous-media closure",
            "note": "Motivates lambda_L=s^n and lambda_G=(1-s)^m style effective relative mobilities when material-specific curves are unavailable.",
        },
        {
            "topic": "Leverett/J capillary pressure",
            "source": "LaManna et al. 2014, Journal of Power Sources",
            "url": "https://www.sciencedirect.com/science/article/pii/S037877531401218X",
            "citation_strength": "GDL-adjacent capillary",
            "note": "Experimentally derives semi-empirical Leverett function relationships for fuel-cell diffusion media/MPL/CL materials.",
        },
        {
            "topic": "standard Leverett-Udell polynomial",
            "source": "Carbon-paper GDL capillary-pressure study",
            "url": "https://www.sciencedirect.com/science/article/abs/pii/S0017931011004947",
            "citation_strength": "GDL-adjacent capillary",
            "note": "Records standard Leverett-Udell polynomial used in PEMFC GDL two-phase models.",
        },
        {
            "topic": "Leverett background",
            "source": "Leverett J-function prediction overview",
            "url": "https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0162123",
            "citation_strength": "general porous-media capillary",
            "note": "Summarizes Leverett scaling as a capillary-pressure data comparison method.",
        },
        {
            "topic": "GDL relative permeability caution",
            "source": "Holzer/Muench GDL microstructure-property Part I",
            "url": "https://www.sciencedirect.com/science/article/pii/S0013468617300300",
            "citation_strength": "GDL-adjacent caution",
            "note": "Notes GDL transport closures need material-specific fits and saturation alone is not complete.",
        },
        {
            "topic": "GDL relative permeability caution",
            "source": "Holzer/Muench GDL microstructure-property Part II",
            "url": "https://www.sciencedirect.com/science/article/pii/S0013468617309222",
            "citation_strength": "GDL-adjacent caution",
            "note": "Shows complex S-shaped relative-permeability behavior in pressure-induced GDL water injection.",
        },
        {
            "topic": "PEMFC parameter uncertainty",
            "source": "Vetter et al. parameter uncertainty",
            "url": "https://www.sciencedirect.com/science/article/abs/pii/S0378775319310110",
            "citation_strength": "GDL-adjacent caution",
            "note": "Uses VGM/Mualem in PEMFC modeling but notes partially saturated GDL relative permeability remains active research.",
        },
    ]
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        rows.append(
            {
                "candidate": candidate.token,
                "label": candidate.label,
                "candidate_citation_strength": candidate.citation_strength,
                "candidate_rationale": candidate.rationale,
                "m_G": float(candidate.gas_m),
                "liquid_mobility": candidate.liquid_mobility,
                "liquid_power": float(candidate.liquid_power),
                "gas_power": float(candidate.gas_power),
                "raw_vgm_b": float(candidate.raw_vgm_b),
                "raw_vgm_cap_s_c": float(candidate.raw_vgm_cap_s_c),
                "capillary_model": candidate.capillary_model,
                "note": (
                    "Power-law mobilities are generic porous-media closures, not "
                    "RO-spacer measurements; J-function candidates are capillary-pressure, "
                    "not gas-mobility, citations."
                ),
            }
        )
    return rows + anchors


def _fit_candidate(
    candidate: Candidate,
    *,
    p_fin: float,
    averaged: list[dict[str, float]],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    options: dict[str, float | int] = {"xatol": args.fit_xatol, "pi_xatol": args.pi_xatol}
    if args.fit_maxiter is not None:
        options["maxiter"] = int(args.fit_maxiter)
    _rows, best, residuals = refit._run_multistart(
        starts=[(float(args.start_k), float(args.start_pi))],
        k_bounds=(float(args.k_bounds[0]), float(args.k_bounds[1])),
        pi_bounds=(float(args.pi_bounds[0]), float(args.pi_bounds[1])),
        optimizer_method="ReducedScalar",
        optimizer_options=options,
        p_fin=p_fin,
        averaged=averaged,
        k=int(args.fit_k),
        varphi=float(args.varphi),
        num_refinements=int(args.fit_refinements),
        **_refit_kwargs(candidate),
    )
    return dict(best), [dict(row) for row in residuals]


def _apply_fit(row: dict[str, Any], best: dict[str, Any], residuals: list[dict[str, Any]]) -> None:
    gas = [_as_float(item["gas_signed_relative_residual"]) for item in residuals]
    water = [_as_float(item["water_signed_relative_residual"]) for item in residuals]
    row.update(
        {
            "K_star": float(best["final_k_yy_scale"]),
            "Q_pi_star": float(best["final_pi_scale"]),
            "gas_term": float(best["gas_term"]),
            "water_term": float(best["water_term"]),
            "weighted_objective": float(best["objective"]),
            "max_gas_relative_residual": float(np.nanmax(np.abs(gas))),
            "max_water_relative_residual": float(np.nanmax(np.abs(water))),
            "signed_gas_residuals": _json_float_list(gas),
            "signed_water_residuals": _json_float_list(water),
            "fit_success": bool(best["success"]),
            "fit_message": str(best["message"]),
        }
    )


def _recommendation(profile_rows: list[dict[str, Any]], baseline_token: str) -> str:
    has_reviewer_gate = any("reviewer_gate_pass" in row for row in profile_rows)
    if has_reviewer_gate:
        replacement = [
            row for row in profile_rows
            if row.get("candidate") != baseline_token
            and not _bool_value(row.get("diagnostic_candidate", False))
            and _bool_value(row.get("reviewer_gate_pass", False))
        ]
        if replacement:
            replacement.sort(
                key=lambda row: (
                    _as_float(row.get("weighted_objective", float("inf"))),
                    str(row.get("candidate", "")),
                )
            )
            best = replacement[0]
            return f"PROMOTE_CANDIDATE:{best['candidate']}"
        baseline = next((row for row in profile_rows if row.get("candidate") == baseline_token), None)
        if baseline is not None and _bool_value(baseline.get("reviewer_gate_pass", False)):
            return "KEEP_RATIONAL_BASELINE"
        return "NO_CANDIDATE_PASSED_REVIEWER_GATE_RECONCILE_BASELINE"

    replacement = [
        row for row in profile_rows
        if row.get("candidate") != baseline_token
        and not _bool_value(row.get("diagnostic_candidate", False))
        and _bool_value(row.get("production_gate_pass", row.get("staged_gate_pass", False)))
        and _bool_value(row.get("fit_gate_pass", False))
        and _bool_value(row.get("shape_pass", False))
    ]
    if replacement:
        replacement.sort(
            key=lambda row: (
                _as_float(row.get("weighted_objective", float("inf"))),
                -_as_float(row.get("rate_NN_d1", 0.0)),
                -_as_float(row.get("rate_NW_d1", 0.0)),
            )
        )
        best = replacement[0]
        return f"PROMOTE_CANDIDATE:{best['candidate']}"
    baseline = next((row for row in profile_rows if row.get("candidate") == baseline_token), None)
    if baseline is not None and _bool_value(baseline.get("staged_gate_pass", False)):
        return "KEEP_RATIONAL_BASELINE"
    return "NO_CANDIDATE_PASSED_GATE_RECONCILE_BASELINE"


def _write_summary(
    path: Path,
    *,
    profile_rows: list[dict[str, Any]],
    recommendation: str,
    baseline_objective: float,
    args: argparse.Namespace,
) -> None:
    sorted_rows = sorted(
        profile_rows,
        key=lambda row: (
            not _bool_value(row.get("production_gate_pass", row.get("staged_gate_pass", False))),
            not _bool_value(row.get("fit_gate_pass", False)),
            not _bool_value(row.get("shape_pass", False)),
            _as_float(row.get("weighted_objective", float("inf"))),
        ),
    )
    lines = [
        "# Constitutive Model Search Summary",
        "",
        f"- Recommendation: `{recommendation}`.",
        f"- Baseline objective: `{baseline_objective:.10g}`.",
        f"- Fit gate: objective <= `{float(args.fit_objective_relative_limit):.3g}` x same-run baseline.",
        f"- Candidate count: `{len(profile_rows)}`.",
        "",
        "| rank | candidate | physical | fit | staged | hard production d1-3 | advisory d4 | objective | notes |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rank, row in enumerate(sorted_rows, start=1):
        lines.append(
            "| "
            f"{rank} | `{row.get('candidate', '')}` | "
            f"{bool(row.get('shape_pass', False))} | "
            f"{bool(row.get('fit_gate_pass', False))} | "
            f"{bool(row.get('staged_gate_pass', False))} | "
            f"{bool(row.get('production_gate_pass', False))} | "
            f"{bool(row.get('production_advisory_d4_gate_pass', False))} | "
            f"{_as_float(row.get('weighted_objective', float('nan'))):.6g} | "
            f"{row.get('failure_reason', '') or row.get('shape_warnings', '')} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rate_map(rate_rows: list[dict[str, Any]]) -> dict[tuple[str, str, int, str], float]:
    return {
        (
            str(row.get("candidate", "")),
            str(row.get("stage", "")),
            int(row.get("degree", -1)),
            str(row.get("variable_key", "")),
        ): _as_float(row.get("rate"))
        for row in rate_rows
    }


def _relative_rate_gate(
    *,
    candidate: str,
    baseline: str,
    stage: str,
    degrees: tuple[int, ...],
    rates: dict[tuple[str, str, int, str], float],
) -> tuple[bool, str]:
    if candidate == baseline:
        return True, ""
    reasons: list[str] = []
    for degree in degrees:
        for key in STAGED_GATE_KEYS:
            base_rate = rates.get((baseline, stage, int(degree), key), float("nan"))
            candidate_rate = rates.get((candidate, stage, int(degree), key), float("nan"))
            if not np.isfinite(base_rate):
                continue
            if not np.isfinite(candidate_rate):
                reasons.append(f"d{degree}:{key} missing")
            elif candidate_rate + 1.0e-10 < base_rate:
                reasons.append(f"d{degree}:{key} {candidate_rate:.3g}<{base_rate:.3g}")
    return not reasons, _unique_join(reasons)


def _clipping_regression_gate(
    *,
    row: dict[str, Any],
    baseline: dict[str, Any],
    screen_degree: int,
    production_degrees: tuple[int, ...],
) -> tuple[bool, str]:
    reasons: list[str] = []
    margin_keys = (
        "recovery_clip_low_margin_min",
        "recovery_clip_high_margin_min",
        "bulk_recovery_clip_low_margin_min",
        "bulk_recovery_clip_high_margin_min",
        "trace_recovery_clip_low_margin_min",
        "trace_recovery_clip_high_margin_min",
    )
    stages = [("", int(screen_degree))]
    stages.extend(("production_", int(degree)) for degree in production_degrees)
    for prefix, degree in stages:
        base_clipped = _bool_value(baseline.get(f"{prefix}clipping_used_d{degree}", False))
        candidate_clipped = _bool_value(row.get(f"{prefix}clipping_used_d{degree}", False))
        if candidate_clipped and not base_clipped:
            reasons.append(f"{prefix or 'staged_'}d{degree}: clipping used")
        for key in margin_keys:
            base_margin = _as_float(baseline.get(f"{prefix}{key}_d{degree}"))
            candidate_margin = _as_float(row.get(f"{prefix}{key}_d{degree}"))
            if np.isfinite(base_margin) and np.isfinite(candidate_margin):
                if candidate_margin + SATURATION_TOL < base_margin:
                    reasons.append(
                        f"{prefix or 'staged_'}d{degree}:{key} "
                        f"{candidate_margin:.3g}<{base_margin:.3g}"
                    )
    return not reasons, _unique_join(reasons)


def _annotate_reviewer_gates(
    *,
    profile_rows: list[dict[str, Any]],
    rate_rows: list[dict[str, Any]],
    baseline_token: str,
    screen_degree: int,
    production_degrees: tuple[int, ...],
) -> None:
    baseline = next(row for row in profile_rows if row.get("candidate") == baseline_token)
    rates = _rate_map(rate_rows)
    hard_production_degrees = tuple(
        int(degree) for degree in production_degrees if int(degree) in (1, 2, 3)
    )
    advisory_production_degrees = tuple(
        int(degree) for degree in production_degrees if int(degree) == 4
    )
    for row in profile_rows:
        candidate = str(row.get("candidate", ""))
        shape_gate = _bool_value(row.get("shape_pass", False)) and (
            _bool_value(row.get("shape_standard_admissible", False))
            or _bool_value(row.get("diagnostic_candidate", False))
        )
        staged_pass, staged_reason = _relative_rate_gate(
            candidate=candidate,
            baseline=baseline_token,
            stage="staged",
            degrees=(int(screen_degree),),
            rates=rates,
        )
        production_pass, production_reason = _relative_rate_gate(
            candidate=candidate,
            baseline=baseline_token,
            stage="production",
            degrees=hard_production_degrees,
            rates=rates,
        )
        advisory_pass, advisory_reason = _relative_rate_gate(
            candidate=candidate,
            baseline=baseline_token,
            stage="production",
            degrees=advisory_production_degrees,
            rates=rates,
        )
        clipping_pass, clipping_reason = _clipping_regression_gate(
            row=row,
            baseline=baseline,
            screen_degree=int(screen_degree),
            production_degrees=hard_production_degrees,
        )
        row["reviewer_shape_gate_pass"] = bool(shape_gate)
        row["reviewer_fit_gate_pass"] = bool(row.get("fit_gate_pass", False))
        row["reviewer_staged_rate_pass"] = bool(staged_pass)
        row["reviewer_staged_rate_reason"] = staged_reason
        row["reviewer_production_rate_pass"] = bool(production_pass)
        row["reviewer_production_rate_reason"] = production_reason
        row["reviewer_hard_production_degrees"] = ",".join(
            str(degree) for degree in hard_production_degrees
        )
        row["reviewer_advisory_d4_rate_pass"] = bool(advisory_pass)
        row["reviewer_advisory_d4_rate_reason"] = advisory_reason
        row["reviewer_no_clipping_regression"] = bool(clipping_pass)
        row["reviewer_clipping_reason"] = clipping_reason
        row["reviewer_gate_pass"] = bool(
            shape_gate
            and row["reviewer_fit_gate_pass"]
            and staged_pass
            and production_pass
            and clipping_pass
        )


def _write_reviewer_gate_summary(
    path: Path,
    *,
    profile_rows: list[dict[str, Any]],
    baseline_token: str,
) -> None:
    fit_pass_rows = [
        row for row in profile_rows
        if row.get("candidate") == baseline_token or _bool_value(row.get("fit_gate_pass", False))
    ]
    fit_pass_rows.sort(
        key=lambda row: (
            row.get("candidate") != baseline_token,
            _as_float(row.get("fit_objective_relative_to_baseline", float("inf"))),
            str(row.get("candidate", "")),
        )
    )
    replacements = [
        row for row in profile_rows
        if row.get("candidate") != baseline_token
        and _bool_value(row.get("reviewer_gate_pass", False))
        and not _bool_value(row.get("diagnostic_candidate", False))
    ]
    diagnostics = [
        row for row in profile_rows
        if row.get("candidate") != baseline_token
        and _bool_value(row.get("reviewer_gate_pass", False))
        and _bool_value(row.get("diagnostic_candidate", False))
    ]
    lines = [
        "# Reviewer Gate Audit",
        "",
        "This audit interprets staged and production convergence relative to the current manuscript baseline.",
        "",
        f"- Baseline: `{baseline_token}`.",
        f"- Shape or diagnostic pass: `{sum(_bool_value(row.get('reviewer_shape_gate_pass', False)) for row in profile_rows)}/{len(profile_rows)}`.",
        f"- Objective pass: `{sum(_bool_value(row.get('fit_gate_pass', False)) for row in profile_rows)}/{len(profile_rows)}`.",
        f"- Relative staged-rate pass: `{sum(_bool_value(row.get('reviewer_staged_rate_pass', False)) for row in profile_rows)}/{len(profile_rows)}`.",
        f"- Relative hard production-rate pass (d=1..3): `{sum(_bool_value(row.get('reviewer_production_rate_pass', False)) for row in profile_rows)}/{len(profile_rows)}`.",
        f"- Advisory d=4 production-rate pass: `{sum(_bool_value(row.get('reviewer_advisory_d4_rate_pass', False)) for row in profile_rows)}/{len(profile_rows)}`.",
        f"- No hard-gate clipping regression (staged and d=1..3): `{sum(_bool_value(row.get('reviewer_no_clipping_regression', False)) for row in profile_rows)}/{len(profile_rows)}`.",
        f"- Reviewer gate replacements: `{len(replacements)}`.",
        f"- Reviewer gate diagnostic supplements: `{len(diagnostics)}`.",
        "",
        "## Fit-Pass Candidates",
        "",
        "| candidate | raw b | s_c | cap q_min | capillary | objective | ratio | diagnostic | staged >= baseline | hard d1-3 >= baseline | advisory d4 >= baseline | no hard clipping regression | reviewer pass | main blocker |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in fit_pass_rows:
        blockers = _unique_join(
            [
                "" if _bool_value(row.get("reviewer_shape_gate_pass", False)) else str(row.get("shape_failure_reason", "")),
                "" if _bool_value(row.get("reviewer_fit_gate_pass", False)) else "objective",
                "" if _bool_value(row.get("reviewer_staged_rate_pass", False)) else str(row.get("reviewer_staged_rate_reason", "")),
                "" if _bool_value(row.get("reviewer_production_rate_pass", False)) else str(row.get("reviewer_production_rate_reason", "")),
                "" if _bool_value(row.get("reviewer_no_clipping_regression", False)) else str(row.get("reviewer_clipping_reason", "")),
            ]
        )
        lines.append(
            "| "
            f"`{row.get('candidate', '')}` | "
            f"{_as_float(row.get('raw_vgm_b', float('nan'))):.6g} | "
            f"{_as_float(row.get('raw_vgm_cap_s_c', float('nan'))):.6g} | "
            f"{_as_float(row.get('cap_q_min', float('nan'))):.6g} | "
            f"{row.get('capillary_model', '')} | "
            f"{_as_float(row.get('weighted_objective', float('nan'))):.6g} | "
            f"{_as_float(row.get('fit_objective_relative_to_baseline', float('nan'))):.6g} | "
            f"{bool(row.get('diagnostic_candidate', False))} | "
            f"{bool(row.get('reviewer_staged_rate_pass', False))} | "
            f"{bool(row.get('reviewer_production_rate_pass', False))} | "
            f"{bool(row.get('reviewer_advisory_d4_rate_pass', False))} | "
            f"{bool(row.get('reviewer_no_clipping_regression', False))} | "
            f"{bool(row.get('reviewer_gate_pass', False))} | "
            f"{blockers} |"
        )
    lines.extend(["", "## Verdict", ""])
    if replacements:
        names = ", ".join(f"`{row['candidate']}`" for row in replacements)
        lines.append(f"Replacement candidates satisfying the reviewer gate: {names}.")
    else:
        lines.append("No non-diagnostic candidate satisfies the reviewer replacement gate.")
    if diagnostics:
        names = ", ".join(f"`{row['candidate']}`" for row in diagnostics)
        lines.append(f"Diagnostic raw VGM candidates satisfying the numerical reviewer gate: {names}.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument(
        "--candidate-set",
        default="broad",
        choices=("broad", "smoke", "trace-debug", "raw-vgm-b-sweep", "capped-vgm-bm0p18"),
    )
    parser.add_argument("--fit-objective-relative-limit", type=float, default=FIT_GATE_DEFAULT)
    parser.add_argument("--include-literature-m-sweep", action="store_true")
    parser.add_argument("--mg-values", default="0.25,0.30,0.35,0.40,0.50,0.59")
    parser.add_argument("--include-linear-endpoint-vgm-m", action="store_true")
    parser.add_argument("--include-leverett-j", action="store_true")
    parser.add_argument("--include-shifted-brooks-corey", action="store_true")
    parser.add_argument(
        "--include-power-law-mobilities",
        action="store_true",
        help="Add Corey/Brooks-Corey style lambda_L=s^n and lambda_G=(1-s)^m candidates.",
    )
    parser.add_argument(
        "--power-law-exponents",
        default="1,1;2,2;2,1;1,2;3,2;2,3",
        help="Semicolon-separated n_L,n_G exponent pairs for power-law candidates.",
    )
    parser.add_argument("--varphi", type=float, default=0.10)
    parser.add_argument("--fit-k", type=int, default=3)
    parser.add_argument("--fit-refinements", type=int, default=4)
    parser.add_argument("--fit-xatol", type=float, default=1.0e-4)
    parser.add_argument("--pi-xatol", type=float, default=1.0e-8)
    parser.add_argument("--fit-maxiter", type=int, default=None)
    parser.add_argument("--start-k", type=float, default=0.80)
    parser.add_argument("--start-pi", type=float, default=0.72)
    parser.add_argument("--k-bounds", type=float, nargs=2, default=(0.50, 1.10))
    parser.add_argument("--pi-bounds", type=float, nargs=2, default=(0.50, 1.10))
    parser.add_argument("--screen-d", type=int, default=1)
    parser.add_argument("--screen-N0", type=int, default=8)
    parser.add_argument("--refinement-min", type=int, default=3)
    parser.add_argument("--refinement-max", type=int, default=6)
    parser.add_argument("--production-degrees", default="1,2,3,4")
    parser.add_argument("--skip-production", action="store_true")
    parser.add_argument("--no-sigma-min-diagnostics", action="store_true")
    parser.add_argument(
        "--enforce-trace-bounds",
        action="store_true",
        help="Forward active-trace admissibility bounds to the convergence ladders.",
    )
    args = parser.parse_args()

    artifact_dir = _ensure_dir(args.artifact_dir if args.artifact_dir is not None else _timestamped_artifact_dir()).resolve()
    candidates = build_candidates(args)
    if args.candidate_set == "smoke":
        candidates = candidates[: min(4, len(candidates))]

    _write_csv(artifact_dir / "literature_screen.csv", literature_rows(candidates))

    p_fin, averaged, denominator_report = refit._load_experiment_averages()
    profile_rows: list[dict[str, Any]] = []
    residual_rows: list[dict[str, Any]] = []
    rate_rows: list[dict[str, Any]] = []

    shape_rows = [physical_shape_check(candidate) for candidate in candidates]
    shape_by_token = {row["candidate"]: row for row in shape_rows}
    _write_csv(artifact_dir / "physical_asymptotic_screen.csv", shape_rows)

    baseline_token = "baseline-rational-b0p25-vgm"
    baseline_objective = float("nan")

    for candidate in candidates:
        row = dict(shape_by_token[candidate.token])
        row["fit_gate_pass"] = False
        row["staged_gate_pass"] = False
        row["production_gate_pass"] = False
        row["production_advisory_d4_gate_pass"] = False
        row["failure_reason"] = ""
        if not _bool_value(row["shape_pass"]):
            row["failure_reason"] = str(row["shape_failure_reason"])
            profile_rows.append(row)
            continue
        try:
            best, residuals = _fit_candidate(candidate, p_fin=p_fin, averaged=averaged, args=args)
            _apply_fit(row, best, residuals)
            for residual in residuals:
                residual_rows.append({"candidate": candidate.token, **residual})
        except Exception as exc:
            row["failure_reason"] = f"fit failed: {exc}"
            profile_rows.append(row)
            continue
        if candidate.token == baseline_token:
            baseline_objective = float(row["weighted_objective"])
        profile_rows.append(row)

    if not np.isfinite(baseline_objective):
        raise RuntimeError("Baseline rational b=0.25 fit did not produce a finite objective")

    profile_by_token = {str(row["candidate"]): row for row in profile_rows}
    for row in profile_rows:
        objective = _as_float(row.get("weighted_objective"))
        row["baseline_weighted_objective"] = baseline_objective
        row["fit_objective_relative_to_baseline"] = (
            objective / baseline_objective
            if np.isfinite(objective) and baseline_objective > 0.0
            else float("nan")
        )
        row["fit_gate_pass"] = bool(
            np.isfinite(objective)
            and objective <= float(args.fit_objective_relative_limit) * baseline_objective
        )
        if np.isfinite(objective) and not row["fit_gate_pass"]:
            row["failure_reason"] = _unique_join(
                [
                    str(row.get("failure_reason", "")),
                    f"objective exceeds {args.fit_objective_relative_limit:g}x baseline",
                ]
            )

    for candidate in candidates:
        row = profile_by_token[candidate.token]
        if not (_bool_value(row.get("shape_pass", False)) and _bool_value(row.get("fit_gate_pass", False))):
            continue
        try:
            csv_path, sigma_rows, summary = run_ladder(
                candidate,
                artifact_dir=artifact_dir,
                degree=int(args.screen_d),
                N0=int(args.screen_N0),
                refinement_min=int(args.refinement_min),
                refinement_max=int(args.refinement_max),
                k_yy_scale=float(row["K_star"]),
                args=args,
            )
            gate_pass, gate_reason = convergence_gate(summary)
            row["staged_gate_pass"] = bool(gate_pass)
            row["staged_gate_failure_reason"] = gate_reason
            row["staged_convergence_csv"] = str(csv_path)
            for key, value in summary.items():
                if key.startswith("rate_") or key in SUMMARY_PROFILE_KEYS:
                    row[f"{key}_d{int(args.screen_d)}"] = value
            for profile_key, _csv_name in VARIABLES:
                rate_rows.append(
                    {
                        "candidate": candidate.token,
                        "stage": "staged",
                        "degree": int(args.screen_d),
                        "variable_key": profile_key,
                        "rate": summary.get(f"rate_{profile_key}"),
                        "R2": summary.get(f"rate_{profile_key}_r2"),
                        "local_rates": summary.get(f"rate_{profile_key}_local"),
                        "comments": summary.get(f"rate_{profile_key}_comments"),
                        "csv": str(csv_path),
                    }
                )
            if not gate_pass:
                row["failure_reason"] = _unique_join([str(row.get("failure_reason", "")), gate_reason])
        except Exception as exc:
            row["staged_gate_pass"] = False
            row["failure_reason"] = _unique_join([str(row.get("failure_reason", "")), f"staged convergence failed: {exc}"])

    production_degrees = _parse_int_csv(args.production_degrees)
    if not args.skip_production:
        for candidate in candidates:
            row = profile_by_token[candidate.token]
            if not _bool_value(row.get("staged_gate_pass", False)):
                continue
            production_pass = True
            production_reasons: list[str] = []
            advisory_reasons: list[str] = []
            advisory_d4_pass = True
            for degree in production_degrees:
                window = PRODUCTION_WINDOWS.get(
                    int(degree),
                    {"N0": int(args.screen_N0), "rmin": int(args.refinement_min), "rmax": int(args.refinement_max)},
                )
                try:
                    csv_path, sigma_rows, summary = run_ladder(
                        candidate,
                        artifact_dir=artifact_dir,
                        degree=int(degree),
                        N0=int(window["N0"]),
                        refinement_min=int(window["rmin"]),
                        refinement_max=int(window["rmax"]),
                        k_yy_scale=float(row["K_star"]),
                        args=args,
                    )
                    gate_pass, gate_reason = convergence_gate(summary)
                    if int(degree) == 4:
                        advisory_d4_pass = advisory_d4_pass and gate_pass
                        if gate_reason:
                            advisory_reasons.append(f"d={degree}: {gate_reason}")
                    else:
                        production_pass = production_pass and gate_pass
                        if gate_reason:
                            production_reasons.append(f"d={degree}: {gate_reason}")
                    row[f"production_convergence_csv_d{int(degree)}"] = str(csv_path)
                    for key, value in summary.items():
                        if key.startswith("rate_") or key in SUMMARY_PROFILE_KEYS:
                            row[f"production_{key}_d{int(degree)}"] = value
                    for profile_key, _csv_name in VARIABLES:
                        rate_rows.append(
                            {
                                "candidate": candidate.token,
                                "stage": "production",
                                "degree": int(degree),
                                "variable_key": profile_key,
                                "rate": summary.get(f"rate_{profile_key}"),
                                "R2": summary.get(f"rate_{profile_key}_r2"),
                                "local_rates": summary.get(f"rate_{profile_key}_local"),
                                "comments": summary.get(f"rate_{profile_key}_comments"),
                                "csv": str(csv_path),
                            }
                        )
                except Exception as exc:
                    if int(degree) == 4:
                        advisory_d4_pass = False
                        advisory_reasons.append(f"d={degree}: {exc}")
                    else:
                        production_pass = False
                        production_reasons.append(f"d={degree}: {exc}")
            row["production_gate_pass"] = bool(production_pass)
            row["production_gate_failure_reason"] = _unique_join(production_reasons)
            row["production_advisory_d4_gate_pass"] = bool(advisory_d4_pass)
            row["production_advisory_d4_failure_reason"] = _unique_join(advisory_reasons)
            if production_reasons:
                row["failure_reason"] = _unique_join([str(row.get("failure_reason", "")), row["production_gate_failure_reason"]])
    else:
        for row in profile_rows:
            row["production_gate_pass"] = bool(row.get("staged_gate_pass", False))
            row["production_gate_failure_reason"] = "production skipped"
            row["production_advisory_d4_gate_pass"] = bool(row.get("staged_gate_pass", False))
            row["production_advisory_d4_failure_reason"] = "production skipped"

    _annotate_reviewer_gates(
        profile_rows=profile_rows,
        rate_rows=rate_rows,
        baseline_token=baseline_token,
        screen_degree=int(args.screen_d),
        production_degrees=tuple(int(degree) for degree in production_degrees),
    )
    recommendation = _recommendation(profile_rows, baseline_token)
    _write_csv(artifact_dir / "candidate_profile.csv", profile_rows)
    if residual_rows:
        _write_csv(artifact_dir / "fit_residuals.csv", residual_rows)
    if rate_rows:
        _write_csv(artifact_dir / "convergence_rates.csv", rate_rows)
    manifest = {
        "artifact_dir": str(artifact_dir),
        "recommendation": recommendation,
        "baseline_objective": baseline_objective,
        "fit_objective_relative_limit": float(args.fit_objective_relative_limit),
        "denominator_report": denominator_report,
        "candidate_count": len(candidates),
    }
    (artifact_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_summary(
        artifact_dir / "summary.md",
        profile_rows=profile_rows,
        recommendation=recommendation,
        baseline_objective=baseline_objective,
        args=args,
    )
    _write_reviewer_gate_summary(
        artifact_dir / "reviewer_gate_summary.md",
        profile_rows=profile_rows,
        baseline_token=baseline_token,
    )
    print(f"[constitutive-search] wrote {artifact_dir}", flush=True)


if __name__ == "__main__":
    main()
