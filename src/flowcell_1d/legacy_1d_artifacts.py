"""Filename helpers for the preserved legacy 1D manuscript workflow."""

from __future__ import annotations

from pathlib import Path


LEGACY_1D_DEFAULT_VARPHI = 0.10

CONVERGENCE_DEFAULT_N = 8
CONVERGENCE_DEFAULT_REFINEMENT_MIN = 3
CONVERGENCE_DEFAULT_REFINEMENT_MAX = 10
CONVERGENCE_DEFAULT_ERROR_MODE = "adjacent-level"
CONVERGENCE_ERROR_MODES = ("adjacent-level", "fixed-reference")
CONVERGENCE_DEFAULT_FORMULATION = "kirchhoff"
CONVERGENCE_FORMULATIONS = ("kirchhoff", "pressure-saturation")
CONVERGENCE_FORMULATION_TOKEN = {"kirchhoff": "k", "pressure-saturation": "ps"}
CONVERGENCE_DEFAULT_KIRCHHOFF_INVERSE_SURROGATE = "dense-table-tangent"
CONVERGENCE_KIRCHHOFF_INVERSE_SURROGATES = (
    "dense-table-tangent",
    "c2-spline",
)
CONVERGENCE_DEFAULT_GAS_MOBILITY = "rational"
CONVERGENCE_GAS_MOBILITIES = (
    "rational",
    "corey",
    "power-law",
    "capped-raw-vgm",
    "raw-vgm",
    "vgm",
    "vgm-tail",
    "vgm-endpoint-tail",
    "vgm-alpha",
    "vgm-chi",
    "vgm-m",
    "vgm-m-linear",
)
RATIONAL_GAS_MOBILITY_ALIASES = {
    "corey": "rational",
    "power": "power-law",
    "power_law": "power-law",
    "powerlaw": "power-law",
    "capped_raw_vgm": "capped-raw-vgm",
    "cappedrawvgm": "capped-raw-vgm",
    "raw_vgm": "raw-vgm",
    "rawvgm": "raw-vgm",
    "vgm_alpha": "vgm-alpha",
    "vgm_chi": "vgm-chi",
}
CONVERGENCE_DEFAULT_LAMBDA_G_B = -0.1
CONVERGENCE_DEFAULT_GAS_M = 0.59
CONVERGENCE_DEFAULT_RAW_VGM_B = 0.5
CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C = 0.15
CONVERGENCE_DEFAULT_GAS_POWER = 2.0
CONVERGENCE_DEFAULT_LIQUID_MOBILITY = "vgm"
CONVERGENCE_LIQUID_MOBILITIES = ("vgm", "power-law")
CONVERGENCE_DEFAULT_LIQUID_POWER = 2.0
CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL = "full"
CONVERGENCE_CGW_GRADIENT_MODELS = ("full", "neglected")
CONVERGENCE_DEFAULT_CAPILLARY_MODEL = "vgm"
CONVERGENCE_CAPILLARY_MODELS = (
    "vgm",
    "leverett-j",
    "shifted-brooks-corey",
)
CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA = 0.0

DIAGNOSTIC_DEFAULT_N = 10
DIAGNOSTIC_DEFAULT_REFINEMENT = 0

COMPARE_DEFAULT_K = 3
COMPARE_DEFAULT_REFINEMENT = 4
COMPARE_DEFAULT_NUM_POINTS = 10
COMPARE_DEFAULT_CONDITIONS_FILENAME = "sept3_conditions.csv"
KIRCHHOFF_TRANSFORM_PLOT_FILENAME = "kirchhoff-transform-phi-psi.png"


def _safe_token(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-=" else "-" for ch in text)


def _float_token(value: float) -> str:
    return f"{value:0.2f}"


def _is_default_lambda_g_b(value: float) -> bool:
    return abs(float(value) - CONVERGENCE_DEFAULT_LAMBDA_G_B) <= 1.0e-15


def normalize_gas_mobility(gas_mobility: str) -> str:
    """Return the canonical gas-mobility token used in new artifacts."""
    token = str(gas_mobility)
    return RATIONAL_GAS_MOBILITY_ALIASES.get(token, token)


def expected_convergence_refinements(refinement_min: int, refinement_max: int) -> tuple[int, ...]:
    return tuple(range(refinement_min, refinement_max))


def kirchhoff_transform_plot_name() -> str:
    return KIRCHHOFF_TRANSFORM_PLOT_FILENAME


def convergence_suffix(
    *,
    N: int,
    refinement_min: int,
    refinement_max: int,
    error_mode: str = CONVERGENCE_DEFAULT_ERROR_MODE,
    formulation: str = CONVERGENCE_DEFAULT_FORMULATION,
    kirchhoff_inverse_surrogate: str = CONVERGENCE_DEFAULT_KIRCHHOFF_INVERSE_SURROGATE,
    gas_mobility: str = CONVERGENCE_DEFAULT_GAS_MOBILITY,
    lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B,
    gas_m: float = CONVERGENCE_DEFAULT_GAS_M,
    raw_vgm_b: float = CONVERGENCE_DEFAULT_RAW_VGM_B,
    raw_vgm_cap_s_c: float = CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C,
    gas_power: float = CONVERGENCE_DEFAULT_GAS_POWER,
    liquid_mobility: str = CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
    liquid_power: float = CONVERGENCE_DEFAULT_LIQUID_POWER,
    capillary_model: str = CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    capillary_bc_beta: float = CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
    cgw_gradient_model: str = CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
) -> str:
    parts: list[str] = []
    gas_mobility = normalize_gas_mobility(gas_mobility)
    if N != CONVERGENCE_DEFAULT_N:
        parts.append(f"N={N}")
    if refinement_min != CONVERGENCE_DEFAULT_REFINEMENT_MIN:
        parts.append(f"rmin={refinement_min}")
    if refinement_max != CONVERGENCE_DEFAULT_REFINEMENT_MAX:
        parts.append(f"rmax={refinement_max}")
    if error_mode != CONVERGENCE_DEFAULT_ERROR_MODE:
        parts.append(f"mode={_safe_token(error_mode)}")
    if formulation != CONVERGENCE_DEFAULT_FORMULATION:
        parts.append(f"formulation={CONVERGENCE_FORMULATION_TOKEN[formulation]}")
    if kirchhoff_inverse_surrogate != CONVERGENCE_DEFAULT_KIRCHHOFF_INVERSE_SURROGATE:
        parts.append(f"psi={_safe_token(kirchhoff_inverse_surrogate)}")
    if gas_mobility != CONVERGENCE_DEFAULT_GAS_MOBILITY:
        parts.append(f"gas={_safe_token(gas_mobility)}")
    if gas_mobility == "power-law":
        parts.append(f"gpow={float(gas_power):g}")
    if gas_mobility == "rational" and not _is_default_lambda_g_b(lambda_g_b):
        parts.append(f"lambda-g-b={lambda_g_b:g}")
    if gas_mobility in {"raw-vgm", "capped-raw-vgm"}:
        parts.append(f"raw-vgm-b={float(raw_vgm_b):g}")
    if gas_mobility == "capped-raw-vgm":
        parts.append(f"raw-vgm-cap-s-c={float(raw_vgm_cap_s_c):g}")
    if gas_mobility in {"vgm-m", "vgm-m-linear"} and abs(float(gas_m) - CONVERGENCE_DEFAULT_GAS_M) > 1.0e-15:
        parts.append(f"mG={float(gas_m):g}")
    if liquid_mobility != CONVERGENCE_DEFAULT_LIQUID_MOBILITY:
        parts.append(f"liq={_safe_token(liquid_mobility)}")
    if liquid_mobility == "power-law":
        parts.append(f"lpow={float(liquid_power):g}")
    if capillary_model != CONVERGENCE_DEFAULT_CAPILLARY_MODEL:
        parts.append(f"pc={_safe_token(capillary_model)}")
    if capillary_model == "shifted-brooks-corey" and abs(float(capillary_bc_beta) - CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA) > 1.0e-15:
        parts.append(f"pc-beta={float(capillary_bc_beta):g}")
    if cgw_gradient_model != CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL:
        parts.append(f"cgw={_safe_token(cgw_gradient_model)}")
    return "" if not parts else "-" + "-".join(parts)


def mesh_kind_for_varphi(varphi: float) -> str:
    """Mesh-kind token used in legacy 1D filenames.

    The geometric ratio in :func:`make_gmsh_unstructured` is degenerate at
    ``phi == 1``, where the mesh constructor falls back to a uniform mesh.
    Reflect that distinction in the artifact filenames so the two studies
    do not collide on disk.
    """
    return "uniform" if varphi == 1.0 else "unstructured"


def convergence_csv_name(
    *,
    varphi: float,
    k: int,
    N: int,
    refinement_min: int,
    refinement_max: int,
    error_mode: str = CONVERGENCE_DEFAULT_ERROR_MODE,
    formulation: str = CONVERGENCE_DEFAULT_FORMULATION,
    kirchhoff_inverse_surrogate: str = CONVERGENCE_DEFAULT_KIRCHHOFF_INVERSE_SURROGATE,
    gas_mobility: str = CONVERGENCE_DEFAULT_GAS_MOBILITY,
    lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B,
    gas_m: float = CONVERGENCE_DEFAULT_GAS_M,
    raw_vgm_b: float = CONVERGENCE_DEFAULT_RAW_VGM_B,
    raw_vgm_cap_s_c: float = CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C,
    gas_power: float = CONVERGENCE_DEFAULT_GAS_POWER,
    liquid_mobility: str = CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
    liquid_power: float = CONVERGENCE_DEFAULT_LIQUID_POWER,
    capillary_model: str = CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    capillary_bc_beta: float = CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
    cgw_gradient_model: str = CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
    mesh_kind: str | None = None,
) -> str:
    suffix = convergence_suffix(
        N=N,
        refinement_min=refinement_min,
        refinement_max=refinement_max,
        error_mode=error_mode,
        formulation=formulation,
        kirchhoff_inverse_surrogate=kirchhoff_inverse_surrogate,
        gas_mobility=gas_mobility,
        lambda_g_b=lambda_g_b,
        gas_m=gas_m,
        raw_vgm_b=raw_vgm_b,
        raw_vgm_cap_s_c=raw_vgm_cap_s_c,
        gas_power=gas_power,
        liquid_mobility=liquid_mobility,
        liquid_power=liquid_power,
        capillary_model=capillary_model,
        capillary_bc_beta=capillary_bc_beta,
        cgw_gradient_model=cgw_gradient_model,
    )
    kind = mesh_kind_for_varphi(varphi) if mesh_kind is None else mesh_kind
    return f"output-flowcell-phi={varphi:0.2f}-k={k}-{kind}{suffix}.csv"


def convergence_plot_name(
    *,
    varphi: float,
    k: int,
    N: int,
    refinement_min: int,
    refinement_max: int,
    error_mode: str = CONVERGENCE_DEFAULT_ERROR_MODE,
    formulation: str = CONVERGENCE_DEFAULT_FORMULATION,
    kirchhoff_inverse_surrogate: str = CONVERGENCE_DEFAULT_KIRCHHOFF_INVERSE_SURROGATE,
    gas_mobility: str = CONVERGENCE_DEFAULT_GAS_MOBILITY,
    lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B,
    gas_m: float = CONVERGENCE_DEFAULT_GAS_M,
    raw_vgm_b: float = CONVERGENCE_DEFAULT_RAW_VGM_B,
    raw_vgm_cap_s_c: float = CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C,
    gas_power: float = CONVERGENCE_DEFAULT_GAS_POWER,
    liquid_mobility: str = CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
    liquid_power: float = CONVERGENCE_DEFAULT_LIQUID_POWER,
    capillary_model: str = CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    capillary_bc_beta: float = CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
    cgw_gradient_model: str = CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
    mesh_kind: str | None = None,
) -> str:
    suffix = convergence_suffix(
        N=N,
        refinement_min=refinement_min,
        refinement_max=refinement_max,
        error_mode=error_mode,
        formulation=formulation,
        kirchhoff_inverse_surrogate=kirchhoff_inverse_surrogate,
        gas_mobility=gas_mobility,
        lambda_g_b=lambda_g_b,
        gas_m=gas_m,
        raw_vgm_b=raw_vgm_b,
        raw_vgm_cap_s_c=raw_vgm_cap_s_c,
        gas_power=gas_power,
        liquid_mobility=liquid_mobility,
        liquid_power=liquid_power,
        capillary_model=capillary_model,
        capillary_bc_beta=capillary_bc_beta,
        cgw_gradient_model=cgw_gradient_model,
    )
    kind = mesh_kind_for_varphi(varphi) if mesh_kind is None else mesh_kind
    kind_token = "" if kind == "unstructured" else f"-{kind}"
    return f"convergence-flow-cell-varphi{varphi:0.2f}-k={k}-all{kind_token}{suffix}.png"


def convergence_bottom_velocity_name(
    *,
    varphi: float,
    k: int,
    N: int,
    refinement_min: int,
    refinement_max: int,
    error_mode: str = CONVERGENCE_DEFAULT_ERROR_MODE,
    formulation: str = CONVERGENCE_DEFAULT_FORMULATION,
    kirchhoff_inverse_surrogate: str = CONVERGENCE_DEFAULT_KIRCHHOFF_INVERSE_SURROGATE,
    gas_mobility: str = CONVERGENCE_DEFAULT_GAS_MOBILITY,
    lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B,
    gas_m: float = CONVERGENCE_DEFAULT_GAS_M,
    raw_vgm_b: float = CONVERGENCE_DEFAULT_RAW_VGM_B,
    raw_vgm_cap_s_c: float = CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C,
    gas_power: float = CONVERGENCE_DEFAULT_GAS_POWER,
    liquid_mobility: str = CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
    liquid_power: float = CONVERGENCE_DEFAULT_LIQUID_POWER,
    capillary_model: str = CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    capillary_bc_beta: float = CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
    cgw_gradient_model: str = CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
    mesh_kind: str | None = None,
) -> str:
    suffix = convergence_suffix(
        N=N,
        refinement_min=refinement_min,
        refinement_max=refinement_max,
        error_mode=error_mode,
        formulation=formulation,
        kirchhoff_inverse_surrogate=kirchhoff_inverse_surrogate,
        gas_mobility=gas_mobility,
        lambda_g_b=lambda_g_b,
        gas_m=gas_m,
        raw_vgm_b=raw_vgm_b,
        raw_vgm_cap_s_c=raw_vgm_cap_s_c,
        gas_power=gas_power,
        liquid_mobility=liquid_mobility,
        liquid_power=liquid_power,
        capillary_model=capillary_model,
        capillary_bc_beta=capillary_bc_beta,
        cgw_gradient_model=cgw_gradient_model,
    )
    kind = mesh_kind_for_varphi(varphi) if mesh_kind is None else mesh_kind
    return f"output-flowcell-phi={varphi:0.2f}-k={k}-{kind}{suffix}-velocity-bottom.png"


def convergence_water_derivative_norm_name(
    *,
    varphi: float,
    k: int,
    N: int,
    refinement_min: int,
    refinement_max: int,
    error_mode: str = CONVERGENCE_DEFAULT_ERROR_MODE,
    formulation: str = CONVERGENCE_DEFAULT_FORMULATION,
    kirchhoff_inverse_surrogate: str = CONVERGENCE_DEFAULT_KIRCHHOFF_INVERSE_SURROGATE,
    gas_mobility: str = CONVERGENCE_DEFAULT_GAS_MOBILITY,
    lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B,
    gas_m: float = CONVERGENCE_DEFAULT_GAS_M,
    raw_vgm_b: float = CONVERGENCE_DEFAULT_RAW_VGM_B,
    raw_vgm_cap_s_c: float = CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C,
    gas_power: float = CONVERGENCE_DEFAULT_GAS_POWER,
    liquid_mobility: str = CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
    liquid_power: float = CONVERGENCE_DEFAULT_LIQUID_POWER,
    capillary_model: str = CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    capillary_bc_beta: float = CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
    cgw_gradient_model: str = CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
    mesh_kind: str | None = None,
) -> str:
    suffix = convergence_suffix(
        N=N,
        refinement_min=refinement_min,
        refinement_max=refinement_max,
        error_mode=error_mode,
        formulation=formulation,
        kirchhoff_inverse_surrogate=kirchhoff_inverse_surrogate,
        gas_mobility=gas_mobility,
        lambda_g_b=lambda_g_b,
        gas_m=gas_m,
        raw_vgm_b=raw_vgm_b,
        raw_vgm_cap_s_c=raw_vgm_cap_s_c,
        gas_power=gas_power,
        liquid_mobility=liquid_mobility,
        liquid_power=liquid_power,
        capillary_model=capillary_model,
        capillary_bc_beta=capillary_bc_beta,
        cgw_gradient_model=cgw_gradient_model,
    )
    kind = mesh_kind_for_varphi(varphi) if mesh_kind is None else mesh_kind
    return f"output-flowcell-phi={varphi:0.2f}-k={k}-{kind}{suffix}-water-derivative-norm.png"


def convergence_fit_diagnostics_name(
    *,
    varphi: float,
    k: int,
    N: int,
    refinement_min: int,
    refinement_max: int,
    error_mode: str = CONVERGENCE_DEFAULT_ERROR_MODE,
    formulation: str = CONVERGENCE_DEFAULT_FORMULATION,
    kirchhoff_inverse_surrogate: str = CONVERGENCE_DEFAULT_KIRCHHOFF_INVERSE_SURROGATE,
    gas_mobility: str = CONVERGENCE_DEFAULT_GAS_MOBILITY,
    lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B,
    gas_m: float = CONVERGENCE_DEFAULT_GAS_M,
    raw_vgm_b: float = CONVERGENCE_DEFAULT_RAW_VGM_B,
    raw_vgm_cap_s_c: float = CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C,
    gas_power: float = CONVERGENCE_DEFAULT_GAS_POWER,
    liquid_mobility: str = CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
    liquid_power: float = CONVERGENCE_DEFAULT_LIQUID_POWER,
    capillary_model: str = CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    capillary_bc_beta: float = CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
    cgw_gradient_model: str = CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
    mesh_kind: str | None = None,
) -> str:
    suffix = convergence_suffix(
        N=N,
        refinement_min=refinement_min,
        refinement_max=refinement_max,
        error_mode=error_mode,
        formulation=formulation,
        kirchhoff_inverse_surrogate=kirchhoff_inverse_surrogate,
        gas_mobility=gas_mobility,
        lambda_g_b=lambda_g_b,
        gas_m=gas_m,
        raw_vgm_b=raw_vgm_b,
        raw_vgm_cap_s_c=raw_vgm_cap_s_c,
        gas_power=gas_power,
        liquid_mobility=liquid_mobility,
        liquid_power=liquid_power,
        capillary_model=capillary_model,
        capillary_bc_beta=capillary_bc_beta,
        cgw_gradient_model=cgw_gradient_model,
    )
    kind = mesh_kind_for_varphi(varphi) if mesh_kind is None else mesh_kind
    return f"output-flowcell-phi={varphi:0.2f}-k={k}-{kind}{suffix}-fit-diagnostics.csv"


def diagnostics_suffix(*, N: int, varphi: float, num_refinements: int) -> str:
    parts: list[str] = []
    if N != DIAGNOSTIC_DEFAULT_N:
        parts.append(f"N={N}")
    if num_refinements != DIAGNOSTIC_DEFAULT_REFINEMENT:
        parts.append(f"ref={num_refinements}")
    if varphi != LEGACY_1D_DEFAULT_VARPHI:
        parts.append(f"varphi={_float_token(varphi)}")
    return "" if not parts else "-" + "-".join(parts)


def diagnostics_log_name(*, k: int, N: int, varphi: float, num_refinements: int) -> str:
    suffix = diagnostics_suffix(N=N, varphi=varphi, num_refinements=num_refinements)
    return f"test-results-k{k}{suffix}.txt"


def fit_suffix(*, k: int, varphi: float, num_refinements: int) -> str:
    parts: list[str] = []
    if k != COMPARE_DEFAULT_K:
        parts.append(f"k={k}")
    if num_refinements != COMPARE_DEFAULT_REFINEMENT:
        parts.append(f"ref={num_refinements}")
    if varphi != LEGACY_1D_DEFAULT_VARPHI:
        parts.append(f"varphi={_float_token(varphi)}")
    return "" if not parts else "-" + "-".join(parts)


def fit_filename(*, k: int, varphi: float, num_refinements: int) -> str:
    return f"fit-legacy-1d{fit_suffix(k=k, varphi=varphi, num_refinements=num_refinements)}.json"


def results_suffix(
    *,
    k: int,
    varphi: float,
    num_refinements: int,
    num_points: int,
    conditions_file: Path,
    used_default_scales: bool = False,
) -> str:
    parts: list[str] = []
    if k != COMPARE_DEFAULT_K:
        parts.append(f"k={k}")
    if num_refinements != COMPARE_DEFAULT_REFINEMENT:
        parts.append(f"ref={num_refinements}")
    if num_points != COMPARE_DEFAULT_NUM_POINTS:
        parts.append(f"points={num_points}")
    if varphi != LEGACY_1D_DEFAULT_VARPHI:
        parts.append(f"varphi={_float_token(varphi)}")
    if conditions_file.name != COMPARE_DEFAULT_CONDITIONS_FILENAME:
        parts.append(f"conditions={_safe_token(conditions_file.stem)}")
    if used_default_scales:
        parts.append("default-scales")
    return "" if not parts else "-" + "-".join(parts)


def results_filename(
    *,
    k: int,
    varphi: float,
    num_refinements: int,
    num_points: int,
    conditions_file: Path,
    used_default_scales: bool = False,
) -> str:
    suffix = results_suffix(
        k=k,
        varphi=varphi,
        num_refinements=num_refinements,
        num_points=num_points,
        conditions_file=conditions_file,
        used_default_scales=used_default_scales,
    )
    return f"results{suffix}.csv"


def compare_figure_name(results_file: Path) -> str:
    if results_file.name == "results.csv":
        return "parameter-identification.png"
    return f"parameter-identification-{results_file.stem}.png"


def compare_s_out_figure_name(results_file: Path) -> str:
    if results_file.name == "results.csv":
        return "s-out.png"
    return f"s-out-{results_file.stem}.png"
