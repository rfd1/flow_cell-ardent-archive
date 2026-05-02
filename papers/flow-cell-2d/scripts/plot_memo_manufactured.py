#!/usr/bin/env python3
"""Plot memo manufactured-solution convergence data from CSV outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_2d.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell_2d.plot_convergence import compute_rate_and_plot
from flowcell_2d.memo_flow_cell import build_iterative_fieldsplit_petsc_options, iterative_fieldsplit_preset_names


SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR)
FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR)
_FIELD_GROUPS = (
    ("P", "S", "T"),
    ("V_G", "V_S"),
    ("U_G", "U_L"),
)
_FIELD_LABELS = {
    "P": "$P$",
    "S": "$S$",
    "T": "$T$",
    "V_G": "$V_G$",
    "V_S": "$V_S$",
    "U_G": "$U_G$",
    "U_L": "$U_L$",
}
_FIELD_COLORS = {
    "P": "C0",
    "S": "C1",
    "T": "C2",
    "V_G": "C0",
    "V_S": "C1",
    "U_G": "C0",
    "U_L": "C1",
}
DEFAULT_IMPLEMENTATION_BACKEND = "multiphenicsx"
DEFAULT_LINEAR_BACKEND = "dense"
DEFAULT_ITERATIVE_PRECONDITIONER_PRESET = "default"
DEFAULT_SOLVER_POLICY = "auto"
EXACT_NEWTON_NU_ONLY_POLICY = "exact-newton-nu-only"
DEFAULT_EXACT_NEWTON_NU_ONLY = 1.0e-3


def _safe_token(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"_", "."} else "_" for ch in value)


def _runtime_suffix(
    *,
    implementation_backend: str,
    linear_backend: str,
    iterative_preconditioner_preset: str,
    iterative_q_pc_type: str | None,
    iterative_w_pc_type: str | None,
    factor_solver_type: str | None,
) -> str:
    parts: list[str] = []
    if implementation_backend != DEFAULT_IMPLEMENTATION_BACKEND:
        parts.append(f"impl={_safe_token(implementation_backend)}")
    if linear_backend == "iterative":
        options = build_iterative_fieldsplit_petsc_options(
            preset=iterative_preconditioner_preset,
            q_pc_type=iterative_q_pc_type,
            w_pc_type=iterative_w_pc_type,
            factor_solver_type=factor_solver_type,
        )
        parts.append(f"pc0={_safe_token(str(options['fieldsplit_0_pc_type']))}")
        parts.append(f"pc1={_safe_token(str(options['fieldsplit_1_pc_type']))}")
    if factor_solver_type is not None:
        parts.append(f"factor={_safe_token(factor_solver_type)}")
    return "" if not parts else "-" + "-".join(parts)


def _resolved_nu_fixed(*, policy: str, nu_fixed: float | None) -> float | None:
    if policy != EXACT_NEWTON_NU_ONLY_POLICY:
        return None
    return DEFAULT_EXACT_NEWTON_NU_ONLY if nu_fixed is None else float(nu_fixed)


def _solver_policy_suffix(*, policy: str, nu_fixed: float | None) -> str:
    if policy == DEFAULT_SOLVER_POLICY:
        return "-policy=auto"
    if policy == EXACT_NEWTON_NU_ONLY_POLICY:
        resolved_nu = _resolved_nu_fixed(policy=policy, nu_fixed=nu_fixed)
        assert resolved_nu is not None
        return f"-policy={policy}-nu={resolved_nu:.0e}"
    raise ValueError(f"Unknown solver policy {policy!r}")


def _output_base(
    *,
    kind: str,
    varphi: float,
    k: int,
    policy: str,
    nu_fixed: float | None,
    implementation_backend: str,
    linear_backend: str,
    iterative_preconditioner_preset: str,
    iterative_q_pc_type: str | None,
    iterative_w_pc_type: str | None,
    factor_solver_type: str | None,
    allow_dense_fallback: bool,
) -> Path:
    fallback_tag = "allow-dense-fallback" if allow_dense_fallback else "no-dense-fallback"
    policy_suffix = _solver_policy_suffix(policy=policy, nu_fixed=nu_fixed)
    runtime_suffix = _runtime_suffix(
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
    )
    return SIMULATION_DIR / (
        f"output-memo-manufactured-{kind}-phi={varphi:0.2f}"
        f"-k={k}{policy_suffix}-linear={linear_backend}-{fallback_tag}{runtime_suffix}"
    )


def _default_level_csv(
    *,
    kind: str,
    varphi: float,
    k: int,
    policy: str,
    nu_fixed: float | None,
    implementation_backend: str,
    linear_backend: str,
    iterative_preconditioner_preset: str,
    iterative_q_pc_type: str | None,
    iterative_w_pc_type: str | None,
    factor_solver_type: str | None,
    allow_dense_fallback: bool,
) -> Path:
    base = _output_base(
        kind=kind,
        varphi=varphi,
        k=k,
        policy=policy,
        nu_fixed=nu_fixed,
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
        allow_dense_fallback=allow_dense_fallback,
    )
    return base.with_name(f"{base.name}.csv")


def _default_rates_csv(
    *,
    kind: str,
    varphi: float,
    k: int,
    policy: str,
    nu_fixed: float | None,
    implementation_backend: str,
    linear_backend: str,
    iterative_preconditioner_preset: str,
    iterative_q_pc_type: str | None,
    iterative_w_pc_type: str | None,
    factor_solver_type: str | None,
    allow_dense_fallback: bool,
) -> Path:
    base = _output_base(
        kind=kind,
        varphi=varphi,
        k=k,
        policy=policy,
        nu_fixed=nu_fixed,
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
        allow_dense_fallback=allow_dense_fallback,
    )
    return base.with_name(f"{base.name}-rates.csv")


def _default_diagnostics_csv(
    *,
    kind: str,
    varphi: float,
    k: int,
    policy: str,
    nu_fixed: float | None,
    implementation_backend: str,
    linear_backend: str,
    iterative_preconditioner_preset: str,
    iterative_q_pc_type: str | None,
    iterative_w_pc_type: str | None,
    factor_solver_type: str | None,
    allow_dense_fallback: bool,
) -> Path:
    base = _output_base(
        kind=kind,
        varphi=varphi,
        k=k,
        policy=policy,
        nu_fixed=nu_fixed,
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
        allow_dense_fallback=allow_dense_fallback,
    )
    return base.with_name(f"{base.name}-diagnostics.csv")


def _default_output_path(
    *,
    kind: str,
    varphi: float,
    k: int,
    policy: str,
    nu_fixed: float | None,
    implementation_backend: str,
    linear_backend: str,
    iterative_preconditioner_preset: str,
    iterative_q_pc_type: str | None,
    iterative_w_pc_type: str | None,
    factor_solver_type: str | None,
    allow_dense_fallback: bool,
) -> Path:
    fallback_tag = "allow-dense-fallback" if allow_dense_fallback else "no-dense-fallback"
    policy_suffix = _solver_policy_suffix(policy=policy, nu_fixed=nu_fixed)
    runtime_suffix = _runtime_suffix(
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
    )
    return FIGURE_DIR / (
        f"convergence-memo-manufactured-{kind}-phi={varphi:0.2f}"
        f"-k={k}{policy_suffix}-linear={linear_backend}-{fallback_tag}{runtime_suffix}.png"
    )


def _load_rates(rate_csv: Path, level_df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    if rate_csv.exists():
        rate_df = pd.read_csv(rate_csv)
        return {
            str(row["field"]): (float(row["slope"]), float(row["slope_error"]))
            for _, row in rate_df.iterrows()
        }

    h = level_df["h"].to_numpy(dtype=float)
    result: dict[str, tuple[float, float]] = {}
    for field in _FIELD_LABELS:
        result[field] = compute_rate_and_plot(h, level_df[field].to_numpy(dtype=float))
    return result


def _formatted_label(field: str, rates: dict[str, tuple[float, float]]) -> str:
    slope, error = rates.get(field, (np.nan, np.inf))
    if np.isfinite(slope):
        return f"{_FIELD_LABELS[field]} ({slope:0.2f})"
    return _FIELD_LABELS[field]


def _plot_group(ax, level_df: pd.DataFrame, rates: dict[str, tuple[float, float]], fields: tuple[str, ...], title: str) -> None:
    x = level_df["refinement"].to_numpy(dtype=float)
    h = level_df["h"].to_numpy(dtype=float)
    for field in fields:
        values = np.abs(level_df[field].to_numpy(dtype=float))
        compute_rate_and_plot(
            h,
            values,
            x_plot=x,
            symbol="o",
            color=_FIELD_COLORS[field],
            label=_formatted_label(field, rates),
            f_plot=ax.plot,
        )
    ax.set_yscale("log", base=2)
    ax.set_title(title)
    ax.set_xlabel("Standard refinements, $r$")
    ax.set_ylabel("$L^2$ or trace error")
    ax.grid()
    ax.legend(fontsize=9)


def _plot_solver_panel(ax, level_df: pd.DataFrame, kind: str) -> None:
    x = level_df["refinement"].to_numpy(dtype=float)
    ax.set_title("Solver Diagnostics")
    ax.set_xlabel("Standard refinements, $r$")
    ax.grid()
    if "residual_norm" in level_df:
        residual = np.abs(level_df["residual_norm"].to_numpy(dtype=float))
        ax.plot(x, residual, "o-", color="C3", label="Residual norm")
        ax.set_yscale("log", base=10)
        ax.set_ylabel("Residual norm")
    else:
        ax.text(0.5, 0.5, "Residual diagnostics unavailable", transform=ax.transAxes, ha="center", va="center")
        ax.set_ylabel("Diagnostic value")

    iterations = level_df["num_iterations"].to_numpy(dtype=float) if "num_iterations" in level_df else np.zeros_like(x)
    if kind == "nonlinear" and "num_iterations" in level_df and np.any(iterations > 0.0):
        twin = ax.twinx()
        twin.plot(x, iterations, "s--", color="C7", label="Iterations")
        twin.set_ylabel("Nonlinear iterations")
        lines, labels = ax.get_legend_handles_labels()
        twin_lines, twin_labels = twin.get_legend_handles_labels()
        ax.legend(lines + twin_lines, labels + twin_labels, fontsize=9)
    else:
        ax.legend(fontsize=9)


def plot_manufactured_convergence(
    *,
    kind: str,
    level_csv: Path,
    rate_csv: Path,
    diagnostics_csv: Path | None,
    output: Path,
    title: str | None = None,
) -> Path:
    level_df = pd.read_csv(level_csv)
    if diagnostics_csv is not None and diagnostics_csv.exists():
        missing_solver_fields = [field for field in ("residual_norm", "num_iterations") if field not in level_df.columns]
        if missing_solver_fields:
            diagnostics_df = pd.read_csv(diagnostics_csv)
            keep_fields = ["refinement", *missing_solver_fields]
            available = [field for field in keep_fields if field in diagnostics_df.columns]
            if len(available) > 1:
                level_df = level_df.merge(diagnostics_df[available], on="refinement", how="left")
    rates = _load_rates(rate_csv, level_df)

    fig, axs = plt.subplots(figsize=(10.0, 8.0), nrows=2, ncols=2, sharex=False)
    _plot_group(axs[0, 0], level_df, rates, _FIELD_GROUPS[0], "Primary Variables")
    _plot_group(axs[0, 1], level_df, rates, _FIELD_GROUPS[1], "Potential Variables")
    _plot_group(axs[1, 0], level_df, rates, _FIELD_GROUPS[2], "Wall Flux Variables")
    _plot_solver_panel(axs[1, 1], level_df, kind)

    fig.suptitle(title or f"Memo manufactured convergence: {kind}", fontsize=14)
    fig.subplots_adjust(left=0.08, right=0.96, bottom=0.10, top=0.90, wspace=0.26, hspace=0.28)
    ensure_dir(output.parent)
    fig.savefig(output, dpi=300, transparent=True)
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("frozen", "nonlinear", "both"), default="frozen")
    parser.add_argument(
        "--ks",
        default="1",
        help="Comma-separated manuscript k-values. Example: --ks 1,2,3.",
    )
    parser.add_argument("--varphi", type=float, default=0.1)
    parser.add_argument(
        "--solver-policy",
        choices=(DEFAULT_SOLVER_POLICY, EXACT_NEWTON_NU_ONLY_POLICY),
        default=DEFAULT_SOLVER_POLICY,
    )
    parser.add_argument("--nu-fixed", type=float, default=DEFAULT_EXACT_NEWTON_NU_ONLY)
    parser.add_argument(
        "--implementation-backend",
        choices=("reference", "multiphenicsx"),
        default=DEFAULT_IMPLEMENTATION_BACKEND,
    )
    parser.add_argument("--linear-backend", choices=("dense", "sparse", "iterative"), default=DEFAULT_LINEAR_BACKEND)
    parser.add_argument(
        "--iterative-pc-preset",
        choices=iterative_fieldsplit_preset_names(),
        default=DEFAULT_ITERATIVE_PRECONDITIONER_PRESET,
    )
    parser.add_argument("--iterative-q-pc-type", default=None)
    parser.add_argument("--iterative-w-pc-type", default=None)
    parser.add_argument("--factor-solver-type", default=None)
    parser.add_argument("--no-dense-fallback", action="store_true")
    parser.add_argument(
        "--level-csv",
        type=Path,
        default=None,
        help=(
            "Optional per-level CSV path. Only usable when --ks specifies a single k-value. "
            "By default the script resolves the standard artifacts/simulations filename."
        ),
    )
    parser.add_argument(
        "--rates-csv",
        type=Path,
        default=None,
        help=(
            "Optional per-field rates CSV path. Only usable when --ks specifies a single k-value. "
            "By default the script resolves the standard artifacts/simulations filename."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Optional output figure path. Only usable when --ks specifies a single k-value. "
            "By default the script writes under artifacts/figures/."
        ),
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Optional figure title override.",
    )
    args = parser.parse_args()

    allow_dense_fallback = not args.no_dense_fallback
    kinds = ("frozen", "nonlinear") if args.kind == "both" else (args.kind,)
    ks = tuple(int(value.strip()) for value in args.ks.split(",") if value.strip())

    if len(ks) > 1 and args.level_csv is not None:
        parser.error("--level-csv may only be used when a single k-value is given via --ks.")
    if len(ks) > 1 and args.rates_csv is not None:
        parser.error("--rates-csv may only be used when a single k-value is given via --ks.")
    if len(ks) > 1 and args.output is not None:
        parser.error("--output may only be used when a single k-value is given via --ks.")
    for kind in kinds:
        for k in ks:
            level_csv = args.level_csv or _default_level_csv(
                kind=kind,
                varphi=args.varphi,
                k=k,
                policy=args.solver_policy,
                nu_fixed=args.nu_fixed,
                implementation_backend=args.implementation_backend,
                linear_backend=args.linear_backend,
                iterative_preconditioner_preset=args.iterative_pc_preset,
                iterative_q_pc_type=args.iterative_q_pc_type,
                iterative_w_pc_type=args.iterative_w_pc_type,
                factor_solver_type=args.factor_solver_type,
                allow_dense_fallback=allow_dense_fallback,
            )
            rate_csv = args.rates_csv or _default_rates_csv(
                kind=kind,
                varphi=args.varphi,
                k=k,
                policy=args.solver_policy,
                nu_fixed=args.nu_fixed,
                implementation_backend=args.implementation_backend,
                linear_backend=args.linear_backend,
                iterative_preconditioner_preset=args.iterative_pc_preset,
                iterative_q_pc_type=args.iterative_q_pc_type,
                iterative_w_pc_type=args.iterative_w_pc_type,
                factor_solver_type=args.factor_solver_type,
                allow_dense_fallback=allow_dense_fallback,
            )
            diagnostics_csv = None
            if args.level_csv is None:
                diagnostics_csv = _default_diagnostics_csv(
                    kind=kind,
                    varphi=args.varphi,
                    k=k,
                    policy=args.solver_policy,
                    nu_fixed=args.nu_fixed,
                    implementation_backend=args.implementation_backend,
                    linear_backend=args.linear_backend,
                    iterative_preconditioner_preset=args.iterative_pc_preset,
                    iterative_q_pc_type=args.iterative_q_pc_type,
                    iterative_w_pc_type=args.iterative_w_pc_type,
                    factor_solver_type=args.factor_solver_type,
                    allow_dense_fallback=allow_dense_fallback,
                )
            output = args.output
            if output is None:
                output = _default_output_path(
                    kind=kind,
                    varphi=args.varphi,
                    k=k,
                    policy=args.solver_policy,
                    nu_fixed=args.nu_fixed,
                    implementation_backend=args.implementation_backend,
                    linear_backend=args.linear_backend,
                    iterative_preconditioner_preset=args.iterative_pc_preset,
                    iterative_q_pc_type=args.iterative_q_pc_type,
                    iterative_w_pc_type=args.iterative_w_pc_type,
                    factor_solver_type=args.factor_solver_type,
                    allow_dense_fallback=allow_dense_fallback,
                )
            elif args.kind == "both":
                output = output.with_name(f"{output.stem}-{kind}{output.suffix or '.png'}")
            figure = plot_manufactured_convergence(
                kind=kind,
                level_csv=level_csv,
                rate_csv=rate_csv,
                diagnostics_csv=diagnostics_csv,
                output=output,
                title=args.title,
            )
            print(f"Wrote {figure}")


if __name__ == "__main__":
    main()
