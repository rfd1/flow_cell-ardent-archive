"""Build the manuscript Phi/Psi Kirchhoff-transform figure."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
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

from flowcell_1d.kirchhoff_transform import (  # noqa: E402
    DEFAULT_DENSE_TABLE_SIZE,
    MANUSCRIPT_GAS_MOBILITY,
    MANUSCRIPT_RAW_VGM_B,
    MANUSCRIPT_RAW_VGM_CAP_S_C,
    KirchhoffTransform,
)
from flowcell_1d.legacy_1d_artifacts import (  # noqa: E402
    CONVERGENCE_DEFAULT_LAMBDA_G_B,
    convergence_csv_name,
    kirchhoff_transform_plot_name,
)
from flowcell_1d.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir  # noqa: E402
from flowcell_1d.units import R_SI_UNITS, bar_to_Pa, celcius_to_kelvin, psig_to_Pa  # noqa: E402


FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR / "flow-cell-1d")
SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d")
MANUSCRIPT_SATURATION_FLOOR = 1.0e-8
DEFAULT_INTEREST_MIN = 0.97825
DEFAULT_ZOOM_MIN = 0.95
MANUSCRIPT_CONVERGENCE_CASES = (
    (1, 8, 3, 10),
    (2, 8, 1, 8),
    (3, 2, 2, 8),
    (4, 8, 0, 5),
)


@dataclass(frozen=True)
class TransformParameters:
    a: float
    b: float
    m: float
    R: float
    p_gw: float
    nu: float
    saturation_floor: float


def _get_p_wg(temperature: float) -> float:
    return 875278.0 - 5958.08 * temperature + 10.18 * temperature * temperature


def manuscript_transform_parameters() -> TransformParameters:
    temperature = celcius_to_kelvin(20.0)
    p_ref = psig_to_Pa(0.0)
    gas_density = p_ref / (R_SI_UNITS * temperature)
    return TransformParameters(
        a=0.5,
        b=0.5,
        m=0.59,
        R=bar_to_Pa(0.0990) / p_ref,
        p_gw=_get_p_wg(temperature) / p_ref,
        nu=(1.81e-5 / gas_density) / (1.0e-3 / 55300.0),
        saturation_floor=MANUSCRIPT_SATURATION_FLOOR,
    )


def build_manuscript_transform(*, table_size: int = DEFAULT_DENSE_TABLE_SIZE) -> KirchhoffTransform:
    params = manuscript_transform_parameters()
    return KirchhoffTransform(
        a=params.a,
        b=params.b,
        m=params.m,
        R=params.R,
        p_gw=params.p_gw,
        nu=params.nu,
        saturation_floor=params.saturation_floor,
        gas_mobility=MANUSCRIPT_GAS_MOBILITY,
        raw_vgm_b=MANUSCRIPT_RAW_VGM_B,
        raw_vgm_cap_s_c=MANUSCRIPT_RAW_VGM_CAP_S_C,
        table_size=table_size,
    )


def manuscript_convergence_csvs(simulation_dir: Path = SIMULATION_DIR) -> list[Path]:
    paths: list[Path] = []
    for degree, mesh_count, refinement_min, refinement_max in MANUSCRIPT_CONVERGENCE_CASES:
        paths.append(
            simulation_dir
            / convergence_csv_name(
                varphi=0.10,
                k=degree,
                N=mesh_count,
                refinement_min=refinement_min,
                refinement_max=refinement_max,
                gas_mobility=MANUSCRIPT_GAS_MOBILITY,
                lambda_g_b=CONVERGENCE_DEFAULT_LAMBDA_G_B,
                raw_vgm_b=MANUSCRIPT_RAW_VGM_B,
                raw_vgm_cap_s_c=MANUSCRIPT_RAW_VGM_CAP_S_C,
            )
        )
    return paths


def observed_saturation_interval(simulation_dir: Path = SIMULATION_DIR) -> tuple[float, float] | None:
    lower = float("inf")
    upper = float("-inf")
    found = False
    for path in manuscript_convergence_csvs(simulation_dir):
        if not path.exists():
            continue
        data = pd.read_csv(path)
        required = {"s_min", "s_max", "s_out"}
        if not required.issubset(data.columns):
            continue
        lower = min(lower, float(data["s_min"].min()), float(data["s_out"].min()))
        upper = max(upper, float(data["s_max"].max()), float(data["s_out"].max()))
        found = True
    if not found:
        return None
    return lower, upper


def _shade_saturation_interval(ax, interval: tuple[float, float] | None) -> None:
    if interval is None:
        return
    lower, upper = interval
    ax.axvspan(lower, upper, color="C2", alpha=0.12, label="computed saturation range")


def _shade_inverse_interval(
    ax,
    transform: KirchhoffTransform,
    interval: tuple[float, float] | None,
) -> None:
    if interval is None:
        return
    lower, upper = interval
    z_lower = float(transform.phi_numeric(lower))
    z_upper = float(transform.phi_numeric(upper))
    ax.axhspan(lower, upper, color="C2", alpha=0.12, label="computed saturation range")
    ax.axvline(z_lower, color="C2", ls="--", lw=1.0, alpha=0.7)
    ax.axvline(z_upper, color="C2", ls="--", lw=1.0, alpha=0.7)


def _finish_axis(ax) -> None:
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="both", labelsize=8)


def build_kirchhoff_transform_plot(
    *,
    output_dir: Path = FIGURE_DIR,
    simulation_dir: Path = SIMULATION_DIR,
    table_size: int = DEFAULT_DENSE_TABLE_SIZE,
    interest_min: float | None = None,
    zoom_min: float = DEFAULT_ZOOM_MIN,
) -> Path:
    transform = build_manuscript_transform(table_size=table_size)
    observed_interval = observed_saturation_interval(simulation_dir)
    if observed_interval is None:
        observed_interval = (DEFAULT_INTEREST_MIN if interest_min is None else interest_min, 1.0)
    if interest_min is not None:
        observed_interval = (interest_min, observed_interval[1])
    observed_interval = (
        float(np.clip(observed_interval[0], transform.saturation_floor, 1.0)),
        float(np.clip(observed_interval[1], transform.saturation_floor, 1.0)),
    )
    zoom_min = float(np.clip(zoom_min, transform.saturation_floor, observed_interval[0]))

    s_full = transform.table.saturation_grid
    phi_full = transform.table.phi_grid
    z_full = np.linspace(transform.phi_floor, transform.phi_top, 5000)
    psi_full = transform.psi_numeric(z_full)
    s_zoom = np.linspace(zoom_min, 1.0, 3000)
    phi_zoom = transform.phi_numeric(s_zoom)
    z_zoom = np.linspace(float(transform.phi_numeric(zoom_min)), transform.phi_top, 3000)
    psi_zoom = transform.psi_numeric(z_zoom)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))
    ax_phi_full, ax_psi_full, ax_phi_zoom, ax_psi_zoom = axes.ravel()

    ax_phi_full.plot(s_full, phi_full, color="C0", lw=1.6)
    _shade_saturation_interval(ax_phi_full, observed_interval)
    ax_phi_full.axvline(zoom_min, color="0.35", ls=":", lw=1.0)
    ax_phi_full.set_xscale("log")
    ax_phi_full.set_title(r"$\Phi_h$ on $[10^{-8},1]$", fontsize=10)
    ax_phi_full.set_xlabel(r"$s$")
    ax_phi_full.set_ylabel(r"$z=\Phi_h(s)$")
    _finish_axis(ax_phi_full)

    ax_psi_full.plot(z_full, psi_full, color="C1", lw=1.6)
    _shade_inverse_interval(ax_psi_full, transform, observed_interval)
    ax_psi_full.set_title(r"$\Psi_h$ on $[\Phi_h(10^{-8}),0]$", fontsize=10)
    ax_psi_full.set_xlabel(r"$z$")
    ax_psi_full.set_ylabel(r"$s=\Psi_h(z)$")
    _finish_axis(ax_psi_full)

    ax_phi_zoom.plot(s_zoom, phi_zoom, color="C0", lw=1.8)
    _shade_saturation_interval(ax_phi_zoom, observed_interval)
    ax_phi_zoom.set_title(r"High-saturation view of $\Phi_h$", fontsize=10)
    ax_phi_zoom.set_xlabel(r"$s$")
    ax_phi_zoom.set_ylabel(r"$z=\Phi_h(s)$")
    _finish_axis(ax_phi_zoom)

    ax_psi_zoom.plot(z_zoom, psi_zoom, color="C1", lw=1.8)
    _shade_inverse_interval(ax_psi_zoom, transform, observed_interval)
    ax_psi_zoom.set_title(r"High-saturation view of $\Psi_h$", fontsize=10)
    ax_psi_zoom.set_xlabel(r"$z$")
    ax_psi_zoom.set_ylabel(r"$s=\Psi_h(z)$")
    _finish_axis(ax_psi_zoom)

    handles, labels = ax_phi_full.get_legend_handles_labels()
    if handles:
        fig.legend(handles[:1], labels[:1], loc="lower center", ncol=1, frameon=False)
        fig.subplots_adjust(bottom=0.12)
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))

    output_dir = ensure_dir(output_dir)
    output = output_dir / kirchhoff_transform_plot_name()
    fig.savefig(output, dpi=300, transparent=True)
    plt.close(fig)
    print(f"[plot] wrote {output}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=FIGURE_DIR)
    parser.add_argument("--simulation-dir", type=Path, default=SIMULATION_DIR)
    parser.add_argument("--table-size", type=int, default=DEFAULT_DENSE_TABLE_SIZE)
    parser.add_argument(
        "--interest-min",
        type=float,
        default=None,
        help="Override the lower saturation bound highlighted in the zoom.",
    )
    parser.add_argument("--zoom-min", type=float, default=DEFAULT_ZOOM_MIN)
    args = parser.parse_args()
    build_kirchhoff_transform_plot(
        output_dir=args.output_dir,
        simulation_dir=args.simulation_dir,
        table_size=args.table_size,
        interest_min=args.interest_min,
        zoom_min=args.zoom_min,
    )


if __name__ == "__main__":
    main()
