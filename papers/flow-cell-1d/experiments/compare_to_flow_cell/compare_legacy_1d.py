"""Plot the legacy 1D parameter-identification comparison figures."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data" / "compare_to_flow_cell"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_1d.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell_1d.legacy_1d_artifacts import compare_figure_name, compare_s_out_figure_name
from flowcell_1d.units import psig_to_Pa


FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR / "flow-cell-1d")
SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d" / "compare_to_flow_cell")
CALIBRATION_PRESSURES_PSIG = (63.5, 42.0, 21.75)
GAS_AXIS_LABEL = r"Total humid gas outlet flow ($10^{-4}$ mol s$^{-1}$)"
PRESSURE_AXIS_LABEL = "Water inlet gauge pressure (psig)"


def _calibration_groups(
    df: pd.DataFrame,
    gas_flow_mol_s: pd.Series,
    water_flow_mol_s: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the triplicate groups used by the fit and their mean/sd rows."""
    replicate_rows = []
    summary_rows = []
    for group_index, target_pressure in enumerate(CALIBRATION_PRESSURES_PSIG):
        mask = np.isclose(df["Pw (psig)"].to_numpy(dtype=float), target_pressure)
        pressures = df.loc[mask, "Pw (psig)"].to_numpy(dtype=float)
        gas = gas_flow_mol_s.loc[mask].to_numpy(dtype=float)
        water = water_flow_mol_s.loc[mask].to_numpy(dtype=float)
        if len(pressures) != 3:
            raise ValueError(
                f"Expected three calibration replicates at {target_pressure:g} psig, "
                f"found {len(pressures)}"
            )
        for pressure, gas_value, water_value in zip(pressures, gas, water):
            replicate_rows.append(
                {
                    "condition": group_index + 1,
                    "Pw_psig": pressure,
                    "gas_mol_s": gas_value,
                    "water_mol_s": water_value,
                }
            )
        summary_rows.append(
            {
                "condition": group_index + 1,
                "Pw_psig": float(np.mean(pressures)),
                "n": int(len(gas)),
                "gas_mean_mol_s": float(np.mean(gas)),
                "gas_sd_mol_s": float(np.std(gas, ddof=1)),
                "water_mean_mol_s": float(np.mean(water)),
                "water_sd_mol_s": float(np.std(water, ddof=1)),
            }
        )
    return pd.DataFrame(replicate_rows), pd.DataFrame(summary_rows)


def main(results_file: Path) -> None:
    results_file = results_file.resolve()
    experiment_file = (DATA_DIR / "sept3.csv").resolve()
    comparison_figure_file = (FIGURE_DIR / compare_figure_name(results_file)).resolve()
    saturation_figure_file = (FIGURE_DIR / compare_s_out_figure_name(results_file)).resolve()

    print(f"Reading experiment data from {experiment_file}")
    df = pd.read_csv(experiment_file)
    fig, ax = plt.subplots(nrows=2, figsize=(5.0, 5.0), sharex=True)
    d_gas = psig_to_Pa(0.0) / 8.314 / 298.0 * 1e-6
    u_gas = df["Vgas (mL)"] / df["tgas (s)"] * d_gas
    u_water = df["Vwater (mL)"] / df["twater (s)"] * 1.0 / 18.02
    replicates, summary = _calibration_groups(df, u_gas, u_water)
    print(f"Reading simulation data from {results_file}")
    df_sim = pd.read_csv(results_file)
    gas_axis_scale = 1.0e4

    replicate_style = {
        "marker": "o",
        "linestyle": "None",
        "markersize": 4.0,
        "markerfacecolor": "white",
        "markeredgecolor": "0.55",
        "markeredgewidth": 0.8,
        "label": "replicates",
    }
    mean_style = {
        "fmt": "o",
        "color": "0.0",
        "markerfacecolor": "white",
        "markeredgecolor": "0.0",
        "markersize": 5.0,
        "linewidth": 1.1,
        "capsize": 3.0,
        "label": "mean +/- 1 SD",
    }
    model_style = {
        "linestyle": "--",
        "marker": "D",
        "color": "0.15",
        "markerfacecolor": "white",
        "markeredgecolor": "0.15",
        "markersize": 4.5,
        "linewidth": 1.3,
        "label": "fitted model",
    }

    ax[0].plot(
        replicates["Pw_psig"],
        replicates["gas_mol_s"] * gas_axis_scale,
        **replicate_style,
    )
    ax[1].plot(replicates["Pw_psig"], replicates["water_mol_s"], **replicate_style)
    ax[0].errorbar(
        summary["Pw_psig"],
        summary["gas_mean_mol_s"] * gas_axis_scale,
        yerr=summary["gas_sd_mol_s"] * gas_axis_scale,
        **mean_style,
    )
    ax[1].errorbar(
        summary["Pw_psig"],
        summary["water_mean_mol_s"],
        yerr=summary["water_sd_mol_s"],
        **mean_style,
    )
    ax[0].plot(
        df_sim["Pw (psig)"],
        df_sim["Vg out mixed"] * gas_axis_scale,
        **model_style,
    )
    ax[1].plot(df_sim["Pw (psig)"], df_sim["Vl out mixed"], **model_style)

    ax[1].set_xlabel(PRESSURE_AXIS_LABEL)
    ax[0].set_ylabel(GAS_AXIS_LABEL)
    ax[1].set_ylabel(r"Water outlet flow (mol s$^{-1}$)")
    for axis in ax:
        axis.grid(color="0.85", linewidth=0.6)
    ax[0].legend(facecolor="white", framealpha=1.0, edgecolor="0.8", fontsize=8)
    ax[0].set_ylim([1.0, 1.75])
    ax[1].set_ylim([0.0, 0.08])
    ax[0].set_xlim([10.0, 70.0])
    fig.subplots_adjust(left=0.17, right=0.98, top=0.98, bottom=0.10, hspace=0.05)
    print(f"Writing comparison figure to {comparison_figure_file}")
    fig.savefig(comparison_figure_file, dpi=300)
    fig.savefig(comparison_figure_file.with_suffix(".pdf"))
    plt.close(fig)

    fig2, ax2 = plt.subplots()
    ax2.plot(df_sim["Pw (psig)"], df_sim["s out"], "--*", label="standard")
    ax2.grid()
    ax2.set_ylabel("Saturation")
    print(f"Writing saturation figure to {saturation_figure_file}")
    fig2.savefig(saturation_figure_file)
    plt.close(fig2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-file",
        type=Path,
        default=SIMULATION_DIR / "results.csv",
        help="Simulation CSV to compare against the tracked experiment data.",
    )
    args = parser.parse_args()
    main(args.results_file)
