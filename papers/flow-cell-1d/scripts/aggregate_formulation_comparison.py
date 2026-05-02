"""Aggregate fit-diagnostics CSVs into the side-by-side rate tables for the
formulation-comparison study (`tasks/formulation-comparison.md`).

Run after `scripts/run_formulation_comparison_ladders.sh` and the corresponding
`scripts/plot_flowcell_1d.py` invocations have written fit-diagnostics CSVs for
each branch.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_1d.legacy_1d_artifacts import convergence_fit_diagnostics_name  # noqa: E402
from flowcell_1d.paths import SIMULATION_ARTIFACTS_DIR  # noqa: E402


SIMULATION_DIR = SIMULATION_ARTIFACTS_DIR / "flow-cell-1d"

# Per-degree windows used by the formulation-comparison study.
WINDOWS = {
    1: (3, 10),
    2: (1, 8),
    3: (0, 6),
    4: (0, 5),
}

# (formulation, gas_mobility, label) tuples for each comparison column.
BRANCHES = [
    ("kirchhoff", "corey", "Kirch+Corey"),
    ("kirchhoff", "vgm", "Kirch+VGM"),
    ("pressure-saturation", "corey", "PS+Corey"),
    ("pressure-saturation", "vgm", "PS+VGM"),
]

# Primary fields and their predicted polynomial-interpolation rates.
FIELDS = [
    ("P", "P", "d"),
    ("Pi", r"\\Pi/s", "d"),
    ("Vp", "V_g", "d"),
    ("Vpi", r"V_\\Pi/V_s", "d"),
    ("Ug", "U_g", "d+1"),
    ("Ul", "U_l", "d+1"),
    ("dUg", "U_g'", "d"),
    ("dUl", "U_l'", "d"),
    ("E_Ugbot", "U_g(0)", "d+1"),
]


def _read_fit_diagnostics(
    *,
    varphi: float,
    k: int,
    formulation: str,
    gas_mobility: str,
) -> pd.DataFrame | None:
    rmin, rmax = WINDOWS[k]
    name = convergence_fit_diagnostics_name(
        varphi=varphi,
        k=k,
        N=8,
        refinement_min=rmin,
        refinement_max=rmax,
        formulation=formulation,
        gas_mobility=gas_mobility,
    )
    path = SIMULATION_DIR / name
    if not path.exists():
        print(f"[aggregate] missing {path}", file=sys.stderr)
        return None
    return pd.read_csv(path)


def _rate_for(df: pd.DataFrame | None, field: str) -> str:
    if df is None:
        return "—"
    row = df.loc[df["field"] == field]
    if row.empty:
        return "—"
    fit_displayed = bool(row["fit_displayed"].iloc[0])
    precision_limited = bool(row["precision_limited"].iloc[0])
    rate = row["display_rate"].iloc[0]
    if pd.isna(rate):
        reason = row.get("precision_limit_reason", pd.Series([""])).iloc[0]
        return f"–({reason})" if isinstance(reason, str) and reason else "—"
    rate_str = f"{rate:.2f}"
    annotations = []
    if not fit_displayed:
        annotations.append("ND")
    if precision_limited:
        annotations.append("PL")
    if annotations:
        rate_str += f"({','.join(annotations)})"
    return rate_str


def _table_for_varphi(varphi: float) -> list[str]:
    lines: list[str] = []
    lines.append(
        "| Field | d | "
        + " | ".join(f"{label}" for _, _, label in BRANCHES)
        + " | predicted |"
    )
    lines.append(
        "| ----- | --- | "
        + " | ".join("---" for _ in BRANCHES)
        + " | --------- |"
    )
    for field, latex, predicted in FIELDS:
        for k in (1, 2, 3, 4):
            cells = []
            for formulation, gas_mobility, _ in BRANCHES:
                df = _read_fit_diagnostics(
                    varphi=varphi,
                    k=k,
                    formulation=formulation,
                    gas_mobility=gas_mobility,
                )
                cells.append(_rate_for(df, field))
            lines.append(
                f"| `{latex}` | {k} | " + " | ".join(cells) + f" | {predicted} |"
            )
    return lines


def _sigma_summary_path(*, varphi: float, label: str) -> Path:
    return SIMULATION_DIR / (
        f"sigma-min-summary-flowcell-phi={varphi:0.2f}-N=8-label={label}.csv"
    )


def _read_sigma_min_star(*, varphi: float, label: str, k: int, refinement: int) -> str:
    path = _sigma_summary_path(varphi=varphi, label=label)
    if not path.exists():
        return "—"
    df = pd.read_csv(path)
    row = df.loc[(df["k"] == k) & (df["refinement"] == refinement)]
    if row.empty:
        return "—"
    val = row.iloc[0].get("sigma_min_star")
    if pd.isna(val):
        return "—"
    return f"{float(val):.3e}"


def _sigma_table_for_varphi(varphi: float) -> list[str]:
    """Side-by-side sigma_min_star at r=3 across the four branches.

    Sigma summary CSVs use per-degree labels of the form `<branch>-k<d>` written
    by `scripts/run_formulation_comparison_ladders.sh`. Each (varphi, k) pair
    has an entry per refinement up to sigma-min-refinement-max (=3 here).
    """
    phi_token = "phi010" if varphi == 0.10 else "phi100"
    # Kirch+Corey sigma values come from prior studies (sigmaA at varphi=0.10,
    # varphi1 at varphi=1.00, both with single-label summaries that aren't
    # split per-k); the helper looks up by (k, refinement) directly.
    legacy_kirchhoff_corey_label = "sigmaA" if varphi == 0.10 else "varphi1"
    branch_labels = {
        "kirchhoff-corey": legacy_kirchhoff_corey_label,
        "kirchhoff-vgm": f"kirchhoff-vgm-{phi_token}",
        "ps-corey": f"ps-corey-{phi_token}",
        "ps-vgm": f"ps-vgm-{phi_token}",
    }
    lines: list[str] = []
    lines.append(
        "| d | r | "
        + " | ".join(label for _, _, label in BRANCHES)
        + " |"
    )
    lines.append(
        "| --- | --- | "
        + " | ".join("---" for _ in BRANCHES)
        + " |"
    )
    for k in (1, 2, 3, 4):
        cells = []
        for formulation, gas_mobility, _label in BRANCHES:
            key = (
                ("kirchhoff" if formulation == "kirchhoff" else "ps")
                + "-"
                + gas_mobility
            )
            base_label = branch_labels.get(key)
            if base_label is None:
                cells.append("—")
                continue
            # Kirch+Corey legacy summaries are single-label and may not have
            # every k; the new branches use per-degree label suffixes.
            if base_label.startswith("kirchhoff-") or base_label.startswith("ps-"):
                label = f"{base_label}-k{k}"
            else:
                label = base_label
            cells.append(_read_sigma_min_star(varphi=varphi, label=label, k=k, refinement=3))
        lines.append(f"| {k} | 3 | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="tasks/formulation-comparison.md")
    args = parser.parse_args()

    out_path = Path(args.out)
    body: list[str] = []
    body.append("# Pressure-saturation vs Kirchhoff: 1D flow-cell convergence comparison\n")
    body.append(
        "Side-by-side rates and conditioning for the (P, s) discretization vs the\n"
        "current Kirchhoff (P, Π) form, at the same per-degree refinement\n"
        "windows used in the prior 1D convergence reports. This is a data-only\n"
        "report; manuscript revisions are out of scope here.\n"
    )

    body.append("## Setup recap\n")
    body.append(
        "- Per-degree refinement windows: `d=1: r ∈ [3,9]`, `d=2: r ∈ [1,7]`,\n"
        "  `d=3: r ∈ [0,5]`, `d=4: r ∈ [0,4]`.\n"
        "- Mesh: unstructured (`varphi=0.10`) or uniform (`varphi=1.00`),\n"
        "  same as prior studies.\n"
        "- Error mode: adjacent-level (manuscript convention).\n"
        "- Annotations: `ND` = fit not displayed (suppressed by plot script);\n"
        "  `PL` = precision-limited series (hit the absolute floor before the\n"
        "  window ended).\n"
    )

    body.append("## 1. Side-by-side rate tables\n")
    body.append("### varphi = 0.10\n")
    body.extend(_table_for_varphi(0.10))
    body.append("")
    body.append("### varphi = 1.00\n")
    body.extend(_table_for_varphi(1.00))
    body.append("")

    body.append(
        "**Field key.** `P` is the gas pressure error, `Pi` is the\n"
        "Kirchhoff-transformed potential `Π` for the Kirchhoff branches and the\n"
        "saturation `s` for the pressure-saturation branches (column reused for\n"
        "comparison clarity). `Vp/Vpi` are the mixed flux variables. `Ug/Ul`\n"
        "are the gas/water mass-flux variables; `dUg/dUl` are their gradients.\n"
        "`E_Ugbot` is the inlet flux observable `U_g_h(0)`.\n"
    )

    body.append("## 2. sigma_min* comparison at r=3\n")
    body.append("### varphi = 0.10\n")
    body.extend(_sigma_table_for_varphi(0.10))
    body.append("")
    body.append("### varphi = 1.00\n")
    body.extend(_sigma_table_for_varphi(1.00))
    body.append("")

    body.append("## 3. Interpretation\n")
    body.append(
        "*To be written by hand from the tables above. Three questions to address:*\n"
        "(a) Are PS rates closer to polynomial-interpolation predictions than Kirchhoff?\n"
        "(b) Does VGM gas mobility shift either branch?\n"
        "(c) Conditioning trade-off (sigma_min*) direction.\n"
    )

    body.append("## 4. Failure modes\n")
    body.append(
        "*To be written from observed Newton failures (if any) during the\n"
        "ladder runs. If all six new branches × four degrees converge cleanly,\n"
        "this section is a single line stating so.*\n"
    )

    body.append("## 5. Reproducibility\n")
    body.append("```bash")
    body.append(". /dolfinx-env/bin/activate")
    body.append("# Run all six new comparison branches (Kirchhoff+VGM, PS+Corey, PS+VGM at both varphi):")
    body.append("scripts/run_formulation_comparison_ladders.sh")
    body.append("# Generate fit-diagnostics CSVs for each branch:")
    body.append("python scripts/aggregate_formulation_comparison.py")
    body.append("```")
    body.append("")
    body.append(
        "Existing baseline CSVs (Kirchhoff+Corey at both varphi) are unchanged;\n"
        "they live alongside the new artifacts under\n"
        "`artifacts/simulations/flow-cell-1d/` and are picked up automatically\n"
        "by the aggregation script via the default formulation/gas tokens.\n"
    )

    out_path.write_text("\n".join(body) + "\n")
    print(f"[aggregate] wrote {out_path}")


if __name__ == "__main__":
    main()
