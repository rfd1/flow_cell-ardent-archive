"""Aggregate cgw-gradient simplified convergence diagnostics into a report."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_1d.legacy_1d_artifacts import convergence_fit_diagnostics_name  # noqa: E402
from flowcell_1d.paths import SIMULATION_ARTIFACTS_DIR  # noqa: E402


DEFAULT_SIMULATION_DIR = SIMULATION_ARTIFACTS_DIR / "flow-cell-1d"
WINDOWS = {
    1: {"N": 8, "refinement_min": 3, "refinement_max": 10},
    2: {"N": 8, "refinement_min": 1, "refinement_max": 8},
    3: {"N": 2, "refinement_min": 2, "refinement_max": 8},
    4: {"N": 8, "refinement_min": 0, "refinement_max": 5},
}
FORMULATIONS = (("kirchhoff", "Kirchhoff"), ("pressure-saturation", "PS"))
FIELDS = (
    ("P", "P", "d"),
    ("Pi", "Pi/s", "d"),
    ("Vp", "Vg", "d"),
    ("Vpi", "VPi/Vs", "d"),
    ("Ug", "Ug", "d+1"),
    ("Ul", "Ul", "d+1"),
    ("dUg", "Ug'", "d"),
    ("dUl", "Ul'", "d"),
    ("E_Ugbot", "Ug(0)", "d+1"),
)


def _read_diagnostics(
    *,
    simulation_dir: Path,
    varphi: float,
    k: int,
    formulation: str,
    cgw_gradient_model: str,
) -> pd.DataFrame | None:
    window = WINDOWS[k]
    path = simulation_dir / convergence_fit_diagnostics_name(
        varphi=varphi,
        k=k,
        N=window["N"],
        refinement_min=window["refinement_min"],
        refinement_max=window["refinement_max"],
        formulation=formulation,
        gas_mobility="vgm",
        cgw_gradient_model=cgw_gradient_model,
    )
    if not path.exists():
        print(f"[aggregate-cgw] missing {path}", file=sys.stderr)
        return None
    return pd.read_csv(path)


def _rate_cell(df: pd.DataFrame | None, field: str) -> str:
    if df is None:
        return "-"
    row = df.loc[df["field"] == field]
    if row.empty:
        return "-"
    rate = row["display_rate"].iloc[0]
    if pd.isna(rate):
        return "-"
    flags = []
    fit_status = str(row["fit_status"].iloc[0])
    if "precision_limited" in fit_status:
        flags.append("PL")
    if "unstable_local_rates" in fit_status:
        flags.append("ULR")
    if "wide_ci" in fit_status:
        flags.append("CI")
    suffix = "" if not flags else f" ({','.join(flags)})"
    return f"{float(rate):0.2f}{suffix}"


def _table(
    *,
    simulation_dir: Path,
    varphi: float,
    cgw_models: tuple[str, ...],
) -> list[str]:
    headers = []
    diagnostics: dict[tuple[str, str, int], pd.DataFrame | None] = {}
    for cgw_model in cgw_models:
        for formulation, label in FORMULATIONS:
            headers.append(f"{label}+{cgw_model}")
            for k in WINDOWS:
                diagnostics[(cgw_model, formulation, k)] = _read_diagnostics(
                    simulation_dir=simulation_dir,
                    varphi=varphi,
                    k=k,
                    formulation=formulation,
                    cgw_gradient_model=cgw_model,
                )

    lines = [
        "| Field | d | " + " | ".join(headers) + " | predicted |",
        "| --- | --- | " + " | ".join("---" for _ in headers) + " | --- |",
    ]
    for field, label, predicted in FIELDS:
        for k in WINDOWS:
            cells = []
            for cgw_model in cgw_models:
                for formulation, _ in FORMULATIONS:
                    cells.append(_rate_cell(diagnostics[(cgw_model, formulation, k)], field))
            lines.append(
                f"| `{label}` | {k} | " + " | ".join(cells) + f" | {predicted} |"
            )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation-dir", type=Path, default=DEFAULT_SIMULATION_DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--varphis", default="0.10 1.00")
    parser.add_argument("--cgw-gradient-models", default="neglected full")
    args = parser.parse_args()

    varphis = tuple(float(value) for value in args.varphis.split())
    cgw_models = tuple(value.strip() for value in args.cgw_gradient_models.split() if value.strip())

    body: list[str] = []
    body.append("# Cgw-gradient simplified convergence report\n")
    body.append(
        "Rates are read from plot fit-diagnostics CSVs. Flags: `PL` precision-limited, "
        "`ULR` unstable local rates, `CI` wide confidence interval.\n"
    )
    for varphi in varphis:
        body.append(f"## varphi = {varphi:0.2f}\n")
        body.extend(_table(
            simulation_dir=args.simulation_dir,
            varphi=varphi,
            cgw_models=cgw_models,
        ))
        body.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(body), encoding="utf-8")
    print(f"[aggregate-cgw] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
