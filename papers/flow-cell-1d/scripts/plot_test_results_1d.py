"""Plot timing and stabilization trends from legacy 1D solver logs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_1d.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell_1d.legacy_1d_artifacts import diagnostics_log_name


FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR / "flow-cell-1d")
SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d")


def file_to_boundary_stabilization_delta(filename: Path) -> float | None:
    with filename.open("r") as handle:
        for line in handle:
            if line.startswith("boundary_stabilization_delta:"):
                return float(line.split(":")[1].strip())
            if line.startswith("flux_regularization_eps:"):
                return float(line.split(":")[1].strip())
    return None


def file_to_tjks(filename: Path, dataset: int = 1) -> tuple[list[float], list[float]]:
    t1ks: list[float] = []
    t2ks: list[float] = []
    dataset_index = 0
    with filename.open("r") as handle:
        for line in handle:
            if line.startswith("k = ") and "t1k" in line:
                parts = line.split(", ")
                iteration = int(parts[0].split(" = ")[1])
                if iteration == 0:
                    dataset_index += 1
                if dataset_index != dataset:
                    continue
                t1ks.append(float(parts[1].split(": ")[1]))
                t2ks.append(float(parts[2].split(": ")[1]))
    return t1ks, t2ks


def file_to_coeffs(filename: Path, dataset: int = 1) -> tuple[list[float], list[float]]:
    coeffs1: list[float] = []
    coeffs2: list[float] = []
    dataset_index = 0
    with filename.open("r") as handle:
        for line in handle:
            if line.startswith("k = ") and "coeffs" in line:
                parts = line.split(", ")
                iteration = int(parts[0].split(" = ")[1])
                if iteration == 0:
                    dataset_index += 1
                if dataset_index != dataset:
                    continue
                coeffs1.append(float(parts[1].split(": ")[1]))
                coeffs2.append(float(parts[2]))
    return coeffs1, coeffs2


def file_to_snes_function_norms(filename: Path, dataset: int = 1) -> tuple[list[float], list[float], list[float]]:
    dataset_index = 0
    lambdas: list[float] = []
    linesearch_norms: list[float] = []
    full_step_norms: list[float] = []
    initial_norm: float | None = None
    current_iteration: int | None = None
    stage1_norms: list[float] = []
    current_lambda: float | None = None

    def flush_iteration() -> None:
        nonlocal initial_norm, stage1_norms, current_lambda
        if current_iteration is None:
            return
        if initial_norm is None and stage1_norms:
            initial_norm = stage1_norms[0]
            linesearch_norms.append(initial_norm)
            full_step_norms.append(initial_norm)
        if stage1_norms:
            linesearch_norms.append(stage1_norms[0])
            full_step_norms.append(stage1_norms[1] if len(stage1_norms) > 1 else float("nan"))
            lambdas.append(float("nan") if current_lambda is None else current_lambda)
        stage1_norms = []
        current_lambda = None

    with filename.open("r") as handle:
        for line in handle:
            if line.startswith("k = ") and "alpha" in line:
                iteration = int(line.split(", ")[0].split(" = ")[1])
                if iteration == 0:
                    if dataset_index == dataset and current_iteration is not None:
                        flush_iteration()
                    dataset_index += 1
                if dataset_index == dataset and current_iteration is not None:
                    flush_iteration()
                current_iteration = iteration

            if dataset_index < dataset:
                continue
            if dataset_index > dataset:
                break

            if "SNES Function norm" in line:
                norm = float(line.split(" ")[-1])
                stage = int(line.split(" ")[2])
                if stage == 0 and initial_norm is None:
                    initial_norm = norm
                    linesearch_norms.append(norm)
                    full_step_norms.append(norm)
                elif stage == 1:
                    stage1_norms.append(norm)

            if "Line search" in line and "lambda" in line:
                current_lambda = float(line.split("lambda=")[1])
            elif "Line search: Using full step:" in line:
                current_lambda = 1.0

    flush_iteration()
    return linesearch_norms, full_step_norms, lambdas


def main(filename: Path, dataset: int = 1) -> None:
    boundary_stabilization_delta = file_to_boundary_stabilization_delta(filename)
    t1ks, t2ks = file_to_tjks(filename, dataset)
    linesearch_norms, full_step_norms, lambdas = file_to_snes_function_norms(filename, dataset)
    coeffs_vg, coeffs_vs = file_to_coeffs(filename, dataset)

    fig, axes = plt.subplots(3, 1, figsize=(5, 7), sharex=True)
    if boundary_stabilization_delta is not None:
        fig.suptitle(rf"FlowCell Diagnostics ($\delta_h={boundary_stabilization_delta:.1e}$)")

    axes[0].plot(range(len(t1ks)), t1ks, marker="o", label="$t_1^k$")
    axes[0].plot(range(len(t2ks)), t2ks, marker="s", label="$t_2^k$")
    axes[0].plot(range(len(coeffs_vg)), coeffs_vg, marker="v", label="$t_3^k$")
    axes[0].plot(range(len(coeffs_vs)), coeffs_vs, marker="^", label="$t_4^k$")
    axes[0].axhline(0, color="gray", linestyle="--")
    axes[0].legend(ncols=2)
    axes[0].set_ylim([-5.0, 5.0])
    axes[0].grid()

    axes[1].plot(range(len(linesearch_norms)), linesearch_norms, marker="o", label="Line Search Step")
    axes[1].plot(range(len(full_step_norms)), full_step_norms, marker="s", label="Full Step")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Residual L2-Norm")
    axes[1].legend()
    axes[1].grid()

    axes[2].plot(range(1, len(lambdas) + 1), lambdas, marker="o", label="Line Search Lambda")
    axes[2].set_xlabel("Step k")
    axes[2].set_ylabel("Lambda")
    axes[2].legend()
    axes[2].grid()

    if boundary_stabilization_delta is not None:
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    else:
        fig.tight_layout()
    output_file = FIGURE_DIR / filename.name.replace(".txt", "_plot.png")
    fig.savefig(output_file)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=10, help="Base unstructured-mesh resolution used for the diagnostic run.")
    parser.add_argument("--ks", default="1,2,3,4", help="Comma-separated polynomial degrees.")
    parser.add_argument("--varphi", type=float, default=0.10, help="Membrane-active fraction.")
    parser.add_argument(
        "--num-refinements",
        type=int,
        default=0,
        help="Uniform refinement level used for the diagnostic run.",
    )
    parser.add_argument("--dataset", type=int, default=1, help="Dataset index inside each log file.")
    args = parser.parse_args()

    ks = tuple(int(k.strip()) for k in args.ks.split(",") if k.strip())
    for k in ks:
        main(
            SIMULATION_DIR / diagnostics_log_name(
                k=k,
                N=args.N,
                varphi=args.varphi,
                num_refinements=args.num_refinements,
            ),
            dataset=args.dataset,
        )
