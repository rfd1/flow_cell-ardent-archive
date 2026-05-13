"""Plot timing and stabilization trends from saved convergence-suite logs."""

import matplotlib.pyplot as plt
import os

from flowcell_1d.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir


FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR)
SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR)


def file_to_boundary_stabilization_delta(filename: str) -> float | None:
    with open(filename, "r") as f:
        for line in f:
            if line.startswith("boundary_stabilization_delta:"):
                return float(line.split(":")[1].strip())
            if line.startswith("flux_regularization_eps:"):
                return float(line.split(":")[1].strip())
    return None


def file_to_tjks(filename: str, dataset: int = 1) -> list[float]:
    t1ks = []
    t2ks = []
    j = 0
    with open(filename, "r") as f:
        for line in f:
            if line.startswith("k = ") and 't1k' in line:
                parts = line.split(", ")
                i_k = int(parts[0].split(" = ")[1])
                if (i_k == 0):
                    j += 1
                if (j != dataset):
                    continue
                t1k = float(parts[1].split(": ")[1])
                t2k = float(parts[2].split(": ")[1])
                t1ks.append(t1k)
                t2ks.append(t2k)

    # print(f"t1k = {t1ks}")
    # print(f"t2k = {t2ks}")
    return t1ks, t2ks


def file_to_coeffs(filename: str, dataset: int = 1) -> list[float]:
    coeffs1 = []
    coeffs2 = []
    j = 0
    with open(filename, "r") as f:
        for line in f:
            if line.startswith("k = ") and 'coeffs' in line:
                parts = line.split(", ")
                i_k = int(parts[0].split(" = ")[1])
                if (i_k == 0):
                    j += 1
                if (j != dataset):
                    continue
                coeff1 = float(parts[1].split(": ")[1])
                coeff2 = float(parts[2])
                coeffs1.append(coeff1)
                coeffs2.append(coeff2)

    # print(f"coeffs1 = {coeffs1}")
    # print(f"coeffs2 = {coeffs2}")
    return coeffs1, coeffs2


def file_to_SNES_function_norms(filename: str, dataset: int = 1) -> list[float]:
    j = 0
    lambdas = []
    linesearch_norms = []
    full_step_norms = []
    initial_norm = None
    current_iteration = None
    stage1_norms = []
    current_lambda = None

    def flush_iteration() -> None:
        nonlocal initial_norm, stage1_norms, current_lambda
        if current_iteration is None:
            return
        if initial_norm is None and stage1_norms:
            # The first 0-norm recorded for the dataset is the shared baseline.
            initial_norm = stage1_norms[0]
            linesearch_norms.append(initial_norm)
            full_step_norms.append(initial_norm)
        if stage1_norms:
            linesearch_norms.append(stage1_norms[0])
            if len(stage1_norms) > 1:
                full_step_norms.append(stage1_norms[1])
            else:
                full_step_norms.append(float("nan"))
            lambdas.append(float("nan") if current_lambda is None else current_lambda)
        stage1_norms = []
        current_lambda = None

    with open(filename, "r") as f:
        for line in f:
            if line.startswith("k = ") and 'alpha' in line:
                i_k = int(line.split(', ')[0].split(" = ")[1])
                if (i_k == 0):
                    if j == dataset and current_iteration is not None:
                        flush_iteration()
                    j += 1
                if j == dataset and current_iteration is not None:
                    flush_iteration()
                current_iteration = i_k

            if (j < dataset):
                continue
            if (j > dataset):
                break

            if 'SNES Function norm' in line:
                parts = line.split(" ")
                norm = float(parts[-1])
                i_j = int(parts[2])
                if i_j == 0 and initial_norm is None:
                    initial_norm = norm
                    linesearch_norms.append(norm)
                    full_step_norms.append(norm)
                elif i_j == 1:
                    stage1_norms.append(norm)

            if ('Line search' in line) and ('lambda' in line):
                current_lambda = float(line.split("lambda=")[1])
            elif 'Line search: Using full step:' in line:
                current_lambda = 1.0

    flush_iteration()

    for i in range(len(linesearch_norms)):
        if i == 0:
            print(f"k={i}: linesearch norm={linesearch_norms[i]}, full step norm={full_step_norms[i]}")
        else:
            lambda_value = lambdas[i-1] if i - 1 < len(lambdas) else float("nan")
            print(
                f"k={i}: linesearch norm={linesearch_norms[i]}, "
                f"lambda={lambda_value}, full step norm={full_step_norms[i]}"
            )
    return linesearch_norms, full_step_norms, lambdas 


def main(filename: str, dataset=1):
    boundary_stabilization_delta = file_to_boundary_stabilization_delta(filename)
    t1ks, t2ks = file_to_tjks(filename, dataset)
    linesearch_norms, full_step_norms, lambdas = file_to_SNES_function_norms(filename, dataset)
    coeffs_Vg, coeffs_Vs = file_to_coeffs(filename, dataset)

    fig, ax = plt.subplots(3, 1, figsize=(5, 7), sharex=True)
    if boundary_stabilization_delta is not None:
        fig.suptitle(rf"FlowCell Diagnostics ($\delta_h={boundary_stabilization_delta:.1e}$)")

    ax[0].plot(range(len(t1ks)), t1ks, marker='o', label='$t_1^k$')
    ax[0].plot(range(len(t2ks)), t2ks, marker='s', label='$t_2^k$')
    ax[0].plot(range(len(coeffs_Vg)), coeffs_Vg, marker='v', label='$t_3^k$')
    ax[0].plot(range(len(coeffs_Vs)), coeffs_Vs, marker='^', label='$t_4^k$')
    ax[0].axhline(0, color='gray', linestyle='--')
    # ax[0].set_ylabel('t values')
    ax[0].legend(ncols=2)
    ax[0].set_ylim([-5., 5.])
    ax[0].grid()

    ax[1].plot(range(len(linesearch_norms)), linesearch_norms, marker='o', label='Line Search Step')
    ax[1].plot(range(len(full_step_norms)), full_step_norms, marker='s', label='Full Step')
    ax[1].set_yscale('log')
    ax[1].set_ylabel('Residual L2-Norm')
    ax[1].legend()
    ax[1].grid()

    ax[2].plot(range(1, len(lambdas)+1), lambdas, marker='o', label='Line Search Lambda')
    ax[2].set_xlabel('Step k')
    ax[2].set_ylabel('Lambda')
    ax[2].legend()
    ax[2].grid()

    if boundary_stabilization_delta is not None:
        fig.tight_layout(rect=(0., 0., 1., 0.97))
    else:
        fig.tight_layout()
    output_file = FIGURE_DIR / os.path.basename(filename).replace(".txt", "_plot.png")
    fig.savefig(output_file)


if __name__ == "__main__":
    main(str(SIMULATION_DIR / "test-results-k1.txt"))
    main(str(SIMULATION_DIR / "test-results-k2.txt"))
    main(str(SIMULATION_DIR / "test-results-k3.txt"))
    main(str(SIMULATION_DIR / "test-results-k4.txt"))
