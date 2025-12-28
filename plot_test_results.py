import matplotlib.pyplot as plt
import os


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
    snes_previous_value = None
    snes_linesearch_value = None
    with open(filename, "r") as f:
        for line in f:
            if line.startswith("k = ") and 'alpha' in line:
                i_k = int(line.split(', ')[0].split(" = ")[1])
                snes_previous_value = None
                snes_linesearch_value = None
                if (i_k == 0):
                    j += 1

            if (j < dataset):
                continue
            if (j > dataset):
                break

            if 'SNES Function norm' in line:
                parts = line.split(" ")
                norm = float(parts[-1])
                i_j = int(parts[2])
                if snes_previous_value is None and i_k == 0:
                    snes_previous_value = norm
                    linesearch_norms = [norm]
                    full_step_norms = [norm]
                elif snes_linesearch_value is None and i_j == 1:
                    snes_linesearch_value = norm
                    linesearch_norms.append(norm)
                elif i_j == 1:
                    full_step_norms.append(norm)

            if ('Line search' in line) and ('lambda' in line):
                lambda_value = float(line.split("lambda=")[1])
                lambdas.append(lambda_value)
            elif 'Line search: Using full step:' in line:
                lambdas.append(1.0)


            # if snes_full_step_value is not None:
            #     print(f"SNES Function norms at k={i_k} : previous={snes_previous_value}, linesearch={snes_linesearch_value}, full_step={snes_full_step_value}")

    for i in range(len(linesearch_norms)):
        if i == 0:
            print(f"k={i}: linesearch norm={linesearch_norms[i]}, full step norm={full_step_norms[i]}")
        else:
            print(f"k={i}: linesearch norm={linesearch_norms[i]}, lambda={lambdas[i-1]}, full step norm={full_step_norms[i]}")
    # print(f"SNES Function norms = {norms}")
    return linesearch_norms, full_step_norms, lambdas 


def main(filename: str, dataset=1):
    t1ks, t2ks = file_to_tjks(filename, dataset)
    linesearch_norms, full_step_norms, lambdas = file_to_SNES_function_norms(filename, dataset)
    coeffs_Vg, coeffs_Vs = file_to_coeffs(filename, dataset)

    fig, ax = plt.subplots(3, 1, figsize=(5, 7), sharex=True)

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

    fig.tight_layout()
    output_file = os.path.join("latex", filename.replace(".txt", "_plot.png"))
    fig.savefig(output_file)


if __name__ == "__main__":
    main("test-results-k1.txt")
    main("test-results-k2.txt")
    main("test-results-k3.txt")
    main("test-results-k4.txt")
