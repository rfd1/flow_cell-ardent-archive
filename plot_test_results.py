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
    
    print(f"t1k = {t1ks}")
    print(f"t2k = {t2ks}")
    return t1ks, t2ks


def file_to_SNES_function_norms(filename: str, dataset: int = 1) -> list[float]:
    j = 0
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

            print("j = %i, dataset = %i" % (j, dataset))
            if (j < dataset):
                continue
            if (j > dataset):
                break

            if 'SNES Function norm' in line:
                print(line)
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
            
            # if snes_full_step_value is not None:
            #     print(f"SNES Function norms at k={i_k} : previous={snes_previous_value}, linesearch={snes_linesearch_value}, full_step={snes_full_step_value}")
    
    for i in range(len(linesearch_norms)):
        print(f"k={i}: linesearch norm={linesearch_norms[i]}, full step norm={full_step_norms[i]}") 
    # print(f"SNES Function norms = {norms}")
    # return norms


if __name__ == "__main__":
    # file_to_tjks("test-results-k1.txt")
    file_to_SNES_function_norms("test-results-k1.txt")

# t1k = [
#     -57.69,
#     -17.902,
#     -8.695,
#     -3.63776,
#     -0.39206,
#     1.8765,
#     3.56319,
#     5.49882,
#     7.900,
#     10.93842,
#     16.72281,
#     16.45605,
# ]
# t2k = [
#     -7.035,
#     -2.9045,
#     -1.6733,
#     -0.9982,
#     -0.5875,
#     -0.32327,
#     -0.14670,
#     0.02678,
#     0.18145,
#     0.28801,
# ]
# k = 7, t1k: 5.49882, t2k: 0.02678
# k = 8, t1k: 7.90011, t2k: 0.18145
# k = 9, t1k: 10.93556, t2k: 0.27316
# k = 10, t1k: 16.72206, t2k: 0.29800
# k = 11, t1k: 16.45541, t2k: 0.28783
