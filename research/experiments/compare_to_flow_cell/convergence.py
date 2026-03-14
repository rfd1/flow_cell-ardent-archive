from pathlib import Path

import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(5., 5.))
PROJECT_ROOT = Path(__file__).resolve().parents[3]
FIGURE_DIR = PROJECT_ROOT / "artifacts" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

P_gin = (6. + 14.7)/(147. + 14.7)
fs = [
  1.426741443851e-01,
  8.056899879154e-02,
  7.225670731781e-02,
  1.159326276656e-02,
  5.061095092041e-04,
  3.363855441209e-06,
  3.101368195867e-07,
  3.002110271887e-07
]
ax.semilogy(list(range(len(fs))), fs, 'o-', mfc="None", label="$\\mathsf{P_{g,in}} = %4.3f$" % P_gin)

P_gin = (20.375 + 14.7)/(147. + 14.7)
fs = [
  2.672541992184e-01,
  2.001446114761e-01,
  2.615616203978e-02,
  8.060323934010e-04,
  1.827487636178e-06,
  1.620432520396e-07,
  1.246824501809e-07
]
ax.semilogy(list(range(len(fs))), fs, 'o-', mfc="None", label="$\\mathsf{P_{g,in}} = %4.3f$" % P_gin)


P_gin = (34.75 + 14.7)/(147. + 14.7)
fs = [
  4.062885530794e-01,
  2.889776106045e-01,
  9.731301286603e-02,
  3.419682827888e-03,
  2.079501611340e-05,
  1.233410208965e-07,
  1.233410208965e-07
]
ax.semilogy(list(range(len(fs))), fs, 'o-', mfc="None", label="$\\mathsf{P_{g,in}} = %4.3f$" % P_gin)

P_gin = (49.23 + 14.7)/(147. + 14.7)
fs = [
  5.489214323610e-01,
  2.707334904364e-01,
  6.880998674037e-02,
  4.891148521655e-03,
  5.814329286291e-05,
  1.324513494861e-07,
  1.158848041773e-07
]
ax.semilogy(list(range(len(fs))), fs, 'o-', mfc="None", label="$\\mathsf{P_{g,in}} = %4.3f$" % P_gin)
ax.legend()
ax.grid()
ax.set_xlabel("Iteration")
ax.set_ylabel("Function norm")

fig.subplots_adjust(left=0.15, right=0.95, top=0.95)
fig.savefig(FIGURE_DIR / "convergence-nonlinear.png", transparent=True)
"""Ad hoc convergence analysis helpers for the comparison study."""
