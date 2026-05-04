# Agent 4 Report: Experimental Calibration, Parameter Identification, Units, and Figure 10

## Files Changed By Agent 4

- `papers/flow-cell-1d/latex/flow-cell-1D.tex`
  - Updated calibration language, Figure 10 caption, objective notation, replicate handling, fitted values, bounds discussion, and limitations.
- `papers/flow-cell-1d/scripts/run_flow_cell_1d_manuscript_artifacts.sh`
  - Tightened final selected rational refit settings from `maxfev=20`, `xatol=1e-4` to `maxfev=80`, `xatol=1e-5`.
- `papers/flow-cell-1d/scripts/verify_manuscript_artifacts.py`
  - Updated inline-fit parser to recognize `\mathcal{Q}_\pi^\star`.
- `papers/flow-cell-1d/artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-results-rational-b025-relative-w10-final.csv`
- `papers/flow-cell-1d/artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-starts-rational-b025-relative-w10-final.csv`
- `papers/flow-cell-1d/artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-residuals-rational-b025-relative-w10-final.csv`
- `papers/flow-cell-1d/artifacts/simulations/flow-cell-1d/compare_to_flow_cell/results-rational-relative-w10-final.csv`
- `papers/flow-cell-1d/artifacts/figures/flow-cell-1d/parameter-identification-results-rational-relative-w10-final.png`
- `papers/flow-cell-1d/artifacts/figures/flow-cell-1d/parameter-identification-results-rational-relative-w10-final.pdf`
- `papers/flow-cell-1d/artifacts/figures/flow-cell-1d/s-out-results-rational-relative-w10-final.png`
- `papers/flow-cell-1d/artifacts/papers/flow-cell-1D.pdf`
- `tasks/todo-agent4-experiments-calibration.md`
- `reports/agent4_report.md`

The worktree also contains parallel-agent changes not owned by Agent 4, including `references.bib`, `SUBMISSION_CHECKLIST.md`, `latex/manuscript_tipm.tex`, `tasks/lessons.md`, and reports from Agents 1 and 2.

## Data And Code Paths

- Main manuscript: `papers/flow-cell-1d/latex/flow-cell-1D.tex`.
- Bibliography: `papers/flow-cell-1d/latex/references.bib`.
- Raw calibration data: `papers/flow-cell-1d/data/compare_to_flow_cell/sept3.csv`.
- Figure 10 simulation sweep: `papers/flow-cell-1d/artifacts/simulations/flow-cell-1d/compare_to_flow_cell/results-rational-relative-w10-final.csv`.
- Selected fit JSON: `papers/flow-cell-1d/artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-rational-relative-w10-final.json`.
- Fit/residual CSVs: `fit-results-rational-b025-relative-w10-final.csv`, `fit-residuals-rational-b025-relative-w10-final.csv`.
- Figure generator: `papers/flow-cell-1d/experiments/compare_to_flow_cell/compare_legacy_1d.py`.
- Refit driver: `papers/flow-cell-1d/experiments/compare_to_flow_cell/run_relative_bounded_refit.py`.
- Smooth sweep driver: `papers/flow-cell-1d/experiments/compare_to_flow_cell/run_legacy_1d.py`.
- Manuscript artifact workflow: `papers/flow-cell-1d/scripts/run_flow_cell_1d_manuscript_artifacts.sh`.

## Reproduced / Updated Values

- Final selected rational fit:
  - `K* = 0.767138834277767`
  - `Q_pi* = 0.7140738440153136`
  - gas term `0.06625158125499866`
  - water term `0.047530764884119316`
  - weighted objective `0.7100465774341059`
  - bounds: `K* in [0.4, 0.9]`, `Q_pi* in [0.7, 1.5]`
- Dimensional values at the experimental feed pressure `P_F=147 psig`:
  - `K = 48.12510767944561`
  - `Q_pi = 2.0331996160514927e-3 mol/s`
- Applying the same scale factors to the Table 1 baseline `P_F=140 psig` would give:
  - `K = 46.0417178769316`
  - `Q_pi = 1.945180127871391e-3 mol/s`
- Signed relative residuals at final fit:
  - gas: `-6.625%`, `+6.625%`, `+1.607%`
  - water: `-4.753%`, `+4.753%`, `-4.590%`

## Unit Decisions

- The raw code computes gas and water molar flow rates in mol/s.
- The old Figure 10 code had a unit inconsistency: gas values were multiplied by `60`, while water values were not.
- Corrected Figure 10:
  - x-axis is water inlet pressure `P_w` in psig, not pressure drop.
  - gas panel is plotted in `10^-4 mol/s`.
  - water panel is plotted in `mol/s`.
  - experimental gray open circles are individual triplicate measurements.
  - black circles/error bars are triplicate means +/- one sample standard deviation.
  - fitted model is an open-diamond dashed line, distinguishable in grayscale.

## Replicate Handling

- `sept3.csv` contains three replicate rows each at `P_w = 63.5`, `42`, and `21.75` psig.
- The fitter averages the first three triplicate groups and uses exactly three averaged calibration conditions.
- A fourth single row at `P_w = 6` psig is present in the raw data but is not used in the calibration.
- Figure 10 now shows both the individual replicates and mean +/- sample SD; the objective still uses the three means.

## Bounds And Sensitivity

- The original final artifact used `maxfev=20`, `xatol=1e-4` and gave `K*=0.7679166938819271`, `Q_pi*=0.7134153604470511`, objective `0.716605437567991`.
- A widened lower-bound check with `Q_pi* in [0.6, 1.5]` gave `K*=0.7671362680615019`, `Q_pi*=0.7140738564194411`, objective `0.710050011598033`.
- A tighter original-bound check with `Q_pi* in [0.7, 1.5]`, `maxfev=80`, `xatol=1e-5` gave `K*=0.767138834277767`, `Q_pi*=0.7140738440153136`, objective `0.7100465774341059`.
- Conclusion: the fitted scale is near the original lower bound but is not bound-active; widening the lower bound did not move the optimum toward the boundary.
- Fixed-fit gas-weight sensitivity at the final fit:
  - gas weight `1`: objective `0.113782346139`
  - gas weight `5`: objective `0.378788671159`
  - gas weight `10`: objective `0.710046577434`
  - This is a scoring sensitivity, not a refit or a confidence interval.

## Missing Experimental Details

The repository does not provide the following details. I inserted an author-query placeholder in Section 7 rather than inventing values:

- flow-rate measurement method and instrument accuracy,
- pressure measurement method and instrument accuracy,
- actual run temperature,
- number of repeats beyond the rows visible in `sept3.csv`,
- whether gas flow is reported on dry or humid basis,
- whether water evaporation contribution is corrected.

## Commands Run

All commands were run from `/workspace-flowcell` unless a different working directory is shown.

| Command | Status / Notes |
| --- | --- |
| `git status` | Succeeded; initial branch was dirty with inherited Agent 3 changes. |
| `ls` | Succeeded. |
| `find . -maxdepth 3 -type f \| sort \| sed -n '1,200p'` | Succeeded. |
| `git branch --show-current` | Succeeded; initially `agent/numerics-repro`. |
| `git branch --list agent/experiments-calibration` | Succeeded; no existing branch printed. |
| `sed -n '1,220p' AGENTS.md` | Succeeded. |
| `sed -n '1,220p' tasks/lessons.md` | Succeeded. |
| `git switch -c agent/experiments-calibration` | Succeeded, then later another parallel agent moved the checkout; branch was restored with `git branch -f ... && git switch ...`. |
| `find papers -maxdepth 5 -type f \| sort \| sed -n '1,260p'` | Succeeded. |
| `rg -n "parameter-identification\|results-corey\|46\\.088\|0\\.767\|0\\.713\|6\\.69\|4\\.75\|1\\.943\|lambda\|Figure 10\|fig:.*parameter\|validate\|validation\|mol/min\|mol/s\|membrane flow" .` | Succeeded; located manuscript and calibration artifacts. |
| `find . -maxdepth 5 -type f \( -name '*.tex' -o -name '*.bib' -o -name '*.py' -o -name '*.csv' -o -name 'Makefile' -o -name 'latexmkrc' \) \| sort \| sed -n '1,300p'` | Succeeded. |
| `ls tasks` | Succeeded. |
| `sed -n '1040,1215p' papers/flow-cell-1d/latex/flow-cell-1D.tex` | Succeeded. |
| `sed -n '1550,1705p' papers/flow-cell-1d/latex/flow-cell-1D.tex` | Succeeded. |
| `sed -n '1705,1785p' papers/flow-cell-1d/latex/flow-cell-1D.tex` | Succeeded. |
| `sed -n '1785,1875p' papers/flow-cell-1d/latex/flow-cell-1D.tex` | Succeeded. |
| `sed -n '1,280p' papers/flow-cell-1d/scripts/run_flow_cell_1d_manuscript_artifacts.sh` | Succeeded. |
| `sed -n '1,260p' papers/flow-cell-1d/Makefile` | Succeeded. |
| `sed -n '1,280p' papers/flow-cell-1d/experiments/compare_to_flow_cell/run_relative_bounded_refit.py` | Succeeded. |
| `sed -n '280,680p' papers/flow-cell-1d/experiments/compare_to_flow_cell/run_relative_bounded_refit.py` | Succeeded. |
| `sed -n '680,1040p' papers/flow-cell-1d/experiments/compare_to_flow_cell/run_relative_bounded_refit.py` | Succeeded. |
| `sed -n '1,320p' papers/flow-cell-1d/experiments/compare_to_flow_cell/fit_legacy_1d_results.py` | Succeeded. |
| `sed -n '1,320p' papers/flow-cell-1d/experiments/compare_to_flow_cell/compare_legacy_1d.py` | Succeeded. |
| `sed -n '1,280p' papers/flow-cell-1d/experiments/compare_to_flow_cell/run_legacy_1d.py` | Succeeded. |
| `find papers/flow-cell-1d/experiments/compare_to_flow_cell -maxdepth 2 -type f \| sort` | Succeeded. |
| `sed -n '1,220p' papers/flow-cell-1d/data/compare_to_flow_cell/sept3.csv` | Succeeded. |
| `head -n 20 .../results-rational-relative-w10-final.csv && head -n 20 .../fit-residuals-rational-b0p25-relative-w10-final.csv && cat .../fit-legacy-1d-rational-relative-w10-final.json` | Partially failed: first `head` succeeded, second path did not exist because artifact uses `b025`, not `b0p25`. |
| `find papers/flow-cell-1d/artifacts/simulations/flow-cell-1d/compare_to_flow_cell -maxdepth 1 -type f \| sort` | Succeeded. |
| `find papers/flow-cell-1d/artifacts/figures/flow-cell-1d -maxdepth 2 -type f \| sort \| sed -n '1,200p'` | Succeeded. |
| `cat .../fit-legacy-1d-rational-relative-w10-final.json` | Succeeded. |
| Python one-off to compute replicate flows and residuals from `sept3.csv` and fit CSV | Succeeded; identified triplicates and old residuals. |
| Python one-off to compute dimensional `K` and `Q_pi` at `P_F=140` and `147` psig | Succeeded. |
| `rg -n "class Parameters\|K_yy\|p_f\|pi\|l_x\|l_y\|scale" .../flow_cell.py` | Succeeded. |
| `sed -n '90,140p' .../flow_cell.py && rg -n "60\\.0175\|46\\.0884\|1\\.9434\|..." ...` | Succeeded. |
| `python3 -u experiments/compare_to_flow_cell/run_relative_bounded_refit.py --output-suffix rational-b025-relative-w10-pilow060-agent4 ... --rational-pi-bounds 0.6 1.5 ...` | Succeeded; widened-bound sensitivity artifacts written. |
| `cat .../fit-legacy-1d-rational-rational-b025-relative-w10-pilow060-agent4.json` | Succeeded. |
| `cat .../fit-residuals-rational-b025-relative-w10-pilow060-agent4.csv` | Succeeded. |
| `cat .../fit-results-rational-b025-relative-w10-pilow060-agent4.csv` | Succeeded. |
| `python3 -u experiments/compare_to_flow_cell/run_relative_bounded_refit.py --output-suffix rational-b025-relative-w10-origbound-tight-agent4 ... --maxfev-per-start 80 --x-tolerance 1e-5 ...` | Succeeded; adopted as final fit. |
| `cat .../fit-legacy-1d-rational-rational-b025-relative-w10-origbound-tight-agent4.json` | Succeeded. |
| `cat .../fit-residuals-rational-b025-relative-w10-origbound-tight-agent4.csv` | Succeeded. |
| `cp ...origbound-tight-agent4... ...relative-w10-final...` for fit CSV/JSON artifacts | Succeeded. |
| Python one-off to merge profile metadata into `fit-legacy-1d-rational-relative-w10-final.json` | Succeeded. |
| `python3 -u experiments/compare_to_flow_cell/run_legacy_1d.py --gas-mobility rational --fit-file ... --results-file ...` | Succeeded; regenerated Figure 10 smooth sweep CSV. Warning remained about unused PETSc/MUMPS option `-flow_cell_basic_mat_mumps_icntl_14`. |
| `python3 -u experiments/compare_to_flow_cell/compare_legacy_1d.py --results-file .../results-rational-relative-w10-final.csv` | Succeeded; regenerated Figure 10 PNG/PDF and saturation PNG. |
| `python3 -m py_compile experiments/compare_to_flow_cell/compare_legacy_1d.py scripts/verify_manuscript_artifacts.py experiments/compare_to_flow_cell/run_relative_bounded_refit.py experiments/compare_to_flow_cell/run_legacy_1d.py` | Succeeded. |
| `python3 scripts/verify_manuscript_artifacts.py --skip-regenerate` | Failed; correct flag is `--skip-regeneration`. |
| `python3 scripts/verify_manuscript_artifacts.py --skip-regeneration` | Failed; multiple sigma labels present and `--sigma-label` was required. |
| `python3 scripts/verify_manuscript_artifacts.py --skip-regeneration --sigma-label manuscript-kirchhoff-rational-phi010` | First run failed only PDF freshness before rebuild; second run after rebuild passed with 36 non-failing checks, 0 failures. |
| `make latex-force` from `papers/flow-cell-1d` | Succeeded; built `artifacts/papers/flow-cell-1D.pdf` (26 pages). Remaining warnings are float-placement changes and one underfull vbox. |
| `python3 scripts/verify_manuscript_artifacts.py --sigma-label manuscript-kirchhoff-rational-phi010` | Succeeded; full regeneration/pixel verification passed with 46 non-failing checks, 0 failures. |
| `git diff --stat` | Succeeded; final diff stat recorded 12 modified tracked files, 278 insertions, 225 deletions. |
| `git status` / `git status --short` | Succeeded; final branch is `agent/experiments-calibration`, with Agent 4 changes plus inherited parallel-agent modified/untracked files. |

## Build Status

- `python3 -m py_compile ...`: passed.
- `make latex-force`: passed and rebuilt `papers/flow-cell-1d/artifacts/papers/flow-cell-1D.pdf`.
- `python3 scripts/verify_manuscript_artifacts.py --sigma-label manuscript-kirchhoff-rational-phi010`: passed, including regenerated figure pixel comparisons and PDF freshness.
- Remaining LaTeX warnings: float specifier changes from `h`/`!h` to `ht`/`!ht` and one underfull vbox. No unresolved references remained after latexmk completed.

## Remaining Issues

- Section 7 contains a visible author-query placeholder for missing experimental instrumentation and basis details.
- Full refits for gas weights `1` and `5` were not run; only fixed-fit scoring sensitivity was added.
- The profile table in the appendix remains the staged profile table; the final selected fit is tighter than the staged profile row for `lambda_G,b=0.25`.
- The raw data processing assumes gas molar density at 298 K and atmospheric pressure; no dry-basis or water-vapor correction is present in code.

## Items Requiring Rob / Coauthor Decision

- Fill or remove the Section 7 author-query placeholder before submission.
- Confirm experimental flow-meter/collection method, pressure instrumentation, instrument accuracies, temperature, repeats, averaging protocol, gas dry/humid basis, and evaporation correction.
- Confirm whether to keep the final fitted values based on `P_F=147 psig` in the text, or also report the Table 1 baseline-scaled values in a footnote.
- Decide whether a full gas-weight refit for weights `1` and `5` is worth adding as supplementary material.

## AI / Tool-Use Disclosure Note

Codex was used to inspect the calibration code/data, regenerate calibration artifacts, revise manuscript wording, and run verification/build commands. The human authors should decide whether Transport in Porous Media or Springer Nature requires an AI-assisted writing or analysis disclosure for these editorial and computational-support changes.
