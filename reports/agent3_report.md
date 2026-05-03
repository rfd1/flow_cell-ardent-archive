# Agent 3 Report: Mathematical/Numerical Audit and Reproducibility

Branch: `agent/numerics-repro`

## Files Changed

- `README.md`
  - Added a 1D numerical manuscript artifact section with regeneration and verification commands.
- `papers/flow-cell-1d/artifacts/MANIFEST.md`
  - Documented `make verify-artifacts` and the new `RUN_VGM_TAIL` partial-rerun control.
- `papers/flow-cell-1d/artifacts/papers/flow-cell-1D.pdf`
  - Rebuilt from the edited TeX.
- `papers/flow-cell-1d/latex/flow-cell-1D.tex`
  - Corrected stale `d=2` and `d=3` convergence-rate prose to match current fit diagnostics.
  - Scoped singular-value "certify" language to recorded finite-dimensional assembled matrices and floating-point checks.
  - Clarified Lemma 1 regularity across the source jump at `Y=\varphi`.
  - Added the outlet-flow sign convention and auxiliary trace-variable explanation.
  - Renamed the `L^2` projection from `\Pi_d` to `\mathcal{P}_d`.
  - Renamed the dimensional membrane-flow scale from overloaded `\Pi` to `\mathcal{Q}_0`.
  - Softened the mass-conservation wording to discrete weak conservation plus built-in flux continuity.
- `papers/flow-cell-1d/scripts/run_flow_cell_1d_manuscript_artifacts.sh`
  - Added a manuscript-facing VGM-tail staged diagnostic regeneration step for Appendix A/Table 4.
- `papers/flow-cell-1d/scripts/verify_manuscript_artifacts.py`
  - Added checks for Appendix A rational gas-profile and VGM-tail tables.
  - Added convergence smoke checks for finite saturation range, same-sign outlet flows, and positive sigma-min summaries.
  - Updated inline fit parsing for `\mathcal{Q}_0^\star`.
- `papers/flow-cell-1d/tests/unit/test_verify_manuscript_artifacts.py`
  - Added coverage for the new table checks and convergence smoke checks.
- `tasks/todo-agent3-numerics-repro.md`
  - Created the task plan and command log scaffold. This file appears ignored by git.
- `reports/agent3_report.md`
  - This report.

Pre-existing and not edited by me: `tasks/lessons.md` was already modified at session start.

## Artifact Map and Regeneration Commands

Canonical manuscript source:

- TeX: `papers/flow-cell-1d/latex/flow-cell-1D.tex`
- BibTeX: `papers/flow-cell-1d/latex/references.bib`
- PDF: `papers/flow-cell-1d/artifacts/papers/flow-cell-1D.pdf`

Primary regeneration workflow:

```bash
cd papers/flow-cell-1d
FORCE=1 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
make verify-artifacts
make latex
```

Mapped numerical artifacts:

| Artifact | Source data/code | Regeneration path |
| --- | --- | --- |
| Figures 2--5, convergence for `d=1..4` | `artifacts/simulations/flow-cell-1d/output-flowcell-...lambda-g-b=0.25.csv`, `scripts/run_flow_cell_1d_convergence.py`, `scripts/plot_flowcell_1d.py` | Full manuscript script, or direct `plot_flowcell_1d.py` after CSVs exist. |
| Figures 6--9, inlet nitrogen-flux diagnostics | Same convergence CSVs, `E_Ugbot` column, `plot_flowcell_1d.py::plot_bottom_velocity` | Full manuscript script. |
| Table 1 | TeX table checked against `flowcell_1d.flow_cell.Parameters`, `VGM_Expressions`, and units helpers | `make verify-artifacts`. |
| Table 2 / `tab:sigma-min` | `sigma-min-summary-flowcell-phi=0.10-N={2,8}-label=manuscript-kirchhoff-rational-phi010.csv` plus trace CSVs | Full manuscript script with `sigma_min_diagnostics=True`; verifier parses table and compares CSVs. |
| Appendix A rational gas-profile table | `compare_to_flow_cell/fit-profile-rational-lambda-g-b-relative-w10-final.csv` | `run_rational_b_sweep.py` plus `run_relative_bounded_refit.py` in full manuscript script. |
| Appendix A VGM-tail table | `output-flowcell-phi=0.10-k=1-unstructured-rmax=6-gas=vgm-tail.csv` | Newly added `RUN_VGM_TAIL=1` step in full manuscript script. |
| Convergence slopes/R2 | `*-fit-diagnostics.csv` written by `plot_flowcell_1d.py` | Full verifier regenerates plot-only figures and fit diagnostics in a temp directory. |
| Smallest singular values | Sigma summary and trace CSVs; `flowcell_1d.linear_algebra.compute_sigma_min` | Full convergence generation or existing CSV verification. |

## Numerical Values Verified

- `make verify-artifacts` passed 46 checks, including exact regenerated-pixel comparisons for Figures 2--9 and the parameter-identification figure.
- Sigma table: 25 rows matched source CSVs.
- Sigma exponents recomputed from source summaries:
  - `p_1=1.931`, `p_2=1.829`, `p_3=1.639`, `p_4=1.730`.
  - Minimum recorded `sigma_min` in rational summaries: `5.36997e-11`.
- Convergence smoke:
  - Saturation range across rational manuscript convergence CSVs: `[0.968641, 1]`.
  - Minimum `ug_out * ul_out`: `1.90714`.
- Figure file dimensions:
  - Convergence figures: `1650x1650` PNG, RGBA.
  - Bottom-flux figures: `1500x1500` PNG, RGBA.

Substantive manuscript claim changes:

- `d=2` slopes now match fit diagnostics:
  - `P=1.48`, `Pi=1.49`, `V_P=1.39`, `V_Pi=1.29`, `N^N=1.91`, `N^W=1.10`, `N^N(0)=1.92`, `dN^W=-0.99`.
- `d=3` slopes now match fit diagnostics:
  - `P=1.09`, `Pi=1.08`, `V_P=1.13`, `V_Pi=1.03`, `N^N=2.46`, `N^W=1.20`, `dN^N=1.18`, `dN^W=-1.04`, `N^N(0)=2.70`.
- "Certify" language now refers to the finite-dimensional assembled matrix diagnostics, not a continuous well-posedness proof.

## Commands Run

Setup/orientation:

| Command | Status | Notes |
| --- | --- | --- |
| `git status` | success | Started on `main`; existing modified `tasks/lessons.md`; many untracked artifacts. |
| `ls` | success | Repository map observed. |
| `find . -maxdepth 3 -type f \| sort \| sed -n '1,200p'` | success | Initial file inventory. |
| `sed -n '1,240p' AGENTS.md` | success | Reviewed project instructions. |
| `sed -n '1,240p' tasks/lessons.md` | success | Reviewed existing lessons. |
| `git branch --list agent/numerics-repro` | success | Branch absent. |
| `git switch -c agent/numerics-repro` | success | Created Agent 3 branch. |

Exploration and mapping:

| Command | Status | Notes |
| --- | --- | --- |
| `rg --files ... tex/bib/pdf` | success | Located canonical TeX/Bib/PDF. |
| `rg --files ... README/Makefile/scripts/tests/src` | success | Located scripts and tests. |
| `rg --files papers/flow-cell-1d artifacts scripts src tests research tools docs \| sort \| sed -n '1,260p'` | success | Large artifact/script inventory. |
| `sed -n ... Makefile/README/script/test/TeX chunks` | success | Multiple read-only inspections of build, verifier, convergence, plotting, and manuscript sections. |
| `rg -n ... flow-cell-1D.tex` | success | Located mathematical/singular-value/notation claims. |
| `FLOWCELL_1D_DRY_RUN=1 papers/flow-cell-1d/scripts/run_flow_cell_1d_suite.sh` | success | Confirmed legacy broad suite commands. |
| `find papers/flow-cell-1d/artifacts/...` | success | Listed committed and untracked artifacts. |
| `git ls-files papers/flow-cell-1d/artifacts/...` | success | Identified tracked manuscript artifacts. |
| `git diff -- tasks/lessons.md` | success | Confirmed `tasks/lessons.md` change was pre-existing. |

Verification/numerical checks:

| Command | Status | Notes |
| --- | --- | --- |
| `make -C papers/flow-cell-1d verify-artifacts` | success | Before edits: 43 non-failing checks, 0 failures. |
| Python fit/sigma summary script | success | Recomputed slopes/R2 and sigma exponents from CSVs; found stale `d=2`/`d=3` prose. |
| `file ...png` | failed | `file` command not installed. Replaced with PIL dimension check. |
| Python PIL image-dimension check | success | Confirmed numerical PNG dimensions. |
| Python convergence/sigma smoke from CSVs | success | Saturation finite/in range, outlet flows same sign, sigma positive. |
| `pytest -q papers/flow-cell-1d/tests/unit/test_verify_manuscript_artifacts.py` | success | 7 passed. |
| `pytest -q papers/flow-cell-1d/tests/unit/test_sigma_min.py` | success | 3 passed. |
| `pytest -p no:cacheprovider -q papers/flow-cell-1d/tests/integration/test_flow_cell_petsc.py::test_snes_solves_small_problem` | success | 1 passed in 4.74s. |
| `pytest -q papers/flow-cell-1d/tests/unit` | success | 89 passed, 32 warnings. |
| `git diff --check` | failed then success | First found one trailing whitespace in TeX; fixed; second run passed. |
| `make -C papers/flow-cell-1d latex` | success | PDF rebuilt; remaining warnings are float-placement changes and underfull vboxes. |
| `make -C papers/flow-cell-1d verify-artifacts` | success | After edits: 46 non-failing checks, 0 failures. |

Other commands:

- `mkdir -p reports` succeeded.
- Several `git diff --name-only`, `git diff --stat`, and `git status --short` commands succeeded for final reporting.

## Build Status

Build command:

```bash
make -C papers/flow-cell-1d latex
```

Status: success. Output PDF:

- `papers/flow-cell-1d/artifacts/papers/flow-cell-1D.pdf`

Remaining LaTeX warnings:

- Float specifier changes such as `h` to `ht` and `!h` to `!ht`.
- Underfull `\vbox` warnings on pages with floats.

No LaTeX errors remained.

## Remaining Issues

- I did not run `FORCE=1 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh`; that would rerun the full solving/fit workflow. Instead, I verified from committed CSVs, regenerated plot-only figures in temp space, and ran one real coarse PETSc solve smoke.
- The full manuscript still uses `unsrt` numeric bibliography style; author-year and reference alphabetization are outside Agent 3 scope.
- The current main text still carries many convergence figures/tables. For submission, I recommend moving the full diagnostic ladder to Supplementary Information.
- The parameter-identification figure is outside Agent 3 scope and is only `500x500` PNG; Agent 4 should assess whether to regenerate at higher DPI/final size.

## Proposed Main Text / SI Split

Recommended lean main-text version:

- Keep one compact convergence summary table in the main text with selected slopes for outlet-relevant observables: `P`, `Pi`, `N^N`, `N^W`, `N^N(0)`, and the sigma-min range.
- Keep one representative convergence figure, preferably `d=1` or a composite summarizing `d=1..4` outlet observables.
- State: outlet-relevant observables show stable low-order decay; `d=3/4` slopes are transition diagnostics, not clean asymptotic rates.

Move to Supplementary Information:

- Full Figures 2--9.
- Full sigma-min Table 2.
- Appendix A gas-mobility diagnostics.
- Appendix B proof-heavy material if Agents 1/2 agree.

I did not create SI files because this affects manuscript organization across multiple agents and would likely create integration conflicts.

## Items Requiring Rob/Coauthor Decision

- Confirm the new `\mathcal{Q}_0` notation for the dimensional membrane-flow scale and its fitted scale factor.
- Decide whether the full convergence ladders should remain in the manuscript or move to SI.
- Decide whether to regenerate the parameter-identification figure at higher resolution.
- Decide whether to include an AI/tool-use disclosure. Possible note for authors to adapt: "The authors used AI-assisted tools to help audit reproducibility artifacts and edit manuscript text; all scientific content, numerical results, and final text were reviewed by the authors."

## AI/Tool-Use Disclosure Note

No disclosure was inserted into the manuscript. The human authors should check Transport in Porous Media / Springer Nature policy and decide whether a disclosure is required.
