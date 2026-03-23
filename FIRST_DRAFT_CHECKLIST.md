# FIRST_DRAFT_CHECKLIST.md

Submission target: Computational Geosciences

## Summary

Create a phased submission tracker for turning `research/papers/manuscripts/flow-cell.tex` into a paper whose primary numerical method is the 2D memo formulation from `research/papers/manuscripts/memo-new-linearization.tex`, with the production solver centered on `src/flowcell/flow_cell.py`.

## Checklist Content

- [ ] Phase 1: Manuscript restructuring.
- [ ] Move the current derivation from the main text into an appendix; keep the main model statement at the scaled-equation level used in the memo.
- [ ] Remove discussion centered on manuscript equations `(18)` and `(19)` as derivational targets; treat that material as already built into the model.
- [ ] Add a short main-text explanation of the key parameters and functions that remain visible in the scaled model.
- [ ] Move Lemma 1, its proof, and the reduction-to-1D argument to the appendix.
- [ ] Rewrite the abstract and introduction so the paper no longer sells the method primarily through 1D reduction; keep 2D applicability as the main framing.
- [ ] Replace the current Section 5 with a shorter memo-based section containing only the essentials: RT/DG spaces, nonlinear saddle formulation, admissible iterate concept, memo linearization, and practical solver algorithm.
- [ ] Move proof-heavy well-posedness details out of the main body unless a short theorem statement is needed for narrative support.

- [ ] Phase 2: Solver migration and code alignment.
- [ ] Make `FlowCell` in `src/flowcell/flow_cell.py` the primary implementation path for the submission.
- [ ] Port the memo-style iteration structure into `FlowCell`: Picard-to-Newton continuation via `theta`, outlet regularization via `nu`, and any extra safeguard only when numerically necessary.
- [ ] Keep `flow_cell_2d_petsc.py` as the reference implementation for verifying algebra, admissibility logic, and small-mesh behavior.
- [ ] Standardize the outlet-flow calculation used by solver, experiments, and manuscript so parameter fitting and reported velocities use one definition.
- [ ] Add a small benchmark task comparing robustness and runtime of the memo-reference PETSc path and the DOLFINx/multiphenicsx path; treat this as validation, not as a blocker for making `flow_cell.py` primary.

- [ ] Phase 3: Diagnostics and numerical experiments.
- [ ] Retire the old main-text emphasis on `t_1^k`, `t_2^k`, `t_3^k`, and `t_4^k`; keep them only if they remain useful as development diagnostics.
- [ ] Track memo-native diagnostics during development: residual norm, accepted step length, line-search rejections, chosen `theta/mu/nu`, admissibility margins, outlet-coupling margin, mass-balance errors, and fallback-to-full-Newton usage.
- [ ] Regenerate the convergence-study figures corresponding to current Figures 3 to 6 using the new solver path.
- [ ] Regenerate the gas-velocity figures corresponding to current Figures 7 to 10 with the new outlet-flow and velocity calculation.
- [ ] Decide whether the bottom-gas-velocity plots remain the best submission figures in 2D, or whether one of the new solver diagnostics deserves a main-text figure instead.
- [ ] Rerun the parameter-identification workflow with the new outlet calculation and record the updated optimal parameters.
- [ ] Regenerate the parameter-identification comparison figure and note any shift in fitted parameters or fit quality.

## Interfaces To Update

- [ ] `FlowCell` constructor and scripts should expose the memo iteration controls and record iteration history in a form suitable for plots and tables.
- [ ] Convergence and parameter-fit scripts should target the memo-based 2D production solver rather than the legacy 1D-centered workflow.
- [ ] Manuscript references to spaces, unknown ordering, and solver steps should match the implementation actually used for figures and fitting.

## Test Plan

- [ ] Add unit coverage for memo parameter selection and update logic, plus outlet-flow computation.
- [ ] Add cross-checks on tiny meshes between `flow_cell.py` and the memo-reference 2D PETSc solver.
- [ ] Keep or extend integration tests that require converged admissible states, finite outlet quantities, and reasonable residual reduction.
- [ ] Add regression coverage for the new convergence-study and parameter-fit entry points.
- [ ] Rebuild the manuscript with `make latex-flow-cell` after each major paper rewrite stage.

## Assumptions

- [ ] Phased tracker is preferred over a flat backlog.
- [ ] `src/flowcell/flow_cell.py` is the primary solver target; the memo-exact 2D PETSc solver remains a validation tool.
- [ ] The checklist should cover scientific merge work first, then submission polish.
- [ ] Journal-format conversion, bibliography cleanup, confidential-header removal, authors and affiliations, and reproducibility statements belong in a final submission phase after figures and solver results are stable.
- [ ] Current figure numbers are treated as placeholders for the existing manuscript numbering and may shift after restructuring.
