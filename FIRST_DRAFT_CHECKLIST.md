# FIRST_DRAFT_CHECKLIST.md

Submission target: Computational Geosciences

## Summary

Create a phased submission tracker for turning `research/papers/manuscripts/flow-cell.tex` into a paper whose primary numerical method is the 2D memo formulation from `research/papers/manuscripts/memo-new-linearization.tex`, with the production solver centered on `src/flowcell/memo_flow_cell.py`.

## Checklist Content

- [x] Phase 1: Manuscript restructuring.
- [x] Move the current derivation from the main text into an appendix; keep the main model statement at the scaled-equation level used in the memo.
- [x] Remove discussion centered on manuscript equations `(18)` and `(19)` as derivational targets; treat that material as already built into the model.
- [x] Add a short main-text explanation of the key parameters and functions that remain visible in the scaled model.
- [x] Move Lemma 1, its proof, and the reduction-to-1D argument to the appendix.
- [x] Rewrite the abstract and introduction so the paper no longer sells the method primarily through 1D reduction; keep 2D applicability as the main framing.
- [x] Replace the current Section 5 with a shorter memo-based section containing only the essentials: RT/DG spaces, nonlinear saddle formulation, admissible iterate concept, memo linearization, and practical solver algorithm.
- [x] Move proof-heavy well-posedness details out of the main body unless a short theorem statement is needed for narrative support.

- [x] Phase 2: Solver migration and code alignment.
- [x] Make `MemoFlowCell` in `src/flowcell/memo_flow_cell.py` the primary documented implementation path for the submission.
- [x] Route the active public API through the memo-style iteration structure (`theta`, `mu`, `nu`) and keep the implementation focused on the memo algorithm rather than the older solver variants.
- [x] Keep `flow_cell_2d_petsc.py` as the internal reference implementation for verifying algebra, admissibility logic, and small-mesh behavior.
- [x] Standardize the outlet-flow calculation used by solver, experiments, and manuscript-facing scripts so parameter fitting and reported velocities use one definition.
- [x] Keep parity tests plus the reduced memo-backend benchmark; do not add a separate public-API-versus-reference benchmark for the submission path.
- [x] Align the manuscript solver narrative with the active production scripts used for convergence and parameter fitting, including the theory-guided adaptive rule for `\theta^n`, `\nu_h^n`, and optional `\mu_h^n`.
- [x] Decide explicitly to document and run the adaptive-control workflow for the submission path, and keep the manuscript, scripts, and checklist aligned with that choice.
- [x] Clean up notation in the practical solver discussion so scalar solver controls and iterate-dependent symbols such as `\mu_h^n` and `\nu_h^n` are documented as algorithmic controls rather than implicit constitutive data.

- [ ] Phase 3: Diagnostics and numerical experiments.
- [x] Retire the old main-text emphasis on `t_1^k`, `t_2^k`, `t_3^k`, and `t_4^k`; keep them only if they remain useful as development diagnostics.
- [x] Track memo-native diagnostics during development: residual norm, accepted step length, line-search rejections, chosen `theta/mu/nu`, admissibility margins, outlet-coupling margin, mass-balance errors, and fallback-to-full-Newton usage.
- [ ] Regenerate the convergence-study figures corresponding to current Figures 3 to 6 using the new solver path.
- [ ] Regenerate the gas-velocity figures corresponding to current Figures 7 to 10 with the new outlet-flow and velocity calculation.
- [ ] Decide whether the bottom-gas-velocity plots remain the best submission figures in 2D, or whether one of the new solver diagnostics deserves a main-text figure instead.
- [ ] Rerun the parameter-identification workflow with the new outlet calculation and record the updated optimal parameters.
- [ ] Regenerate the parameter-identification comparison figure and note any shift in fitted parameters or fit quality.

## Interfaces To Update

- [x] `MemoFlowCell` and its scripts should expose the memo iteration controls and record iteration history in a form suitable for plots and tables.
- [x] Convergence and parameter-fit scripts should target the memo-based 2D production solver rather than the legacy 1D-centered workflow.
- [x] Manuscript references to spaces, unknown ordering, solver steps, and control updates should match the implementation actually used for figures and fitting.

## Test Plan

- [x] Add unit coverage for memo parameter selection and update logic, plus outlet-flow computation.
- [x] Add cross-checks on tiny meshes between `MemoFlowCell` and the memo-reference 2D PETSc solver.
- [x] Keep or extend integration tests that require converged admissible states, finite outlet quantities, and reasonable residual reduction.
- [x] Add regression coverage for the convergence-study entry point.
- [ ] Add regression coverage for the parameter-fit entry point.
- [x] Rebuild the manuscript with `make latex-flow-cell` after each major paper rewrite stage.

## Assumptions

- [ ] Phased tracker is preferred over a flat backlog.
- [x] `src/flowcell/memo_flow_cell.py` is the primary public solver target; `flow_cell_2d_petsc.py` remains an internal validation tool.
- [ ] The checklist should cover scientific merge work first, then submission polish.
- [ ] Journal-format conversion, bibliography cleanup, confidential-header removal, authors and affiliations, and reproducibility statements belong in a final submission phase after figures and solver results are stable.
- [ ] Current figure numbers are treated as placeholders for the existing manuscript numbering and may shift after restructuring.
