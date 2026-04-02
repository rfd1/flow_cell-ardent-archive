# FIRST_DRAFT_CHECKLIST.md

Submission target: Computational Geosciences

## Summary

Create a phased submission tracker for turning `research/papers/manuscripts/flow-cell.tex` into a paper whose primary numerical method is the 2D memo formulation from `research/papers/manuscripts/memo-new-linearization.tex`, with the production solver centered on `src/flowcell/memo_flow_cell.py`. The submission should treat numerical validation and local nonlinear solver theory as separate tracks: 2D manufactured validation is the primary convergence story, while the solver theory should emphasize exact-Newton descent, admissible damping, and a local Newton/Kantorovich result. The current mesh-uniform well-posedness theorem remains useful as a conditional sufficient regime for the regularized frozen subproblem, not as the main explanation of the active computed states.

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
- [x] Revise the manuscript solver narrative, diagnostics table, and surrounding prose so the checked-in unstructured study is described as a full-Newton-first workflow with optional memo fallback, not as an exact-Jacobian fallback regime.

- [ ] Phase 3: Numerical validation and evidence. See [Regularization Plan: Stage 0](REGULARIZATION_EXPERIMENT_PLAN.md#stage-0-lock-the-baseline-and-outputs), [Performance And Scaling Track](REGULARIZATION_EXPERIMENT_PLAN.md#performance-and-scaling-track), [Stage 1](REGULARIZATION_EXPERIMENT_PLAN.md#stage-1-compare-existing-controls-before-adding-tau), and [Manuscript Selection Rule](REGULARIZATION_EXPERIMENT_PLAN.md#manuscript-selection-rule).
- [x] Retire the old main-text emphasis on `t_1^k`, `t_2^k`, `t_3^k`, and `t_4^k`; keep them only if they remain useful as development diagnostics.
- [x] Track memo-native diagnostics during development: residual norm, accepted step length, line-search rejections, chosen `theta/mu/nu`, admissibility margins, outlet-coupling margin, mass-balance errors, and fallback-to-full-Newton usage.
- [x] Rewrite the abstract, introduction, numerical-experiments overview, and parameter-identification transition so the paper no longer relies on near-optimal full nonlinear refinement claims as the main accuracy story.
- [x] Replace the main manuscript convergence story with the 2D manufactured frozen-linearization benchmark on the memo discretization.
- [x] Defer the reduced smooth nonlinear manufactured benchmark from the current manuscript scope; keep the frozen manufactured discretization benchmark as the primary validation story.
- [x] If the reduced nonlinear manufactured benchmark is revisited later, frame it explicitly as validation of the exact residual/Jacobian/backtracking path under smooth admissible data rather than as production-constitutive convergence evidence.
- [ ] Decide which full nonlinear refinement plots, if any, remain in the paper after the manufactured-validation reframe. See [Regularization Plan: Stage 1](REGULARIZATION_EXPERIMENT_PLAN.md#stage-1-compare-existing-controls-before-adding-tau) and [Manuscript Selection Rule](REGULARIZATION_EXPERIMENT_PLAN.md#manuscript-selection-rule).
- [ ] If any full nonlinear refinement plots remain, relabel them as mesh-sensitivity or empirical consistency checks rather than asymptotic-rate evidence. See [Regularization Plan: Manuscript Selection Rule](REGULARIZATION_EXPERIMENT_PLAN.md#manuscript-selection-rule).
- [x] Regenerate only the figure set that matches the chosen validation story, rather than automatically carrying forward the full nonlinear refinement panels.
- [x] Build the manuscript-facing manufactured-benchmark plotting path rather than relying only on the legacy proxy-reference full nonlinear convergence plot builder.
- [x] Decide whether the retained main-text figures should emphasize manufactured validation, solver diagnostics, or a reduced nonlinear mesh-sensitivity panel instead of the current bottom-gas-velocity emphasis.
- [x] Refresh convergence-section prose, captions, and cited refinement windows so the manuscript only refers to ranges and artifacts that match the checked-in active outputs.
- [ ] Promote a supported preconditioned iterative backend for live memo solves before using large regularization-study runs as manuscript evidence. See [Regularization Plan: Performance And Scaling Track](REGULARIZATION_EXPERIMENT_PLAN.md#performance-and-scaling-track).
- [ ] Record backend, preconditioner, wall-clock, and memory diagnostics alongside the regularization-policy outputs used in the comparison study. See [Regularization Plan: Performance And Scaling Track](REGULARIZATION_EXPERIMENT_PLAN.md#performance-and-scaling-track).
- [ ] Decide explicitly whether the manuscript-facing sweep can remain single-rank with better preconditioning or whether a separate distributed-memory scaling task is required. See [Regularization Plan: Performance And Scaling Track](REGULARIZATION_EXPERIMENT_PLAN.md#performance-and-scaling-track).

- [ ] Phase 4: Local nonlinear solver theory. See [Regularization Plan: Stage 1](REGULARIZATION_EXPERIMENT_PLAN.md#stage-1-compare-existing-controls-before-adding-tau), [Stage 2](REGULARIZATION_EXPERIMENT_PLAN.md#stage-2-add-tau-only-if-existing-controls-fail), and [Manuscript Selection Rule](REGULARIZATION_EXPERIMENT_PLAN.md#manuscript-selection-rule).
- [ ] Keep the current mesh-uniform well-posedness theorem as a conditional sufficient regime for the regularized frozen mixed Newton subproblem, not as the headline explanation of active computed states. See [Regularization Plan: Manuscript Selection Rule](REGULARIZATION_EXPERIMENT_PLAN.md#manuscript-selection-rule).
- [ ] If the current Brezzi-style theorem is sharpened rather than retargeted, replace global `L^\infty` worst-case coupling bounds by cellwise or weighted bounds.
- [ ] If the current Brezzi-style theorem is sharpened rather than retargeted, use coefficient-dependent norms centered on the current iterate instead of fixed diagonal margins.
- [ ] If the current Brezzi-style theorem is sharpened rather than retargeted, aim for an a posteriori Jacobian nonsingularity criterion on the assembled discrete matrix rather than global `\gamma > B` inequalities.
- [ ] Revise the manuscript framing so it no longer implies that the mesh-uniform small-coupling theorem explains the checked-in active flow-cell runs. See [Regularization Plan: Manuscript Selection Rule](REGULARIZATION_EXPERIMENT_PLAN.md#manuscript-selection-rule).
- [ ] Integrate the exact full-Newton descent and admissible backtracking results into the main solver-theory narrative. See [Regularization Plan: Stage 1](REGULARIZATION_EXPERIMENT_PLAN.md#stage-1-compare-existing-controls-before-adding-tau) and [Manuscript Selection Rule](REGULARIZATION_EXPERIMENT_PLAN.md#manuscript-selection-rule).
- [ ] Develop and integrate a local Newton/Kantorovich theorem as the main useful nonlinear solver theorem for the submission path.
- [ ] Align theorem statements, remarks, and surrounding prose so the paper clearly separates frozen-subproblem well-posedness from nonlinear iteration convergence claims. See [Regularization Plan: Manuscript Selection Rule](REGULARIZATION_EXPERIMENT_PLAN.md#manuscript-selection-rule).
- [ ] Rewrite the memo note roadmap and introduction so the local solver-theory track is no longer presented as subordinate to a headline mesh-uniform frozen-subproblem theorem. See [Regularization Plan: Manuscript Selection Rule](REGULARIZATION_EXPERIMENT_PLAN.md#manuscript-selection-rule).

- [ ] Phase 5: Parameter identification and experiment comparison.
- [ ] Rerun the parameter-identification workflow with the new outlet calculation and record the updated optimal parameters.
- [ ] Regenerate the parameter-identification comparison figure and note any shift in fitted parameters or fit quality.

## Interfaces To Update

- [x] `MemoFlowCell` and its scripts should expose the memo iteration controls and record iteration history in a form suitable for plots and tables.
- [x] Convergence and parameter-fit scripts should target the memo-based 2D production solver rather than the legacy 1D-centered workflow.
- [x] Manuscript front matter, experiment-overview text, and the bridge into parameter identification should match the manufactured-validation plus local-theory split.
- [x] The manuscript and figure workflow should distinguish manufactured 2D validation from optional full nonlinear mesh-sensitivity plots.
- [x] The figure pipeline should include manufactured-benchmark outputs rather than only the proxy-reference nonlinear convergence plots.
- [ ] Solver-facing scripts and public memo entry points should expose the chosen linear backend and preconditioner configuration for manuscript-facing runs. See [Regularization Plan: Performance And Scaling Track](REGULARIZATION_EXPERIMENT_PLAN.md#performance-and-scaling-track).
- [ ] Manuscript references to theorem scope should distinguish conditional frozen-subproblem well-posedness from local nonlinear solver convergence theory. See [Regularization Plan: Manuscript Selection Rule](REGULARIZATION_EXPERIMENT_PLAN.md#manuscript-selection-rule).
- [x] Manuscript references to spaces, unknown ordering, solver steps, and control updates should match the implementation actually used for figures and fitting.
- [x] Solver notes retained in `research/papers/manuscripts/` should either match the active memo solver story or be clearly marked as archival.

## Test Plan

- [x] Add unit coverage for memo parameter selection and update logic, plus outlet-flow computation.
- [x] Add cross-checks on tiny meshes between `MemoFlowCell` and the memo-reference 2D PETSc solver.
- [x] Keep the manufactured frozen-linearization benchmark under regression coverage and use it as the primary numerical validation gate for discretization claims.
- [x] Keep the reduced smooth nonlinear manufactured benchmark parked as deferred solver-path validation rather than promoting it to a current regression gate.
- [x] Keep or extend integration tests that require converged admissible states, finite outlet quantities, and reasonable residual reduction.
- [x] Add regression coverage for the convergence-study entry point.
- [ ] Add regression coverage for the parameter-fit entry point. See [Regularization Plan: Stage 0](REGULARIZATION_EXPERIMENT_PLAN.md#stage-0-lock-the-baseline-and-outputs) and [Deliverables](REGULARIZATION_EXPERIMENT_PLAN.md#deliverables).
- [ ] Add integration coverage for the supported live iterative backend and its reported preconditioner diagnostics before using it for the main experiment sweep. See [Regularization Plan: Performance And Scaling Track](REGULARIZATION_EXPERIMENT_PLAN.md#performance-and-scaling-track).
- [ ] Add a reproducible backend benchmark or smoke gate that tracks time and memory for the manuscript-facing solver configurations. See [Regularization Plan: Performance And Scaling Track](REGULARIZATION_EXPERIMENT_PLAN.md#performance-and-scaling-track).
- [x] Rebuild the manuscript with `make latex-flow-cell` after each major paper rewrite stage.

## Assumptions

- [ ] Phased tracker is preferred over a flat backlog.
- [x] `src/flowcell/memo_flow_cell.py` is the primary public solver target; `flow_cell_2d_petsc.py` remains an internal validation tool.
- [ ] The checklist should cover scientific merge work first, then submission polish.
- [ ] Journal-format conversion, bibliography cleanup, confidential-header removal, authors and affiliations, and reproducibility statements belong in a final submission phase after figures and solver results are stable.
- [ ] Current figure numbers are treated as placeholders for the existing manuscript numbering and may shift after restructuring.
