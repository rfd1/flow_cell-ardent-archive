# FIRST_DRAFT_CHECKLIST.md

Submission target: Computational Geosciences

## Summary

Create a phased submission tracker for turning
`research/papers/manuscripts/flow-cell.tex` into a paper whose primary
numerical method is the 2D memo formulation from
`research/papers/manuscripts/memo-new-linearization.tex`, with the production
solver centered on `src/flowcell/memo_flow_cell.py`. The submission should
present two complementary theory layers: (1) linearized well-posedness of the
frozen Newton subproblem under checkable margin hypotheses, and (2) local
nonlinear convergence via a Newton–Kantorovich or contraction argument whose
quantities (inverse-Jacobian bound from layer 1, Jacobian Lipschitz constant L,
NK discriminant h₀ = β·γ ≤ ½ where β = ‖J⁻¹F(x₀)‖ and γ = L·‖J⁻¹‖) are
verifiable against per-iterate solver diagnostics. The solver theory should
emphasize exact-Newton descent, admissible damping, and a local NK result.
The proof assumptions should be strict enough that the numerical simulations
can verify them, and the regularization parameters should be chosen to make
both theory layers cleanly
satisfied rather than to minimize the regularization.

## Decision Log

- [x] Keep the phased checklist structure rather than collapsing to a flat
  backlog.
- [x] Optimize this tracker for submission readiness rather than a general
  engineering roadmap.
- [x] Treat the performance gate in
  `REGULARIZATION_EXPERIMENT_PLAN.md` as a hard prerequisite before
  physical-study policy comparisons count as decisive manuscript evidence for
  manuscript-scale windows and final policy selection; smaller runs may still
  contribute supporting diagnostics.
- [x] Drop full nonlinear refinement plots by default; only reintroduce one
  reduced panel if Gate 3 in `REGULARIZATION_EXPERIMENT_PLAN.md` shows unique
  manuscript value.
- [x] Do not plan `tau` implementation work unless Gate 4 in
  `REGULARIZATION_EXPERIMENT_PLAN.md` produces a named trigger that simpler
  controls cannot satisfy.

## Checklist Content

- [x] Phase 1: Manuscript restructuring.
- [x] Move the current derivation from the main text into an appendix; keep the
  main model statement at the scaled-equation level used in the memo.
- [x] Remove discussion centered on manuscript equations `(18)` and `(19)` as
  derivational targets; treat that material as already built into the model.
- [x] Add a short main-text explanation of the key parameters and functions that
  remain visible in the scaled model.
- [x] Move Lemma 1, its proof, and the reduction-to-1D argument to the
  appendix.
- [x] Rewrite the abstract and introduction so the paper no longer sells the
  method primarily through 1D reduction; keep 2D applicability as the main
  framing.
- [x] Replace the current Section 5 with a shorter memo-based section containing
  only the essentials: RT/DG spaces, nonlinear saddle formulation, admissible
  iterate concept, memo linearization, and practical solver algorithm.
- [x] Move proof-heavy well-posedness details out of the main body unless a
  short theorem statement is needed for narrative support.

- [x] Phase 2: Solver migration and code alignment.
- [x] Make `MemoFlowCell` in `src/flowcell/memo_flow_cell.py` the primary
  documented implementation path for the submission.
- [x] Route the active public API through the memo-style iteration structure
  (`theta`, `mu`, `nu`) and keep the implementation focused on the memo
  algorithm rather than the older solver variants.
- [x] Keep `flow_cell_2d_petsc.py` as the internal reference implementation for
  verifying algebra, admissibility logic, and small-mesh behavior.
- [x] Standardize the outlet-flow calculation used by solver, experiments, and
  manuscript-facing scripts so parameter fitting and reported velocities use one
  definition.
- [x] Keep parity tests plus the reduced memo-backend benchmark; do not add a
  separate public-API-versus-reference benchmark for the submission path.
- [x] Align the manuscript solver narrative with the active production scripts
  used for convergence and parameter fitting, including the theory-guided
  adaptive rule for `\theta^n`, `\nu_h^n`, and optional `\mu_h^n`.
- [x] Decide explicitly to document and run the adaptive-control workflow for
  the submission path, and keep the manuscript, scripts, and checklist aligned
  with that choice.
- [x] Clean up notation in the practical solver discussion so scalar solver
  controls and iterate-dependent symbols such as `\mu_h^n` and `\nu_h^n` are
  documented as algorithmic controls rather than implicit constitutive data.
- [x] Revise the manuscript solver narrative, diagnostics table, and surrounding
  prose so the checked-in unstructured study is described as a full-Newton-first
  workflow with optional memo fallback, not as an exact-Jacobian fallback
  regime.
- [x] Narrow the iterative-solver prose so the manuscript matches the checked-in
  submission path today: sparse or dense direct solves are the current default,
  while the fieldsplit-GMRES route is described as performance-track work until
  the regularization performance gate closes.
- [x] Flip the default implementation backend to `multiphenicsx`; direct-solve
  (dense and sparse) parity is green for `d=0` and `d=1`. The float64 CI gate
  and spike-workflow gate in `MEMO_MULTIPHENICS_PRIMARY_SOLVER_CHECKLIST.md`
  are now closed (run 23928822288, 2026-04-03). Both Gate-2 infrastructure
  prerequisites are satisfied.

- [ ] Phase 3: Numerical validation and evidence. Follow Gate 1, then Gate 2,
  then Gate 3, and only then the manuscript selection rule from
  `REGULARIZATION_EXPERIMENT_PLAN.md`. The float64 CI gate and spike-workflow
  gate in `MEMO_MULTIPHENICS_PRIMARY_SOLVER_CHECKLIST.md` are now closed
  (run 23928822288, 2026-04-03); Gate 2 entry conditions are satisfied.
- [x] Retire the old main-text emphasis on `t_1^k`, `t_2^k`, `t_3^k`, and
  `t_4^k`; keep them only if they remain useful as development diagnostics.
- [x] Track memo-native diagnostics during development: residual norm, accepted
  step length, line-search rejections, chosen `theta/mu/nu`, admissibility
  margins, outlet-coupling margin, mass-balance errors, and
  fallback-to-full-Newton usage.
- [x] Rewrite the abstract, introduction, numerical-experiments overview, and
  parameter-identification transition so the paper no longer relies on
  near-optimal full nonlinear refinement claims as the main accuracy story.
- [x] Replace the main manuscript convergence story with the 2D manufactured
  frozen-linearization benchmark on the memo discretization.
- [x] Defer the reduced smooth nonlinear manufactured benchmark from the current
  main-text manuscript scope; keep the frozen manufactured discretization
  benchmark as the primary validation story, while allowing a tiny
  appendix-level nonlinear case if a direct solver-path check becomes useful.
- [x] If the reduced nonlinear manufactured benchmark is revisited later, frame
  it explicitly as validation of the exact residual, Jacobian, and
  backtracking path under smooth admissible data rather than as
  production-constitutive convergence evidence.
- [x] Regenerate only the figure set that matches the chosen validation story,
  rather than automatically carrying forward the full nonlinear refinement
  panels.
- [x] Build the manuscript-facing manufactured-benchmark plotting path rather
  than relying only on the legacy proxy-reference full nonlinear convergence
  plot builder.
- [x] Decide whether the retained main-text figures should emphasize
  manufactured validation, solver diagnostics, or a reduced nonlinear
  mesh-sensitivity panel instead of the current bottom-gas-velocity emphasis.
- [x] Refresh convergence-section prose, captions, and cited refinement windows
  so the manuscript only refers to ranges and artifacts that match the checked-in
  active outputs.
- [x] Lock baseline policy naming and policy-specific artifacts across the
  manufactured and physical-study workflows; done when each compared policy
  writes traceable diagnostics, iteration-history, and field-error CSVs without
  overwrite. See Gate 1 in `REGULARIZATION_EXPERIMENT_PLAN.md` and
  `GATE1_ARTIFACT_MANIFEST.md`.
- [x] Surface supported backend and preconditioner inputs on the
  manuscript-facing physical-study workflow and public memo entry points; done
  when runs can be reproduced from documented backend and preconditioner
  settings instead of hidden runtime state. See Gate 2 in
  `REGULARIZATION_EXPERIMENT_PLAN.md` and `GATE2_ARTIFACT_MANIFEST.md`.
- [x] Record the common Gate-2 and Gate-3 scorecard fields for both
  manufactured and physical-study runs; done when outputs include policy name,
  requested and applied controls, backend, factor solver or preconditioner
  profile, Krylov reason and iterations when applicable, retry usage,
  wall-clock, and memory proxy. See Gate 2 in
  `REGULARIZATION_EXPERIMENT_PLAN.md` and `GATE2_ARTIFACT_MANIFEST.md`.
- [ ] Produce the Gate-3 policy-comparison table for the manuscript-facing
  studies; done when one table summarizes convergence, accepted nonlinear
  iterations, line-search rejections, residuals, fallback usage, cost and
  memory, and manufactured and physical acceptance checks for each policy. See
  Gate 3 in `REGULARIZATION_EXPERIMENT_PLAN.md`.
- [ ] Record the post-Gate-3b follow-up decision; done when the repo carries a
  versioned note that states the dual-track response to the manufactured dense
  results: sharpen the theorem hypotheses toward a local or a posteriori route,
  and pivot back to the Gate-2 backend or preconditioning track for a
  reproducible `k=3`-capable path. See
  `GATE3B_FOLLOWUP_RECOMMENDATION.md`.
- [ ] Decide the retained main-text plot set after Gate 3; done when the
  manuscript either drops full nonlinear refinement plots or keeps one reduced
  panel relabeled as mesh-sensitivity or empirical consistency evidence. See
  Gate 3 and the manuscript selection rule in
  `REGULARIZATION_EXPERIMENT_PLAN.md`.
- [ ] Select the manuscript regularization policy and document the rewrite
  consequences; done when a recommendation note and manuscript rewrite plan name
  the chosen policy and explain why simpler rejected options failed or were
  unnecessary. See the manuscript selection rule and Gate 4 in
  `REGULARIZATION_EXPERIMENT_PLAN.md`.

- [ ] Phase 4: Local nonlinear solver theory. Begin only after Phase 3 selects
  the manuscript policy. The theory must close the loop from linearized
  well-posedness to nonlinear convergence so both layers are supported by
  verifiable diagnostics. See Gate 3, Gate 4, and the manuscript selection rule
  in `REGULARIZATION_EXPERIMENT_PLAN.md`.

  Phase 4a: Tighten linearized well-posedness proof.
- [ ] Tighten the well-posedness proof assumptions so they match what the
  solver computes and records at each iterate; done when the theorem hypotheses
  (coercivity margins, trace-coupling bounds, regularization bounds) are stated
  in terms that can be checked directly against the per-iterate margin
  diagnostics (`delta_G`, `delta_tilde_S_nu`, `effective_liquid_margin`) from
  the solver output CSVs. See the manuscript selection rule in
  `REGULARIZATION_EXPERIMENT_PLAN.md`.
- [ ] Keep the current mesh-uniform well-posedness theorem as a conditional
  sufficient regime for the regularized frozen mixed Newton subproblem, not as
  the headline explanation of active computed states; done when the theorem
  statement, remarks, and numerical-experiments prose no longer present it as an
  explanation of the checked runs.
- [ ] If the current Brezzi-style theorem is sharpened rather than retargeted,
  replace global `L^\infty` worst-case coupling bounds by cellwise or weighted
  bounds; done when the updated theorem draft uses the sharper bounds
  consistently rather than mixing them with the old global route.
- [ ] If the current Brezzi-style theorem is sharpened rather than retargeted,
  use coefficient-dependent norms centered on the current iterate instead of
  fixed diagonal margins; done when the theorem statement and proof use
  iterate-aware norms consistently.
- [ ] If the current Brezzi-style theorem is sharpened rather than retargeted,
  aim for an a posteriori Jacobian nonsingularity criterion on the assembled
  discrete matrix rather than global `\gamma > B` inequalities; done when the
  chosen sharpened route states a matrix-based or assembled-discrete criterion
  explicitly.
- [ ] Confirm that the selected policy's regularization parameter values make
  the tightened proof hypotheses hold on the manuscript-facing runs; done when
  the per-iterate margin diagnostics from Gate 3 demonstrate
  `hypothesis_verifiable = true` for the selected policy across all tested k
  values and refinement levels.

  Phase 4b: Newton–Kantorovich nonlinear convergence theorem.
- [ ] Develop a local Newton–Kantorovich or contraction theorem for the
  nonlinear memo iteration with the selected regularization policy; done when
  the theorem statement gives convergence conditions in terms of: (a) the
  inverse-Jacobian norm bound from the Theorem 3.1 well-posedness constant,
  (b) a computable Lipschitz constant or Jacobian variation bound, and (c) a
  Newton–Kantorovich discriminant h₀ = β·γ ≤ ½ that can be checked on the
  initial iterate. The regularization parameters (θ, μ, ν) should appear
  explicitly in the NK hypotheses so the effect of the policy on the
  convergence radius is clear.
- [ ] Tighten the NK theorem assumptions to make them verifiable by the
  numerical simulations; done when the NK conditions are stated in terms that
  the solver can check per-iterate (e.g., residual contraction ratios,
  per-iterate Jacobian variation estimates, or a posteriori contractivity
  bounds) rather than relying on global a priori estimates that are not
  computable.
- [ ] Confirm that the Gate 3 NK diagnostics (`residual_contraction_ratios`,
  `observed_convergence_order`, `nk_convergence_observed`) are consistent with
  the NK theorem for the selected policy; done when the observed convergence
  behavior on the manuscript-facing runs matches the predicted order and
  convergence basin from the theorem.
- [ ] Extract the auxiliary NK analysis from
  `research/papers/manuscripts/chatgpt-NK-analysis.tex` and integrate the
  applicable parts into the main `memo-new-linearization.tex` theory section;
  done when the NK result is stated as a main theorem rather than an auxiliary
  document.

  Phase 4c: Integration and manuscript alignment.
- [ ] Revise the manuscript framing so it no longer implies that the
  mesh-uniform small-coupling theorem explains the checked-in active flow-cell
  runs; done when the introduction, solver section, and numerical experiments
  all separate conditional frozen-subproblem well-posedness from observed
  nonlinear behavior.
- [ ] Integrate the exact full-Newton descent and admissible backtracking
  results into the main solver-theory narrative; done when the selected-policy
  discussion makes these results primary rather than appendix-only background.
- [ ] Present the linearized well-posedness theorem and the NK convergence
  theorem as two complementary layers of the same story: layer 1 guarantees
  each linear solve is well-posed, layer 2 uses the layer-1 bound to control
  the inverse-Jacobian norm and proves the nonlinear iteration converges; done
  when the theory section reads as a single coherent argument rather than two
  separate unconnected results.
- [ ] Align theorem statements, remarks, and surrounding prose so the paper
  clearly separates frozen-subproblem well-posedness from nonlinear iteration
  convergence claims; done when each theorem-level claim is labeled by role with
  no mixed wording.
- [ ] Rewrite the memo note roadmap and introduction so the local solver-theory
  track is no longer presented as subordinate to a headline mesh-uniform frozen
  subproblem theorem; done when the roadmap and introduction describe the local
  solver theory as a primary submission contribution for the selected policy.
- [ ] Present quantitative NK convergence diagnostics (observed convergence
  order, residual contraction ratios) in the numerical experiments section
  alongside the well-posedness margin diagnostics; done when the reader can
  verify both theory layers against the same computed output.

- [ ] Phase 5: Parameter identification and experiment comparison.
- [ ] Rerun the parameter-identification workflow with the new outlet
  calculation and record the updated optimal parameters in a versioned artifact
  or note.
- [ ] Regenerate the parameter-identification comparison figure and note any
  shift in fitted parameters or fit quality in the manuscript prose or caption.

## Interfaces To Update

- [x] `MemoFlowCell` and its scripts should expose the memo iteration controls
  and record iteration history in a form suitable for plots and tables.
- [x] Convergence and parameter-fit scripts should target the memo-based 2D
  production solver rather than the legacy 1D-centered workflow.
- [x] Manuscript front matter, experiment-overview text, and the bridge into
  parameter identification should match the manufactured-validation plus
  local-theory split.
- [x] The manuscript and figure workflow should distinguish manufactured 2D
  validation from optional full nonlinear mesh-sensitivity plots.
- [x] The figure pipeline should include manufactured-benchmark outputs rather
  than only the proxy-reference nonlinear convergence plots.
- [x] Solver-facing scripts and public memo entry points should expose the
  chosen linear backend and preconditioner configuration for manuscript-facing
  runs, and the physical-study script should match the manufactured-study
  reproducibility surface. See Gate 2 in
  `REGULARIZATION_EXPERIMENT_PLAN.md`.
- [x] Manuscript-facing manufactured and physical-study outputs should share the
  common scorecard fields used by the Gate-3 policy-comparison table. See
  Gate 2 and Gate 3 in `REGULARIZATION_EXPERIMENT_PLAN.md`.
- [x] Manuscript solver prose now distinguishes the checked sparse or direct
  submission path from the still-gated iterative performance track; revisit this
  only after Gate 2 closes.
- [ ] Manuscript references to theorem scope should distinguish conditional
  frozen-subproblem well-posedness from local nonlinear solver convergence
  theory. See the manuscript selection rule in
  `REGULARIZATION_EXPERIMENT_PLAN.md`.
- [x] Manuscript references to spaces, unknown ordering, solver steps, and
  control updates should match the implementation actually used for figures and
  fitting.
- [x] Solver notes retained in `research/papers/manuscripts/` should either
  match the active memo solver story or be clearly marked as archival.

## Test Plan

- [x] Add unit coverage for memo parameter selection and update logic, plus
  outlet-flow computation.
- [x] Add cross-checks on tiny meshes between `MemoFlowCell` and the
  memo-reference 2D PETSc solver.
- [x] Keep the manufactured frozen-linearization benchmark under regression
  coverage and use it as the primary numerical validation gate for
  discretization claims.
- [x] Keep the reduced smooth nonlinear manufactured benchmark parked as a
  deferred appendix-level or debugging solver-path validation case rather than
  promoting it to a current regression gate.
- [x] Keep or extend integration tests that require converged admissible states,
  finite outlet quantities, and reasonable residual reduction.
- [x] Add regression coverage for the convergence-study entry point.
- [x] Add a smoke gate that validates the shared scorecard columns for the
  manuscript-facing manufactured and physical-study CSV outputs. See Gate 1,
  Gate 2, and Gate 3 in `REGULARIZATION_EXPERIMENT_PLAN.md`.
- [ ] Add regression coverage for the parameter-fit entry point. See Gate 1 and
  the deliverables in `REGULARIZATION_EXPERIMENT_PLAN.md`.
- [x] Add integration coverage for the supported live iterative backend and its
  reported preconditioner diagnostics before using it for the main experiment
  sweep. See Gate 2 in `REGULARIZATION_EXPERIMENT_PLAN.md`.
- [x] Add a reproducible backend benchmark or smoke gate that tracks time and
  memory for the manuscript-facing solver configurations. See Gate 2 in
  `REGULARIZATION_EXPERIMENT_PLAN.md` and `GATE2_ARTIFACT_MANIFEST.md`.
- [x] Rebuild the manuscript with `make latex-flow-cell` after each major paper
  rewrite stage.

## Assumptions

- [x] `src/flowcell/memo_flow_cell.py` is the primary public solver target;
  `flow_cell_2d_petsc.py` remains an internal validation tool.
- [ ] Journal-format conversion, bibliography cleanup, confidential-header
  removal, authors and affiliations, and reproducibility statements belong in a
  final submission phase after figures and solver results are stable.
- [ ] Current figure numbers are treated as placeholders for the existing
  manuscript numbering and may shift after restructuring.
