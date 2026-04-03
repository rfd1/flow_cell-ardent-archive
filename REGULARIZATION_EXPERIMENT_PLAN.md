# REGULARIZATION_EXPERIMENT_PLAN.md

## Purpose

This note records the submission-decision plan for choosing the regularized
linearization used by the manuscript path built around
`research/papers/manuscripts/flow-cell.tex` and
`src/flowcell/memo_flow_cell.py`.

The goal is to choose the manuscript solver story only after the
manuscript-facing runs satisfy explicit gates. The target is the regularization
policy that supports a complete theory-to-computation loop: linearized
well-posedness under checkable hypotheses, and nonlinear convergence backed by
a Newton–Kantorovich (NK) or local contraction argument whose quantities are
verifiable on the computed iterates.

This requires two complementary theory layers:

1. **Linearized well-posedness (Theorem 3.1):** the frozen Newton subproblem at
   each iterate is well-posed under three margin conditions (δ_G > 0,
   δ̃_{S,ν} > 0, (1−κ)ν > 0) that the code can check per iterate.

2. **Nonlinear convergence (Newton–Kantorovich):** the sequence of iterates
   converges, with a computable convergence radius and rate. This requires
   bounding the inverse-Jacobian norm (from layer 1) and the Lipschitz constant
   of the Jacobian, then verifying the NK discriminant h₀ = β·γ ≤ ½ on the
   initial iterate (where β = ‖J(x₀)⁻¹ F(x₀)‖ is the initial residual
   reduction and γ = L·‖J(x₀)⁻¹‖ with L the Lipschitz constant of J). The regularization parameters (θ, μ, ν) enter the NK story
   directly because they change the Jacobian, which changes both the
   well-posedness constant and the Lipschitz constant.

The plan must:

- select a policy whose well-posedness hypotheses are verifiable;
- verify that the same policy also admits a clean NK convergence story
  (observed residual contraction consistent with quadratic convergence,
  computable NK quantities, reasonable convergence basin); and
- produce a manuscript narrative that presents the regularization as a
  deliberate choice making both the linearized well-posedness and the
  nonlinear convergence provable under checkable conditions.

## Defaults Fixed By This Note

- Optimize for submission readiness rather than a general solver roadmap.
- Keep the phased structure in `FIRST_DRAFT_CHECKLIST.md`.
- Treat live iterative-backend support plus runtime and memory diagnostics as a
  hard prerequisite before physical-study policy comparisons count as decisive
  manuscript evidence for manuscript-scale windows and final policy selection;
  smaller physical-study runs before Gate 2 may still be useful as supporting
  diagnostics.
- Drop full nonlinear refinement plots by default; only reintroduce one reduced
  panel if Gate 3 shows that it adds unique manuscript value beyond the
  manufactured benchmark and solver diagnostics.
- Do not plan `tau` implementation work unless Gate 4 is opened by a named
  trigger that existing controls cannot satisfy.
- Even though the live public memo path now supports and documents the
  iterative fieldsplit route, the manuscript should still describe that route as
  performance-track work rather than as the checked submission default until
  Gate 2 closes.

## Current Starting Point

- The active memo backend currently exposes `theta`, `mu`, and `nu`.
- The active memo backend does not yet expose a bulk `tau` regularization.
- A bulk Jacobian mass shift exists in the older solver family, so `tau` is a
  plausible future extension, but it is not yet part of the active memo
  implementation.
- The manufactured and manuscript-facing physical-study workflows now expose
  backend and preconditioner choice at a comparable reproducibility surface.
- The live public memo path now supports the iterative GMRES plus
  fieldsplit-Schur route as a documented workflow with integration coverage, but
  it is still not the checked submission default until Gate 2 benchmarking,
  tuning, and runtime and memory reporting are complete.
- The active live memo linear algebra is still built around sequential
  `PETSc.COMM_SELF` objects, so true distributed-memory scaling remains a
  follow-on project rather than an assumed current capability.
- A quick-look physical study on the small case `N=1`, `k=1`, refinements `0:1`
  showed that the current `auto` policy and an exact-Newton `nu`-only policy
  behaved similarly and did not use memo fallback on that window.
- The default implementation backend is now `multiphenicsx`; direct-solve
  (dense and sparse) parity is green for `d=0` and `d=1`. The float64
  clean-rebuild CI gate is closed: `memo-multiphenics-spike.yml` run
  23928822288 (2026-04-03) confirmed all four float64 probes green on a fresh
  Docker build. Both Gate-2 infrastructure prerequisites in
  `MEMO_MULTIPHENICS_PRIMARY_SOLVER_CHECKLIST.md` are now satisfied.

## Policy Hierarchy

Prefer the policy whose well-posedness hypotheses can be verified numerically
by the simulation itself, while still surviving the gates. Do not
automatically prefer the smallest or least-regularized control set: the
linearized subproblem must be provably well-posed under conditions that the
code can check at each iterate, and a moderate amount of regularization may
make those conditions cleanly satisfiable even on the physical study.

1. Exact Newton with fixed `nu`, using a value large enough that the
   trace-coupled saturation margin `delta_tilde_S_nu > 0` is verifiable on the
   computed iterates. Candidate fixed values: `nu = 1e-2`, `nu = 1e-3`,
   `nu = 1e-4`.
2. Exact Newton with `mu + nu`, if `mu > 0` is needed to keep
   `effective_liquid_margin > 0` when `eta_T * C_LGamma^2` is large.
   Candidate constant values: `mu = 1e-2`, `nu = 1e-3`.
3. Memo linearization with `theta + nu` at a moderate theta where the
   coercivity margins `gamma_G - theta * B_G > 0` and
   `gamma_S - theta * B_S - (M_Gamma^2 / (4 * kappa * nu)) * C_LGamma^2 > 0`
   hold with room to spare. Candidate constant values: `theta = 0.5`,
   `nu = 1e-3`.
4. Theory-guided adaptive (`auto`) as a reference that adjusts parameters per
   iterate based on computed margins.
5. `tau`-based variants, only after Gate 4 opens.

`mu=0`, `nu=0` is useful as a stress test to expose how much the
regularization is doing, but it is not a manuscript candidate because the
well-posedness proof requires `nu > 0` for the trace-margin bound.

### Constant-Parameter Policies To Test

The following table lists concrete constant-parameter policies for Gate 3.
Each uses `parameter_update = "fixed"` so the values do not change across
iterations, making the well-posedness hypotheses directly checkable against
the recorded per-iterate margin diagnostics.

| Policy name               | theta | mu   | nu   | Rationale                                       |
|---------------------------|-------|------|------|-------------------------------------------------|
| `exact-newton-nu-1e-2`    | 1.0   | 0.0  | 1e-2 | Large nu; easiest trace-margin bound             |
| `exact-newton-nu-1e-3`    | 1.0   | 0.0  | 1e-3 | Moderate nu; tighter but still verifiable        |
| `exact-newton-nu-1e-4`    | 1.0   | 0.0  | 1e-4 | Small nu; stress test for trace margin           |
| `exact-newton-mu-nu`      | 1.0   | 1e-2 | 1e-3 | Non-zero mu for outlet penalty rescue            |
| `memo-theta-nu`           | 0.5   | 0.0  | 1e-3 | Reduced theta; wider coercivity margin           |
| `auto`                    | adapt | adapt| adapt| Theory-guided baseline                          |
| `stress-unregularized`    | 1.0   | 0.0  | 0.0  | Diagnostic only: no regularization               |

## Common Scorecard And Output Contract

Every compared policy on every required problem suite must record the same
minimum scorecard:

- `policy_name`;
- requested controls and final applied controls;
- `converged` or `nonconverged`;
- accepted nonlinear iterations;
- line-search rejections;
- final residual;
- whether full Newton and memo fallback were used;
- linear backend;
- factor solver or preconditioner profile;
- Krylov reason and iteration count when applicable;
- linear retry usage when applicable;
- wall-clock time;
- resident memory or a stable peak-memory proxy;
- manufactured-rate acceptance summary when the problem suite is manufactured;
- physical-study field-error acceptance summary when the problem suite is the
  unstructured flow-cell study;
- per-iterate well-posedness margin summary: minimum `delta_G` (gas coercivity
  margin), minimum `delta_tilde_S_nu` (trace-coupled saturation margin), and
  whether every iterate satisfied all three Theorem 3.1 hypotheses
  (`margins_all_positive`);
- `hypothesis_verifiable`: whether the well-posedness proof hypotheses were
  satisfied on all computed iterates (true/false);
- nonlinear convergence diagnostics: per-iterate residual contraction ratios
  `r_k = ||F(x_{k+1})|| / ||F(x_k)||` for evaluating convergence speed,
  observed convergence order estimate from the final iterates, and whether
  the contraction history is consistent with local quadratic convergence
  (`nk_convergence_observed`);
- a named failure class if the policy does not pass; and
- `nk_story_viable`: whether the policy admits a viable Newton–Kantorovich
  manuscript story at the Gate-3 evidence level — requires
  `hypothesis_verifiable = true` (so the linearized well-posedness bound
  supplies the inverse-Jacobian norm) AND observed residual contraction
  consistent with at least linear, and ideally quadratic, convergence on the
  manuscript-facing runs. This is an empirical compatibility check for the
  intended Phase-4 local theorem, not a claim that the theorem is already
  closed inside Gate 3.

The required Stage-3 policy-comparison table should use one row per
policy-and-problem-suite pair with these columns:

- `policy_name`;
- `problem_suite`;
- `requested_controls`;
- `applied_controls_final`;
- `converged`;
- `accepted_nonlinear_iterations`;
- `line_search_rejections`;
- `final_residual`;
- `used_full_newton`;
- `used_memo_fallback`;
- `linear_backend`;
- `factor_solver_or_preconditioner`;
- `krylov_reason_and_iterations`;
- `linear_retry_used`;
- `wall_clock_seconds`;
- `memory_peak_proxy`;
- `min_delta_G`;
- `min_delta_tilde_S_nu`;
- `margins_all_positive`;
- `hypothesis_verifiable`;
- `residual_contraction_ratios`;
- `observed_convergence_order`;
- `nk_convergence_observed`;
- `nk_story_viable`;
- `manufactured_or_physical_acceptance_summary`;
- `failure_class`; and
- `recommendation`.

## Gate 1: Baseline Lock And Artifact Naming

Entry condition:

- the current `auto` policy and a script-level `exact-newton-nu-only`
  comparison mode exist in the manuscript-facing workflows. For Gate 1 this
  name means "exact Newton with fixed `nu` and no `mu` or `theta` reduction"
  as a family label for the first comparison path; Gate 3 later expands that
  family into concrete fixed-`nu` policies such as `exact-newton-nu-1e-3`.

Required runs and artifacts:

- keep `auto` as the baseline policy;
- keep `exact-newton-nu-only` as the first direct comparison mode, with the
  understanding that Gate 3 will split it into policy-specific fixed-`nu`
  names for the full sweep;
- preserve policy-specific output names so comparison runs do not overwrite one
  another; and
- record diagnostics CSV, iteration-history CSV, and field-error CSV artifacts
  for every compared policy.

Exit condition:

- each compared policy can be traced from script inputs to stable artifact
  names; and
- the artifact set is sufficient to build the common scorecard without guessing
  which run produced which figure or table.

Next-step rule:

- only after Gate 1 closes may Gate 2 benchmarking and script-surface work be
  treated as manuscript-facing rather than exploratory.

## Gate 2: Performance Gate

Entry condition:

- Gate 1 is closed and policy-specific artifacts can already be kept separate.
- The `MEMO_MULTIPHENICS_PRIMARY_SOLVER_CHECKLIST.md` float64 CI gate is
  closed: a clean-rebuild CI run confirms `float64` for `PETSc.ScalarType`,
  `PETSc.RealType`, `dolfinx.default_scalar_type`, and
  `dolfinx.default_real_type`, and the `memo-multiphenics-spike.yml` workflow
  is green on the branch.

Required implementation and runs:

- expose a supported live backend and preconditioner path for the staged memo
  workflow in manuscript-facing scripts;
- document the sparse-direct path and its allowed fallback behavior;
- benchmark sparse-direct versus supported iterative solves on the manufactured
  and physical-study entry points;
- tune the supported preconditioned iterative configuration until it is robust
  enough for larger refinement windows than the current direct default, or scope
  the follow-on distributed-memory task explicitly if that is not achievable on
  one rank; and
- record backend, factor solver or preconditioner profile, Krylov diagnostics,
  wall-clock time, and memory proxy in the same outputs that carry the policy
  comparison.

Exit condition:

- the manufactured and physical-study workflows both accept documented backend
  and preconditioner inputs;
- at least one supported configuration can reach a meaningful refinement or `k`
  window for the manuscript-facing sweep on the current hardware, or the repo
  carries a clearly scoped follow-on task explaining why distributed-memory work
  is required; and
- runtime and memory diagnostics are recorded beside the regularization-policy
  outputs rather than in a separate ad hoc note.

Next-step rule:

- if Gate 2 is not closed, physical-study policy comparisons may still be
  exploratory and scientifically useful, but they do not count as decisive
  manuscript evidence for manuscript-scale policy selection;
- if Gate 2 closes, proceed to Gate 3; and
- until Gate 2 closes, manuscript prose should describe the iterative
  fieldsplit-GMRES route as performance-track work rather than as the checked
  public live default.

## Gate 3: Existing-Control Comparison

Entry condition:

- Gates 1 and 2 are both closed.

Required problem suites:

- 2D manufactured frozen-linearization benchmark as the primary
  discretization-validation track; and
- active physical unstructured flow-cell study as the solver-diagnostics and
  mesh-sensitivity track.

The reduced nonlinear manufactured benchmark stays parked for the main
validation story unless it is explicitly revived as a solver-path diagnostic.
It may still be retained in a tiny appendix-level or debugging role as a
direct check on the residual, Jacobian, and backtracking path.

Required policy set (using the constant-parameter policies from the Policy
Hierarchy table):

- `auto`, as the current theory-guided adaptive baseline;
- `exact-newton-nu-1e-2` (theta=1, mu=0, nu=1e-2): large nu for the easiest
  trace-margin verification;
- `exact-newton-nu-1e-3` (theta=1, mu=0, nu=1e-3): moderate nu, tighter but
  still verifiable;
- `exact-newton-nu-1e-4` (theta=1, mu=0, nu=1e-4): small nu stress test for
  trace-margin satisfaction;
- `exact-newton-mu-nu` (theta=1, mu=1e-2, nu=1e-3): non-zero mu to rescue the
  outlet penalty margin if needed;
- `memo-theta-nu` (theta=0.5, mu=0, nu=1e-3): reduced theta giving wider
  coercivity margins `gamma_G - theta * B_G` and `gamma_S - theta * B_S`;
  and
- `stress-unregularized` (theta=1, mu=0, nu=0): diagnostic only, to expose
  how much the regularization contributes.

Decision rules:

- eliminate any policy that fails required runs, depends on off-plan manual
  rescue, or only succeeds on tiny windows that remain blocked by Gate 2;
- among the surviving policies, prefer the one that satisfies both theory
  layers at the current evidence level: `hypothesis_verifiable = true`
  (linearized well-posedness) AND `nk_story_viable = true` (observed nonlinear
  convergence empirically consistent with the intended Phase-4 NK result);
- do not automatically prefer the policy with the fewest controls: if a policy
  with moderate regularization (e.g., `nu = 1e-3` or `theta = 0.5`) produces
  verifiable margins, clean observed quadratic convergence, and a cleaner
  manuscript theorem story, it is preferred over a barely-passing minimal
  policy;
- if multiple constant-value policies satisfy both theory layers, prefer the
  one closest to exact Newton (theta=1) that still keeps both the
  well-posedness margins and the observed convergence order cleanly positive,
  since this makes the strongest approximation-quality claim;
- a policy that satisfies linearized well-posedness but shows poor nonlinear
  convergence (e.g., only linear contraction, or erratic residual history) is
  flagged with `nk_story_viable = false` and is not preferred unless no other
  candidate survives;
- treat `stress-unregularized` as diagnostic-only: it shows what fails without
  regularization but it is not a candidate; and
- drop full nonlinear refinement plots by default at the manuscript stage,
  reintroducing at most one reduced panel only if Gate 3 shows that it conveys
  something not already covered by the manufactured benchmark and solver
  diagnostics.

Exit condition:

- the Stage-3 policy-comparison table exists for the required policy-and-problem
  pairs, including both well-posedness margin columns and NK convergence
  diagnostics; and
- either one existing-control policy is selected as the manuscript path (with
  `nk_story_viable = true`) or a named failure class is recorded that opens
  Gate 4.

Next-step rule:

- if an existing-control policy survives Gate 3 with both
  `hypothesis_verifiable = true` and `nk_story_viable = true`, stop the policy
  search here, carry that policy into Phase 4, and write the remaining paper
  around it while Phase 4 closes the theorem details;
- if a policy has `hypothesis_verifiable = true` but `nk_story_viable = false`,
  select that policy provisionally and proceed directly to Phase 4 (not Gate 4)
  — the well-posedness story is intact but the NK convergence proof needs work.
  Phase 4b should determine whether the observed convergence is explainable by
  tighter NK assumptions, a modified convergence argument, or whether the
  policy's regularization needs adjustment. This does NOT trigger Gate 4
  escalation, which is reserved for named failure classes where the existing
  controls themselves are insufficient;
- only move to Gate 4 if a named failure class shows that the current controls
  are not enough.

## Gate 4: Tau Escalation Only If Existing Controls Fail

Entry condition:

- Gate 3 has produced a named failure class that existing controls cannot
  resolve.

Named failure taxonomy:

- `trace-margin failure`: the selected `nu` or `mu + nu` policies cannot
  maintain the required trace-margin or coercivity story on manuscript-facing
  runs;
- `linear conditioning or preconditioner failure`: the linearized system can be
  formulated, but supported backends and preconditioners cannot solve it
  robustly at the required manuscript-facing windows even after Gate-2 work;
- `globalization failure`: the nonlinear iteration stalls because the
  line-search or damping story is inadequate even though the linear solves are
  acceptable; and
- `resource-limit failure`: current runs are blocked primarily by wall-clock or
  memory limits.

Escalation rule:

- only `trace-margin failure` and `linear conditioning or preconditioner
  failure` may justify introducing `tau`;
- `globalization failure` routes back to the existing-control damping and
  backtracking story before any `tau` work is planned; and
- `resource-limit failure` routes back to Gate 2, not to `tau`.

Implementation target if Gate 4 opens:

- extend `IterationParameters` with `tau`;
- add a Jacobian-only bulk mass or Tikhonov term on the active memo `q` block;
- record `tau` in diagnostics, policy outputs, and the policy-comparison table;
  and
- keep `tau` off by default unless a tested policy explicitly requests it.

Minimal `tau` policies to test:

- exact Newton with `tau + nu`;
- exact Newton with `tau + mu + nu`; and
- `theta + tau + nu` only if the exact-Newton `tau` variants still fail.

Exit condition:

- `tau` is either rejected as unnecessary or selected with a named trigger,
  supporting artifacts, and a manuscript rationale that explains why simpler
  controls were insufficient.

Next-step rule:

- if Gate 4 does not open, `tau` stays out of scope for the submission path;
- if Gate 4 opens and succeeds, the manuscript must present `tau` as a deliberate
  late-added bulk Jacobian regularization rather than as a hidden default.

## Manuscript Selection Rule

Choose the manuscript policy only after Gate 3, and Gate 4 if needed.

Selection rule:

- choose the policy that best supports the full theory-to-computation loop:
  both linearized well-posedness (Theorem 3.1 margins verifiable on computed
  iterates) and nonlinear convergence (Gate-3 residual contraction evidence
  compatible with a provable Newton–Kantorovich or local contraction result
  that Phase 4 will then formalize);
- the proof assumptions may be tightened so they match what the code computes
  at each iterate (e.g., replacing global `L^\infty` worst-case bounds with
  cellwise or iterate-aware bounds, or adding iterate-proximity hypotheses
  needed for the NK convergence radius); if the selected policy motivates
  stricter assumptions, update both the well-posedness and convergence theorem
  statements and proofs as part of the Phase 4 theory work;
- choose the policy that passes the manufactured benchmark with a defensible
  validation story;
- choose the policy that is robust on the physical study once Gate 2 is
  closed;
- do not reject a policy with moderate regularization solely because a less
  regularized variant also converges; the theory-verifiability criterion takes
  precedence over minimality — moderate regularization may be needed to make
  the NK convergence radius large enough to be practically useful; and
- do not promote extra controls into the main story unless the comparison table
  shows that they clearly improve margin satisfaction, convergence behavior, or
  robustness.

Default writing preference:

- present the selected policy's regularization as a deliberate choice that
  makes the linearized subproblem provably well-posed AND the nonlinear
  iteration provably convergent under checkable conditions, not as a minimal
  perturbation that happens to work;
- the manuscript theory section should present two complementary results:
  (a) a frozen-subproblem well-posedness theorem with checkable margin
  hypotheses, and (b) a local Newton–Kantorovich or contraction result that
  uses the well-posedness bound to control the inverse-Jacobian norm and adds
  a Lipschitz or Jacobian-variation hypothesis verifiable from the solver
  diagnostics;
- if `nu`-only at a moderate value works for both layers, make the outlet trace
  regularization and its role in both the well-posedness bound and the NK
  convergence radius the main story;
- if `mu` is needed to keep the effective liquid margin positive, present `mu`
  as part of the primary regularization rather than a secondary safeguard;
- if `theta < 1` gives the cleanest margin and convergence story, present the
  memo linearization as a deliberate coercivity-widening choice rather than a
  fallback from Newton;
- if `tau` is needed, present it as a deliberate bulk Jacobian regularization
  added only after simpler controls proved insufficient;
- tighten the proof assumptions to match the selected policy so the theorem
  hypotheses are directly verifiable from the per-iterate margin and
  convergence diagnostics recorded in the scorecard; and
- present the NK convergence result with quantitative diagnostics (observed
  convergence order, residual contraction ratios) that readers can check
  against the computed output.

## Deliverables

- a Gate-1 artifact manifest with stable policy-specific output naming (see
  `GATE1_ARTIFACT_MANIFEST.md`);
- a Gate-2 runtime and memory summary for the candidate
  solver-backend-preconditioner combinations;
- a Stage-3 policy-comparison table using the common scorecard columns,
  including both well-posedness margin columns and NK convergence diagnostics;
- a Gate-4 trigger note if `tau` work becomes necessary;
- a short recommendation note stating which policy should become the submission
  path and why, addressing both the linearized well-posedness and nonlinear
  convergence stories; and
- a manuscript rewrite plan matching the selected policy, plot set, and theorem
  framing, with explicit scope for the Phase 4 NK theorem development.

## Checklist Crosswalk

This plan is intended to drive the still-open items in
`FIRST_DRAFT_CHECKLIST.md`.

- Phase 3 open items should follow Gate 1, then Gate 2, then Gate 3, and only
  then the manuscript selection rule.
- Phase 4 opens only after Phase 3 names the manuscript policy, and maps
  primarily to Gate 3, Gate 4 if needed, and the manuscript selection rule.
- The regression and script-facing parts of the test plan map primarily to
  Gate 1, Gate 2, Gate 3, and the deliverables listed above.

## Agent Prompts

The following prompts are designed to be sent one at a time to a coding agent.
Each prompt is self-contained and assumes the repository is available at its
current state. Work the gates in order; do not proceed to a later gate until
the earlier one is closed.

### Gate 1 Prompt: Baseline Lock And Artifact Naming

```
Context: This repository implements a 2D two-phase flow-cell solver whose
primary public API is `MemoFlowCell` in `src/flowcell/memo_flow_cell.py`.
The manuscript-facing workflows live in `scripts/run_memo_manufactured_convergence.py`
and `scripts/run_flow_cell_unstructured_convergence.py`.

Task: Close Gate 1 from `REGULARIZATION_EXPERIMENT_PLAN.md`.

Required changes:
1. Ensure `scripts/run_flow_cell_unstructured_convergence.py` and
   `scripts/run_memo_manufactured_convergence.py` support a `--solver-policy`
   argument that accepts at least `auto` and `exact-newton-nu-only`, where
   `exact-newton-nu-only` is the Gate-1 family label for the fixed-`nu`
   exact-Newton path, and that
   each policy writes output artifacts with policy-specific names so that
   comparison runs cannot overwrite each other.
2. Verify that each run produces three traceable output files per (k, policy)
   pair: a diagnostics CSV, an iteration-history CSV, and a field-error CSV.
3. Add or update any integration smoke test that confirms the artifact naming
   contract without running a full convergence sweep (use a tiny mesh and a
   single refinement level).

Exit condition: each compared policy can be traced from script inputs to
stable artifact names, and the artifact set is sufficient to build the common
scorecard without guessing which run produced which figure or table.
```

### Gate 2 Prompt: Performance Gate

```
Context: This repository implements a 2D two-phase flow-cell solver. The
primary public API is `MemoFlowCell` in `src/flowcell/memo_flow_cell.py`. The
manuscript-facing workflows are `scripts/run_memo_manufactured_convergence.py`
and `scripts/run_flow_cell_unstructured_convergence.py`. Gate 1 is closed:
policy-specific artifact names are stable.

Task: Close Gate 2 from `REGULARIZATION_EXPERIMENT_PLAN.md`.

Required changes:
1. Confirm that both manuscript-facing scripts expose `--linear-backend`,
   `--implementation-backend`, and related preconditioner arguments at the CLI
   level and pass them through to the solver.
2. Add wall-clock time and peak resident memory (or a stable proxy) to the
   per-level diagnostics CSV written by both scripts.
3. Add a reproducible smoke benchmark or integration test that records time and
   memory for at least the `dense` backend on the manufactured study at a
   single coarse refinement level (k=1, refinement=0).
4. Document the sparse-direct path and its allowed dense fallback behavior in
   the script docstrings or a short inline comment.

Exit condition: both workflows accept documented backend and preconditioner
inputs; at least one supported configuration can reach a meaningful refinement
or k window; runtime and memory diagnostics appear beside the regularization
policy outputs.
```

### Gate 3 Prompts: Existing-Control Comparison

Gate 3 requires long-running simulations (7 policies × 2 problem suites × 3
k-values = 42 runs) that may span multiple agent sessions. The work is split
into four sequential sub-prompts. Run them in order; each depends on the
outputs of the previous one.

#### Gate 3a Prompt: Policy-Sweep Infrastructure

Status: complete on 2026-04-03. Both manuscript-facing workflows now accept
the full Gate-3 policy set, emit policy-specific scorecard CSVs, and include
smoke coverage for the shared scorecard columns.

```
Context: This repository implements a 2D two-phase flow-cell solver. The
primary public API is `MemoFlowCell` in `src/flowcell/memo_flow_cell.py`. The
manuscript-facing workflows are `scripts/run_memo_manufactured_convergence.py`
and `scripts/run_flow_cell_unstructured_convergence.py`. Gates 1 and 2 are
closed.

Task: Build the policy-sweep infrastructure needed for Gate 3 comparison runs.

Required changes:
1. Add a `--solver-policy` argument to both manuscript-facing scripts that
   accepts one of: `auto`, `exact-newton-nu-1e-2`, `exact-newton-nu-1e-3`,
   `exact-newton-nu-1e-4`, `exact-newton-mu-nu`, `memo-theta-nu`,
   `stress-unregularized`. The argument should set the solver's theta, mu, nu,
   and parameter_update mode according to the policy table in
   `REGULARIZATION_EXPERIMENT_PLAN.md`.
2. Ensure each script writes output artifacts with policy-specific names so
   that comparison runs cannot overwrite each other (e.g., include the policy
   name in the output CSV filename or directory).
3. Add scorecard CSV output that includes the columns listed in the
   `Common Scorecard And Output Contract` section of
   `REGULARIZATION_EXPERIMENT_PLAN.md`, including per-iterate margin
   diagnostics (`min_delta_G`, `min_delta_tilde_S_nu`,
   `margins_all_positive`, `hypothesis_verifiable`) and NK convergence
   diagnostics (`residual_contraction_ratios`, `observed_convergence_order`,
   `nk_convergence_observed`, `nk_story_viable`). Treat `nk_story_viable` as a
   Gate-3 empirical compatibility flag for the intended Phase-4 theorem, not
   as proof closure by itself.
4. Add a smoke integration test that runs a single policy (`auto`) on k=1
   at a coarse refinement level and validates that the required scorecard
   columns are present in the CSV output.

Exit condition: both scripts accept `--solver-policy`, write policy-specific
artifacts, produce scorecard CSVs with all required columns, and the smoke
test passes.
```

#### Gate 3b Prompt: Manufactured Benchmark Runs

```
Context: This repository implements a 2D two-phase flow-cell solver. Gate 3a
infrastructure is in place: `scripts/run_memo_manufactured_convergence.py`
accepts `--solver-policy` and writes policy-specific scorecard CSVs.

Task: Run the full policy set on the manufactured frozen benchmark.

Required runs (7 policies × k=1,2,3):
  python scripts/run_memo_manufactured_convergence.py --kind frozen --ks 1,2,3 \
    --solver-policy auto --linear-backend dense
  python scripts/run_memo_manufactured_convergence.py --kind frozen --ks 1,2,3 \
    --solver-policy exact-newton-nu-1e-2 --linear-backend dense
  python scripts/run_memo_manufactured_convergence.py --kind frozen --ks 1,2,3 \
    --solver-policy exact-newton-nu-1e-3 --linear-backend dense
  python scripts/run_memo_manufactured_convergence.py --kind frozen --ks 1,2,3 \
    --solver-policy exact-newton-nu-1e-4 --linear-backend dense
  python scripts/run_memo_manufactured_convergence.py --kind frozen --ks 1,2,3 \
    --solver-policy exact-newton-mu-nu --linear-backend dense
  python scripts/run_memo_manufactured_convergence.py --kind frozen --ks 1,2,3 \
    --solver-policy memo-theta-nu --linear-backend dense
  python scripts/run_memo_manufactured_convergence.py --kind frozen --ks 1,2,3 \
    --solver-policy stress-unregularized --linear-backend dense

If any run fails, record the named failure class but continue with the
remaining policies. Do not treat margin violations or poor convergence as
run failures — record them in the scorecard.

Exit condition: all 7 policy runs have completed (or their failure class is
recorded), and the scorecard CSVs are saved in the artifact directory.
```

#### Gate 3c Prompt: Physical-Study Runs

```
Context: This repository implements a 2D two-phase flow-cell solver. Gate 3a
infrastructure is in place. Gate 3b manufactured runs are complete.

Task: Run the full policy set on the unstructured physical flow-cell study.

Required runs (7 policies × k=1,2,3):
  python scripts/run_flow_cell_unstructured_convergence.py --ks 1,2,3 \
    --solver-policy auto --linear-backend dense
  python scripts/run_flow_cell_unstructured_convergence.py --ks 1,2,3 \
    --solver-policy exact-newton-nu-1e-2 --linear-backend dense
  python scripts/run_flow_cell_unstructured_convergence.py --ks 1,2,3 \
    --solver-policy exact-newton-nu-1e-3 --linear-backend dense
  python scripts/run_flow_cell_unstructured_convergence.py --ks 1,2,3 \
    --solver-policy exact-newton-nu-1e-4 --linear-backend dense
  python scripts/run_flow_cell_unstructured_convergence.py --ks 1,2,3 \
    --solver-policy exact-newton-mu-nu --linear-backend dense
  python scripts/run_flow_cell_unstructured_convergence.py --ks 1,2,3 \
    --solver-policy memo-theta-nu --linear-backend dense
  python scripts/run_flow_cell_unstructured_convergence.py --ks 1,2,3 \
    --solver-policy stress-unregularized --linear-backend dense

These runs may be significantly longer than the manufactured benchmark.
If a single policy run exceeds available time, record partial results and
note the incomplete run for a follow-up session. If any run fails, record
the named failure class but continue with the remaining policies.

Exit condition: all 7 policy runs have completed (or their failure class
and any partial results are recorded), and the scorecard CSVs are saved in
the artifact directory.
```

#### Gate 3d Prompt: Comparison Table And Policy Selection

```
Context: This repository implements a 2D two-phase flow-cell solver.
Gates 3b and 3c have produced scorecard CSVs for all 7 policies on both
the manufactured benchmark and the physical study (or recorded failure
classes for runs that could not complete).

The well-posedness theorem (Theorem 3.1 in memo-new-linearization.tex)
requires three positive margins on each iterate:
  - delta_G = gamma_G - B_G > 0  (gas coercivity)
  - delta_tilde_S_nu = gamma_S - B_S - (M_Gamma^2 / (4*kappa*nu)) * C_LGamma^2 > 0
    (trace-coupled saturation margin; larger nu makes this easier to satisfy)
  - (1-kappa)*nu > 0  (trace penalty bound)

Task: Assemble the Gate 3 comparison table and make a selection
recommendation.

Required changes:
1. For each policy, extract or confirm the per-iterate margin diagnostics:
   `min_delta_G`, `min_delta_tilde_S_nu`, `margins_all_positive`, and
   `hypothesis_verifiable` (true if all three Theorem 3.1 margins were
   positive on every iterate).

2. For each policy, compute or confirm nonlinear convergence diagnostics:
   - `residual_contraction_ratios`: per-iterate r_k = ||F(x_{k+1})|| / ||F(x_k)||
   - `observed_convergence_order`: estimated from the last 3+ iterates using
     the standard formula p ≈ log(||r_{k+1}||/||r_k||) / log(||r_k||/||r_{k-1}||)
     where r_k are the residual norms (quadratic ≈ 2, linear ≈ 1, or erratic)
   - `nk_convergence_observed`: true if the residual history shows at least
     linear contraction and the contraction ratios decrease monotonically in
     the final phase
   - `nk_story_viable`: true if `hypothesis_verifiable = true` AND
     `nk_convergence_observed = true`, meaning the run is empirically
     compatible with the intended Phase-4 local NK story

3. Produce the Stage-3 policy-comparison table as a CSV with the columns
   listed in the `Common Scorecard And Output Contract` section of
   `REGULARIZATION_EXPERIMENT_PLAN.md`. One row per (policy, problem suite,
   k) combination.

4. If any policy could not be run (failure class recorded in 3b/3c), include
   it in the table with the failure class noted. If well-posedness margins
   were violated, record `hypothesis_verifiable = false`. If convergence was
   poor, record `nk_story_viable = false`. Neither is a run failure.

5. Write a short recommendation note naming the selected policy and why.

Exit condition: the Stage-3 policy-comparison table exists for all
policy-and-problem pairs; among the policies with `nk_story_viable = true`,
select the one closest to exact Newton that also converges robustly; if no
policy has `nk_story_viable = true` but some have
`hypothesis_verifiable = true`, the NK story needs Phase 4 theory work but
the well-posedness story is intact; if no policy passes either criterion,
record the named failure class and decide whether Gate 4 should open. The
selected policy should be carried into Phase 4 so the theorem assumptions can
be tightened to match the computed evidence.
```

### Gate 4 Prompt: Tau Escalation (Only If Gate 3 Produces A Named Failure)

```
Context: This repository implements a 2D two-phase flow-cell solver. Gate 3
from `REGULARIZATION_EXPERIMENT_PLAN.md` has produced a named failure class
that existing controls (`theta`, `mu`, `nu`) cannot resolve. The failure class
must be one of: `trace-margin failure` or `linear conditioning or
preconditioner failure`. Any other failure class routes back to an earlier
gate rather than opening Gate 4.

Task: Close Gate 4 from `REGULARIZATION_EXPERIMENT_PLAN.md`.

Required changes:
1. Extend `MemoIterationControls` in `src/flowcell/memo_flow_cell.py` with a
   `tau` field (bulk Jacobian mass shift, default 0.0).
2. Add the Jacobian-only bulk mass or Tikhonov term on the active memo `q`
   block in the relevant assembly or solve path.
3. Record `tau` in diagnostics, policy outputs, and the policy-comparison
   table.
4. Implement and test at least `exact-newton-tau-nu` and
   `exact-newton-tau-mu-nu` policies using the new `tau` parameter.
5. Keep `tau` off by default (tau=0.0) unless a tested policy explicitly
   requests it.
6. Update the Gate-3 policy-comparison table to include the `tau`-based
   results and record the outcome.

Exit condition: `tau` is either rejected as unnecessary (record this) or
selected with a named trigger, supporting artifacts, and a manuscript rationale
that explains why simpler controls were insufficient.
```

### Manufactured Convergence Multi-k Prompt

```
Context: This repository implements a 2D two-phase flow-cell solver. The
manuscript validation path uses
`scripts/run_memo_manufactured_convergence.py` to measure convergence rates
for the frozen manufactured benchmark. The script now accepts `--ks` (a
comma-separated list of manuscript k-values, e.g. `--ks 1,2,3`) so that
degrees k=1, k=2, and k=3 can be run in a single invocation.

Task: Run the manufactured frozen-linearization convergence sweep for k=1, 2,
and 3 and produce the corresponding CSV outputs.

Commands:
```
python scripts/run_memo_manufactured_convergence.py \
    --kind frozen \
    --ks 1,2,3 \
    --solver-policy auto \
    --N 1 \
    --refinement-min 0 \
    --refinement-max 3 \
    --linear-backend dense
```

Then plot the results for each k:
```
python scripts/plot_memo_manufactured.py \
    --kind frozen \
    --ks 1,2,3 \
    --solver-policy auto
```

Expected outputs:
- `artifacts/simulations/output-memo-manufactured-frozen-phi=0.10-k=1-policy=auto-linear=dense-allow-dense-fallback.csv`
- `artifacts/simulations/output-memo-manufactured-frozen-phi=0.10-k=1-policy=auto-linear=dense-allow-dense-fallback-rates.csv`
- (and analogous files for k=2 and k=3)
- `artifacts/figures/convergence-memo-manufactured-frozen-phi=0.10-k=1-policy=auto-linear=dense-allow-dense-fallback.png`
- (and analogous files for k=2 and k=3)

Check that the convergence rates in the `-rates.csv` files are positive and
consistent with the expected O(h^k) or O(h^{k+1}) behaviour for each field.
```
