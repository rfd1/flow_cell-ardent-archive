# REGULARIZATION_EXPERIMENT_PLAN.md

## Purpose

This note records the submission-decision plan for choosing the regularized
linearization used by the manuscript path built around
`research/papers/manuscripts/flow-cell.tex` and
`src/flowcell/memo_flow_cell.py`.

The goal is to choose the manuscript solver story only after the
manuscript-facing runs satisfy explicit gates. The target is the simplest
regularization story that still gives:

- a coercive or well-posed linearized subproblem worth analyzing;
- strong manufactured-validation evidence;
- robust nonlinear behavior on the active physical flow-cell study; and
- a manuscript narrative that does not read like uncontrolled Jacobian tuning.

## Defaults Fixed By This Note

- Optimize for submission readiness rather than a general solver roadmap.
- Keep the phased structure in `FIRST_DRAFT_CHECKLIST.md`.
- Treat live iterative-backend support plus runtime and memory diagnostics as a
  hard prerequisite before physical-study policy comparisons count as decisive
  manuscript evidence.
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

## Policy Hierarchy

Prefer the smallest exact-Newton control set that survives the gates.

1. Exact Newton with fixed or theory-guided `nu` only.
2. Exact Newton with `mu + nu`, only if the trace-margin story actually needs
   `mu`.
3. `theta + nu`, only as a diagnostic comparison unless every exact-Newton
   existing-control variant fails.
4. `tau`-based variants, only after Gate 4 opens.

`mu=0`, `nu=0` may still be useful as a stress test, but it is not a preferred
manuscript candidate.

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
  unstructured flow-cell study; and
- a named failure class if the policy does not pass.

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
- `manufactured_or_physical_acceptance_summary`;
- `failure_class`; and
- `recommendation`.

## Gate 1: Baseline Lock And Artifact Naming

Entry condition:

- the current `auto` policy and script-level `exact-newton-nu-only` comparison
  mode exist in the manuscript-facing workflows.

Required runs and artifacts:

- keep `auto` as the baseline policy;
- keep `exact-newton-nu-only` as the first direct comparison mode;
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
  exploratory but they do not count as decisive manuscript evidence;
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

The reduced nonlinear manufactured benchmark stays parked unless it is
explicitly revived as a solver-path diagnostic.

Required policy set:

- `auto`, as the current theory-guided baseline;
- exact Newton with fixed `nu` only, as the first manuscript simplification
  target;
- exact Newton with fixed or theory-guided `mu + nu`, only if `mu` is actually
  needed to rescue the trace-margin story;
- `theta + nu`, only as a diagnostic comparison unless every exact-Newton
  existing-control variant fails; and
- exact Newton with `mu=0`, `nu=0` only if a stress test is needed to expose how
  much regularization is actually doing.

Decision rules:

- eliminate any policy that fails required runs, depends on off-plan manual
  rescue, or only succeeds on tiny windows that remain blocked by Gate 2;
- among the surviving exact-Newton policies, prefer the one that needs the fewest
  controls, avoids memo fallback when possible, keeps accepted iterations and
  line-search rejections low, and does not impose avoidable cost or memory
  penalties;
- treat `mu + nu` as a conditional safeguard path, not a coequal first choice;
- treat `theta + nu` as diagnostic-only unless every exact-Newton existing-control
  variant fails; and
- drop full nonlinear refinement plots by default at the manuscript stage,
  reintroducing at most one reduced panel only if Gate 3 shows that it conveys
  something not already covered by the manufactured benchmark and solver
  diagnostics.

Exit condition:

- the Stage-3 policy-comparison table exists for the required policy-and-problem
  pairs; and
- either one existing-control policy is selected as the manuscript path or a
  named failure class is recorded that opens Gate 4.

Next-step rule:

- if an existing-control policy survives Gate 3, stop here and write the paper
  around that policy;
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

- choose the simplest policy that supports a clean well-posedness or coercivity
  statement for the linearized subproblem;
- choose the simplest policy that passes the manufactured benchmark with a
  defensible validation story;
- choose the simplest policy that is robust on the physical study once Gate 2 is
  closed; and
- do not promote extra controls into the main story unless the comparison table
  shows that they clearly matter.

Default writing preference:

- if `nu`-only works, make outlet regularization the main story;
- if `mu` is occasionally needed, keep `mu` as a secondary safeguard or
  appendix-level fallback;
- if `theta` remains only a weak or failed comparison mode, say so briefly and
  do not center the paper on it;
- if `tau` is needed, present it as a deliberate bulk Jacobian regularization
  added only after simpler controls proved insufficient; and
- keep the mesh-uniform frozen-subproblem theorem separate from the nonlinear
  convergence claims used to explain the selected policy.

## Deliverables

- a Gate-1 artifact manifest with stable policy-specific output naming;
- a Gate-2 runtime and memory summary for the candidate
  solver-backend-preconditioner combinations;
- a Stage-3 policy-comparison table using the common scorecard columns;
- a Gate-4 trigger note if `tau` work becomes necessary;
- a short recommendation note stating which policy should become the submission
  path and why; and
- a manuscript rewrite plan matching the selected policy, plot set, and theorem
  framing.

## Checklist Crosswalk

This plan is intended to drive the still-open items in
`FIRST_DRAFT_CHECKLIST.md`.

- Phase 3 open items should follow Gate 1, then Gate 2, then Gate 3, and only
  then the manuscript selection rule.
- Phase 4 opens only after Phase 3 names the manuscript policy, and maps
  primarily to Gate 3, Gate 4 if needed, and the manuscript selection rule.
- The regression and script-facing parts of the test plan map primarily to
  Gate 1, Gate 2, Gate 3, and the deliverables listed above.
