# REGULARIZATION_EXPERIMENT_PLAN.md

## Purpose

This note records the current plan for choosing the regularized linearization
used by the submission path built around
`research/papers/manuscripts/flow-cell.tex` and
`src/flowcell/memo_flow_cell.py`.

The goal is to choose the manuscript solver story after running enough
numerical evidence, not before. The target is the simplest regularization
story that still gives:

- a coercive or well-posed linearized subproblem worth analyzing;
- strong manufactured-validation evidence;
- robust nonlinear behavior on the active physical flow-cell study; and
- a manuscript narrative that does not read like uncontrolled Jacobian tuning.

## Current Starting Point

- The active memo backend currently exposes `theta`, `mu`, and `nu`.
- The active memo backend does not yet expose a bulk `tau` regularization.
- A bulk Jacobian mass shift exists in the older solver family, so `tau` is a
  plausible future extension, but it is not yet part of the active memo
  implementation.
- A quick-look physical study on the small case
  `N=1`, `k=1`, refinements `0:1` showed that the current `auto` policy and an
  exact-Newton `nu`-only policy behaved very similarly and did not use memo
  fallback on that window.

## Decision Principle

Prefer the smallest control set that works. The default preference order is:

1. `nu` only.
2. `mu + nu`.
3. `theta + nu`.
4. `theta + tau + mu + nu`.

If two policies perform similarly, choose the one with the simpler theorem and
cleaner manuscript explanation.

## Stage 0: Lock The Baseline And Outputs

- Keep the current `auto` policy as the baseline.
- Keep the new script-level `exact-newton-nu-only` policy as the first direct
  comparison mode.
- Preserve policy-specific output names so comparison runs do not overwrite one
  another.
- Record the baseline diagnostics CSV, iteration-history CSV, and field-error
  CSV for each tested policy.

Success criterion:

- the comparison workflow is reproducible from the existing script entry points;
- the artifacts are named clearly enough that figures and tables can be traced
  back to one solver policy.

## Performance And Scaling Track

Treat performance as an enabling constraint on the regularization study, not as
an optional cleanup task.

Why this matters:

- if the live study only runs at `k=1` and very small refinement levels, then
  the regularization decision will be biased toward whatever works on the
  cheapest cases;
- the manuscript needs evidence from problem sizes large enough to say
  something credible about robustness and mesh behavior; and
- memory use from direct solves can hide or distort the comparison between
  solver policies.

Current status:

- the active memo runtime already defaults to the staged `multiphenicsx`
  implementation with a sparse direct linear backend when available;
- the codebase already contains an iterative GMRES plus fieldsplit-Schur path
  for memo saddle systems;
- but live public memo solves do not yet expose the iterative staged backend as
  a supported path, so this remains a real implementation task rather than a
  simple runtime toggle.
- the active live memo linear algebra is still built around sequential
  `PETSc.COMM_SELF` objects, so true distributed-memory parallel solves should
  be treated as a follow-on scaling project rather than assumed to be available
  immediately.

Performance workstreams:

- benchmark current wall-clock time and resident memory for the candidate
  regularization policies and linear-solver backends;
- unlock live iterative solves for the staged `multiphenicsx` path;
- promote a supported preconditioned iterative configuration for the active
  memo workflow instead of leaving it only in experimental tests;
- expose backend and preconditioner choices in manuscript-facing scripts so
  large runs can be reproduced;
- record backend choice, preconditioner strategy, iteration counts, and
  memory/time diagnostics together with the regularization-policy outputs; and
- separate "can run larger cases on one rank" work from true MPI-distributed
  scaling work so the experiment plan does not hide which problem is being
  solved.

Near-term implementation order:

1. Expose a supported live iterative backend for the staged memo path.
2. Benchmark sparse direct versus iterative solves on the manufactured and
   physical study entry points.
3. Tune the fieldsplit-Schur preconditioner and retry logic until the
   iterative path is robust enough for higher-order or more refined runs.
4. Add runtime and memory reporting to the regularization-comparison outputs.
5. Only then decide whether MPI-distributed refactoring is required for the
   manuscript-facing sweep.

Concrete success criteria:

- the active experiment scripts can run with a documented iterative backend and
  a documented sparse-direct fallback;
- backend-specific diagnostics report enough information to compare residual
  robustness against cost and memory;
- at least one iterative configuration can handle larger `k` or refinement
  windows than the current default direct path on the same hardware; and
- if that still is not enough, the repo has a clearly scoped follow-on task for
  replacing sequential `COMM_SELF` live linear algebra with a truly distributed
  path.

Decision rule:

- do not choose the manuscript regularization story based only on tiny
  low-order runs if those runs are all the current solver stack can afford;
- if performance engineering is required to reach meaningful `k` and refinement
  ranges, do that work before finalizing the paper story.

## Stage 1: Compare Existing Controls Before Adding Tau

Run manuscript-facing experiments using only the controls already present in the
active memo solver.

Candidate policies:

- `auto`: current theory-guided requested controls, with full-Newton-first live
  solves.
- exact Newton with fixed `nu` only.
- exact Newton with fixed or theory-guided `mu + nu`, only if the trace-margin
  story actually needs `mu`.
- blended `theta + nu`, only as a diagnostic comparison, because past
  experience suggests this may reduce the residual too slowly.
- exact Newton with `mu=0` and `nu=0` as a stress test, not as a preferred
  manuscript candidate.

Problem suites:

- 2D manufactured frozen-linearization benchmark:
  primary discretization-validation track.
- Active physical unstructured flow-cell study:
  solver-diagnostics and mesh-sensitivity track.
- Reduced nonlinear manufactured benchmark:
  deferred solver-path experiment only, unless it is explicitly revived.

Measurements to record:

- iteration count;
- final residual;
- residual history;
- accepted step lengths;
- line-search rejection count;
- chosen or fixed `theta`, `mu`, and `nu`;
- linear backend used;
- preconditioner strategy used;
- Krylov iteration count when applicable;
- wall-clock time;
- resident memory or a stable proxy for peak memory;
- whether memo fallback was actually used;
- coarse-to-fine field errors on the physical study; and
- manufactured convergence rates on the frozen benchmark.

Decision gate:

- If one of the existing-control policies is both robust and easy to explain,
  stop here and write the paper around that policy.
- Only move to Stage 2 if the existing controls fail to give a compelling
  solver and manuscript story.

## Stage 2: Add Tau Only If Existing Controls Fail

Add bulk `tau` regularization to the active memo path only if Stage 1 shows
that the current controls are not enough.

Trigger conditions:

- `nu`-only and `mu + nu` are not robust enough on manuscript-facing runs;
- `theta + nu` is the only robust option, but its residual-reduction story is
  weak or awkward to defend; or
- the linearized-theory route needs a bulk positive term that cannot be
  defended cleanly using only outlet and trace regularization.

Implementation target:

- extend `IterationParameters` with `tau`;
- add a Jacobian-only bulk mass or Tikhonov term on the active memo `q`-block;
- record `tau` in diagnostics and script outputs; and
- keep `tau` off by default unless a tested policy explicitly requests it.

Minimal `tau` policies to test:

- exact Newton with `tau + nu`;
- exact Newton with `tau + mu + nu`;
- `theta + tau + nu` only if the exact-Newton variants still fail.

## Manuscript Selection Rule

Choose the manuscript policy only after Stage 1, and Stage 2 if needed.

Selection rule:

- Choose the simplest policy that supports a clean well-posedness or coercivity
  statement for the linearized subproblem.
- Choose the simplest policy that gives convincing manufactured evidence.
- Choose the simplest policy that is robust on the physical study.
- Do not promote extra controls into the main story unless they clearly matter.

Default writing preference:

- If `nu`-only works, make outlet regularization the main story.
- If `mu` is occasionally needed, keep `mu` as a secondary safeguard or
  appendix-level fallback.
- If `theta` is only a failed or weak comparison mode, say so briefly and do
  not center the paper on it.
- If `tau` is needed, present it as a deliberate bulk Jacobian regularization
  added after simpler controls proved insufficient.

## Deliverables

- A policy-comparison table for the manuscript-facing studies.
- Stable CSV artifacts for each tested policy.
- A runtime and memory summary for the candidate solver/backend/preconditioner
  combinations.
- A short recommendation note stating which policy should become the submission
  path.
- A manuscript rewrite plan matching the selected policy.

## Checklist Crosswalk

This plan is intended to drive the still-open items in
`FIRST_DRAFT_CHECKLIST.md`.

- Phase 3 open items map primarily to:
  [Stage 0: Lock The Baseline And Outputs](#stage-0-lock-the-baseline-and-outputs),
  [Performance And Scaling Track](#performance-and-scaling-track),
  [Stage 1: Compare Existing Controls Before Adding Tau](#stage-1-compare-existing-controls-before-adding-tau),
  and [Manuscript Selection Rule](#manuscript-selection-rule).
- Phase 4 open items map primarily to:
  [Stage 1: Compare Existing Controls Before Adding Tau](#stage-1-compare-existing-controls-before-adding-tau),
  [Stage 2: Add Tau Only If Existing Controls Fail](#stage-2-add-tau-only-if-existing-controls-fail),
  and [Manuscript Selection Rule](#manuscript-selection-rule).
- The regression and script-facing parts of the test plan map primarily to:
  [Stage 0: Lock The Baseline And Outputs](#stage-0-lock-the-baseline-and-outputs),
  [Performance And Scaling Track](#performance-and-scaling-track),
  and [Deliverables](#deliverables).
