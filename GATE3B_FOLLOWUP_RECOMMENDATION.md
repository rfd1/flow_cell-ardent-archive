# Gate 3b Follow-Up Recommendation

Status date: 2026-04-03

## Current status

The manufactured frozen dense Gate 3b sweep is now recorded under
`artifacts/simulations/`.

Observed status:

- all seven policies completed for `k=1` and `k=2`;
- all dense `k=3` scorecards are recorded as `resource-limit failure`;
- on the completed `k=1,2` runs, the algebraic solves converged, but the
  current well-posedness proxy remained too conservative for manuscript
  selection:
  - `hypothesis_verifiable = false`;
  - `nk_story_viable = false`.

This means the project is blocked in two distinct ways:

1. the current dense manuscript-window route cannot carry `k=3` on the
   available one-rank hardware; and
2. the current theorem-facing margin diagnostics do not yet explain the
   successful computed runs at `k=1,2`.

## Recommendation

Do both follow-up tracks, but do them with the right interpretation.

### Track A: Retarget the proof, not by wishful weakening, but by sharpening

A computational mathematician would not simply loosen the theorem until the
existing negative margins become acceptable. The right move is to replace the
current coarse sufficient conditions by sharper, more local, more a posteriori
conditions that better match the assembled discrete solver.

Recommended proof direction:

- keep the current mesh-uniform Brezzi-style theorem as a conditional
  sufficient regime, not the headline explanation of the active runs;
- replace global worst-case trace and coupling bounds by cellwise, weighted, or
  iterate-local bounds where possible;
- use coefficient-dependent or iterate-centered norms rather than fixed
  diagonal margins when the current iterate is far less hostile than the worst
  admissible state;
- prefer an a posteriori assembled-discrete Jacobian nonsingularity or
  inf-sup criterion over a purely global `gamma > B` route when the matrix data
  can support it;
- in Phase 4b, target a local contraction or damped-Newton result first, and
  treat classical Newton-Kantorovich with a clean `h_0 <= 1/2` discriminant as
  a stronger special case rather than the only acceptable theorem form.

Interpretation:

- the successful `k=1,2` runs suggest the solver may be operating in a
  numerically stable local regime that the current margin proxies do not yet
  capture;
- the next theorem task is therefore to explain that regime more sharply, not
  to declare the current negative proxy margins “good enough”.

### Track B: Pivot back to Gate 2 for a manuscript-window backend path

The dense `k=3` failures are explicitly `resource-limit failure`, which routes
back to Gate 2 rather than to `tau`.

Recommended backend order:

1. try `multiphenicsx` sparse-direct for the manufactured `k=3` window without
   dense fallback, because it stays closest to the current checked backend and
   direct-solve manuscript story;
2. if sparse-direct is still too costly or unstable, benchmark the supported
   reference-backend iterative GMRES + fieldsplit route on the same
   manufactured `k=3` window and record time, memory, and Krylov diagnostics;
3. if the supported iterative route still does not carry `k=3`, reopen the
   `fenicsx-pctools` split/preconditioner prototype as the next performance
   track item.

Interpretation:

- do not spend more dense runs on policy discrimination at `k=3` until at least
  one supported backend can actually carry that window;
- the next computational objective is not a new regularization control, but a
  reproducible backend/preconditioner path that reaches manuscript-scale
  `k=3`.

## Practical order of work

Recommended near-term sequence:

1. keep Gate 3 formally open;
2. start the Gate 2 follow-up backend experiments needed to carry `k=3`;
3. in parallel, begin pre-Phase-4 theorem sharpening notes so the proof target
   is ready once a manuscript policy is selected;
4. only after a `k=3`-capable route exists and the policy table is updated
   should the repo make a formal manuscript policy selection and open Phase 4
   proper.

## Bottom line

The right move is “both,” but with discipline:

- sharpen the theorem to match the computed local regime;
- reopen the backend/preconditioning route so the manuscript window can be run
  at `k=3`;
- do **not** introduce `tau` on the basis of the current evidence; and
- do **not** treat the present coarse theorem margins as the final language of
  the solver if the computations are already showing they are too pessimistic.
