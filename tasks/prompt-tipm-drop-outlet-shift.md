Drop the outlet Jacobian eta-shift from the parameter-identification path: the
mesh-continuation retry becomes the only solver-level aid. Enter plan mode, verify
everything below against the sources, present the plan, then execute after approval.

## The decision (user-made) and the evidence behind it

The 2026-07-12 trace-row revert (commits "Revert the outlet trace row to the
rho-coupled flux form" and "Present the rho-coupled outlet trace row and regenerate
all numbers", both unpushed on `main`) left the calibration/legacy/sensitivity
harnesses running with a Jacobian-only outlet shift η·V_P(1)·V̂_P(1), η adapted in
[1e-4, 1e-3] (via `nu_fixed = DEFAULT_OUTLET_REGULARIZATION = 1e-4`), plus a new
mesh-continuation retry. Rob has decided to drop the shift. Evidence (measured in
that session; re-verify what is cheap, trust the rest):

- The mesh-refinement study (every σ/admissibility/rate number in the paper) already
  runs with the shift identically zero.
- When a fit solve stalled WITH the shift active (k_yy_scale=0.6656, k=3, r=4, cold),
  the shift did not rescue it (best residual 1.2e-2 with η ramped to 1e-3); the
  mesh-continuation warm start did.
- With the shift disabled outright (`nu_fixed=0.0`, same construction as the refit's
  `_solve_outlet` otherwise), all 9 of {k_yy_scale 0.6656, 0.72876, 0.878} ×
  {p_w 63.5, 42, 21.75 psig} converge: 6 cold (8–25 s), 3 via the retry (always the
  p_w=42 condition, 1 warm outer iteration each). With `nu_fixed=0` the solver takes
  the plain `_solve_with_outer_iteration` path — the same one the mesh study uses —
  and the retry catches its AssertionError; this exact path was what the 3×3 test
  exercised.
- The shift never entered the residual, and acceptance always required the residual
  of the unmodified system < 1e-6, so converged states are solutions of the same
  discrete system either way; the fit must land on the same printed values.

## Read first (in order)

1. `tasks/prompt-tipm-trace-row-revert.md` and the "## Addendum (2026-07-12, later
   session)" of `tasks/todo-tipm-dry-form-and-review.md` — full context of the
   trace-row revert, including the regularization disposition being superseded here.
2. `git log -2` (full messages) — the two unpushed commits this change amends.
3. `git diff -- latex/ .claude/` — **Rob may have uncommitted edits in flight** (he
   is reviewing the latexdiff as you work). His edits to manuscript lines 1–735 are
   locked and must be committed unmodified, exactly as in the trace-row session.
4. Code sites:
   - `experiments/compare_to_flow_cell/run_relative_bounded_refit.py` —
     `DEFAULT_OUTLET_REGULARIZATION = 1.0e-4` (~line 53) and `_solve_outlet`
     (`nu_fixed=...`, plus the mesh-continuation retry added 2026-07-12).
   - `experiments/compare_to_flow_cell/run_legacy_1d.py` — its own
     `DEFAULT_OUTLET_REGULARIZATION` definition/import (verify where it comes from)
     and `build_solver`/retry.
   - `scripts/run_regularization_sensitivity.py` — same (verify its constant's
     origin).
   - `src/flowcell_1d/flow_cell.py` — `nu_fixed` → `boundary_stabilization_delta`
     wiring (~lines 308–345), `_compile_jacobian_regularization` (the (V_P,V_P)
     outlet term), `_solve_with_adaptive_outlet_regularized_newton`,
     `_solve_with_outer_iteration`, `solve_iteratively` dispatch.
5. `latex/manuscript_tipm.tex` `sec:solver` — the two-aids disclosure paragraph
   (begins "The calibration solves of Section...use the same Newton method with two
   solver-level aids."). Lines 1–735 are Rob's and locked.
6. `AGENTS.md` §7–8 and `CLAUDE.md` (gates, honesty, truth-source hierarchy).

## Hard constraints

- `latex/manuscript_tipm.tex` lines 1–735: locked (surface inconsistencies, do not
  edit). Rob's uncommitted edits anywhere belong to the change set unmodified.
- Pinned verifier contracts stay (FIT_VALUE_PATTERNS phrasings, `eq:81`, Table-1 row
  labels, 8-column admissibility format, `sec:si-continuation`).
- **Stop rule:** the fit MUST reproduce the printed values exactly
  (K\*=0.72876, Q_π\*=0.71860, gas 0.06565, water 0.05916, objective 0.71570,
  residuals 6.57%/5.92%, signed residuals unchanged) and the sensitivity table must
  be unchanged at printed precision with all variants converged (s_ℓ=0.999 still
  rejected by the inverse certificate). Any printed-precision drift, any
  non-convergent condition, or a retry that fails ⇒ STOP and report before touching
  prose.

## Scope

**Code (amend the existing code commit):**
- Remove the shift from the three harnesses: `nu_fixed=0.0` (or drop the argument —
  pick one convention and justify; note `nu_fixed` also feeds the reported
  IterationControls `nu`, so check nothing else consumes it).
- Decide and justify what happens to `DEFAULT_OUTLET_REGULARIZATION` at each
  definition site (delete vs set 0 vs leave with a comment). Grep for remaining
  users.
- The FlowCell adaptive machinery itself (`_solve_with_adaptive_outlet_...`,
  `_compile_jacobian_regularization`'s η term, `outlet_regularization_shift`)
  presumably stays dormant rather than being deleted — verify no remaining caller
  activates it (grep `boundary_stabilization_delta`, `nu_fixed` across src/, scripts/,
  experiments/, tests/; note `flow_cell_petsc.py` is a separate solver with
  similarly-named knobs — out of scope). If you instead propose deleting it, that is
  a bigger surgery; present the tradeoff in the plan.
- Consider adding a one-line printed notice when the mesh-continuation retry fires
  (it is currently silent, so logs cannot show which solves needed it). Recommended.
- Tests: `pytest tests/unit -q`, `pytest tests/integration/test_frozen_picard_jacobian.py -q`,
  `pytest --collect-only -q`. Grep tests for anything asserting the shift/adaptive
  path on this solver (the `test_adaptive_outlet_regularization_history` test
  exercises the petsc twin, not this path — verify).

**Validation (background):** rerun the fit + sensitivity stages only:
`FORCE=1 RUN_CONVERGENCE=0 RUN_TRANSFORM=0 RUN_MODEL_SELECTION=0 RUN_PARAMID=1
RUN_SENSITIVITY=1 RUN_LATEX=0 RUN_VERIFY=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh`
(~45–60 min). The convergence-stage artifacts are untouched by this change (δ was
already 0 there) — do NOT regenerate them. Apply the stop rule above to the outputs.

**Manuscript (amend the existing docs commit; ≥736 only):**
- Shrink the `sec:solver` two-aids paragraph to the single remaining aid, e.g.: the
  calibration solves of Section~\ref{sec:parameter-identification} and the
  sensitivity re-solves use the same Newton method; a cold solve that stalls is
  retried from the converged solution of the same discrete system two refinement
  levels coarser, interpolated as the initial iterate -- the same mesh continuation
  used across the refinement sequences; the mesh-refinement study needs no such
  retry. Match Rob's current wording conventions in the section; keep it minimal.
- Sweep for any other mention of the shift (there should be none outside that
  paragraph; verify with grep for "shift" ≥736).
- Rendered-PDF check: the η-shift sentence gone, the retry sentence present.

**Housekeeping:**
- `.claude/review-notes.md`: the standing-decision entry currently says the
  disclosed aids are the η-shift AND the retry — rewrite for retry-only (keep the
  DISCLOSURE principle itself; keep Rob's other edits).
- Memory `~/.claude/projects/-workspace-flowcell/memory/tipm-dry-gas-conventions.md`:
  the trace-row bullet says "the (V_P,V_P) Jacobian η-shift is unchanged" — update to
  record that the fit path now runs shift-free with the retry as the only aid.
- Append the outcome to the "## Addendum" of `tasks/todo-tipm-dry-form-and-review.md`.

**Gates (as applicable per amended commit):** `pytest tests/unit -q`, the
integration test, `pytest --collect-only -q`, `make verify-artifacts` (71 checks),
`make latex` + `make latex-si` (0 undefined refs), style linter
(`python3 .claude/skills/revise-for-review/scripts/style_lint.py latex/manuscript_tipm.tex
latex/supplementary_information.tex --rules .claude/lint/rules.json --baseline
.claude/lint/baseline.txt --no-baseline --review`), `git diff --check` (scoped: two
pre-existing trailing-whitespace lines in Rob's region, 464/726 at the time of
writing, are his), pdftotext anchors, then rebuild the manuscript latexdiff:
`make latexdiff LATEXDIFF_BASE=bd1104e` (SI latexdiff only if the SI changed —
it should not).

**Commits:** amend the two existing unpushed commits (code changes → the "Revert the
outlet trace row..." commit; manuscript/artifacts/review-notes → the "Present the
rho-coupled outlet trace row..." commit), updating both messages' regularization
paragraphs to the retry-only story. Verify with `git status`/`git log` that they are
still unpushed and adjacent at HEAD before amending; if Rob has added commits in
between, fall back to a new commit and say so. Both messages end with the executing
agent's Co-Authored-By attribution.

If anything contradicts this prompt (a fit value that moves at printed precision, a
solve the retry cannot rescue, a caller that still needs the shift), surface it in
the plan or stop and report — do not silently adapt.
