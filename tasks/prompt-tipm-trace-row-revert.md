Revert the outlet trace row to the paper's original flux-based form, in both the code and
the documents. Enter plan mode, verify everything below against the sources, present the
plan, then execute after approval.

## The decision (user-made; supersedes an earlier decision — do not re-litigate)

The 2026-07-12 dry-N₂ revision kept the code's outlet trace row
(eq:36e: `Θ̂ K Λ^W(P_out,Θ) V_P(1) − Θ̂ N^W(1) = 0`), justified by wet-end nondegeneracy.
Rob has now rejected that hybrid: **$V_P \in \mathcal{X}_d$ is an $L^2$-type expanded
variable and has no trace in the continuous setting**, so $V_P(1)$ is meaningful only
discretely — and the whole point of reformulating the outlet condition was to impose it
through quantities that DO have traces, the fluxes $N^\mathrm{N}, N^\mathrm{W} \in
S_h^d \subset H^1(0,1)$. Therefore: change the CODE (and the manuscript from line 736 on,
and the SI) to the paper's original ρ-coupled row,
`Θ̂ ρ(Θ) N^\mathrm{N}(1) − Θ̂ N^\mathrm{W}(1) = 0`, as at the send-out commit `bd1104e`.

Everything that praised the V_P(1) form (the "uniformly nondegenerate at the wet end"
note in the manuscript, the trace-row bullets in
`~/.claude/projects/-workspace-flowcell/memory/tipm-dry-gas-conventions.md` and in
`.claude/review-notes.md`, the todo's review section) is superseded — update those
records at the end; do not treat them as constraints.

## Read first (in order)

1. `tasks/prompt-tipm-manuscript-qa.md` — full context of the completed dry-N₂ session
   (commits `a348f67`, `c0de4bc`, `eb2b602`; conventions; pinned verifier contracts).
2. `git diff -- latex/manuscript_tipm.tex` — **Rob's uncommitted edits to lines 1–733.**
   He has already fixed everything before the FEM section (which starts at line 736,
   `\section{Expanded Mixed Finite Element Method}`). Learn his current conventions
   (how ρ is defined/worded around eq:23b and eq:rho-def) and MATCH them.
3. `git show bd1104e:latex/manuscript_tipm.tex` — the reference for the ρ-form discrete
   section (eqs:36 block ~788–810, b_c ~843–846, a-form ~831–838, discrete-a0 ~888–897,
   the assumption prose ~870–885) — BUT note it predates the dry form: you must merge
   "bd1104e trace structure" with "current dry-form weights" (unit reaction weight,
   Λ_G^N, no μ̄). Also `git show bd1104e:latex/supplementary_information.tex` for the
   kernel-stability lemma's original structure.
4. `src/flowcell_1d/flow_cell.py` — `_express_in_variational_form_kirchhoff` (trace row
   currently `hat_theta*(Ul - self.K_yy*lambda_w_theta*Vp)*self.dGt`), its `_frozen`
   twin (`trace_weight_frozen`), and `_express_in_variational_form_ps` (row with
   `lm_l__bar_T`). **There is no code reference for the ρ-row — the code has had the
   V_P(1) form since before `bd1104e`. You implement it fresh, deriving signs from the
   manuscript equations (use the existing row's sign pattern as the anchor), not by guessing.**
5. `AGENTS.md` §7–8 and `CLAUDE.md` (gates, honesty, truth-source hierarchy).

## Hard constraints

- **`latex/manuscript_tipm.tex`: lines 1–735 are Rob's and must not be edited.** If
  something there looks inconsistent with the reverted form, surface it in your report;
  do not fix it. His uncommitted edits (and his `.claude/review-notes.md` edit) belong to
  this change set — include them in the docs commit unmodified.
- SI, code, tests, scripts: unrestricted.
- Pinned verifier contracts stay: `FIT_VALUE_PATTERNS` phrasings ("K^\star=",
  "\mathcal{Q}_\pi^\star=", "gas term in \eqref{eq:81} is", "water term is",
  "objective value is"), the `eq:81` label, Table-1 row labels, the 8-column
  admissibility row format, frozen label `sec:si-continuation`.
- The elliptic-regularity passage (< line 736 anyway) stays untouched.

## Scope of the change

**Code (`src/flowcell_1d/flow_cell.py`), commit 1 with tests:**
- Full Kirchhoff row: replace the V_P trace row with the ρ-form. In code variables
  ρ(Θ) = `lambda_w_theta / ((self.P_atm - self.P_gw) * lmgbar(saturation_out))`
  (manuscript ρ = Λ^W(s_Θ) / ((P_out − P_G^w) λ_G(s_Θ)); `P_out = P_atm` in the scaled
  code). Derive the assembled row's sign from eq:23b + the current row.
- Frozen twin: freeze the whole ratio at the trace anchor,
  ρ̄ = `get_lambda_w(self.s0_trace) / ((P_atm − P_gw) * get_lmgbar(self.s0_trace))`;
  the frozen Θ-row is then linear (this is exactly the `b_c` family with c = ρ̄ — the
  SI's inf-sup lemma is already uniform in c for this reason).
- Pressure–saturation twin: same change (`lm_l__bar_T`-based row).
- **Must-inspect:** the adaptive outlet-regularization machinery
  (`_set_outlet_regularization_shift` and wherever the shift enters the trace row) —
  adapt it to the new row deliberately, and say how.
- Diagnostics: the manuscript will need the measured finiteness of ρ̄ (λ_G(s_Θ) > 0 at
  the outlet). `admissibility_diagnostics` already reports `trace_saturation_min/max`;
  add a measured frozen-trace-ratio (or trace-weight) entry if the manuscript claims one.
- Tests: `tests/integration/test_frozen_picard_jacobian.py` must still pass (F0 ≡ F at
  the freeze state; Banach certificate; dry budget exact; observable identities are
  trace-row-independent but confirm). Grep tests for any trace-row-form assertions.
- **Numerical risk is real:** ρ carries λ_G(s_Θ) in the denominator and the computed
  outlet saturations sit near 0.98. If the solver fails, iteration counts blow up, or
  observables move >10%, STOP and report before touching prose.

**Artifacts (background):** full regeneration
(`FORCE=1 RUN_LATEX=0 RUN_VERIFY=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh`)
— the discrete system changed, so every σ/admissibility/rate/fit number moves again.
Snapshot the current fit values first; same >10% stop rule (current: K\*=0.72876,
Q_π\*=0.71860, objective 0.71570).

**Manuscript (lines ≥ 736 only), commit 2:**
- eqs:36e → the ρ-form (dry variables: N^N, unit reaction weight — merge with bd1104e's
  structure, do not resurrect μ̄ or humid Λ_G).
- Replace the current "Note that … uniformly nondegenerate at the wet end" paragraph:
  it argues for the abandoned form. Keep Rob's original comment-10 discipline (minimal
  prose, "Note that…" style). Be honest about the new form's requirement: ρ(Θ) is finite
  iff λ_G(s_Θ) > 0, i.e. the outlet trace saturation stays strictly below 1; state that
  this is measured (computed outlet trace saturations ≈ 0.98, away from the saturated
  inlet) rather than hiding it.
- eqs:standard-form / a-form / b_c wiring: the Θ-coupling moves OUT of `a` (drop the
  trace term from the a-form and from eq:discrete-a0) and INTO the `b_c` family — the
  frozen problem uses c = ρ̄ (this is why the general-c inf-sup family exists; make the
  text say so). Check every downstream reference to `b_0` vs `b_c`.
- Assumption 2 (`ass:reference`): the frozen outlet ratio ρ̄ must be assumed positive
  and finite (equivalently a trace-saturation gap); bd1104e's assumption prose is the
  reference. Keep the current coefficient floors and the c_G ⇒ pressure-gap sentence.
- rem:newton-decomposition: the E_h enumeration's trace entry becomes the derivative of
  ρ(Θ) in the trace row (replacing the derivative of the outlet trace weight
  Λ^W(Ψ(Θ−P_out))). Keep the affine-factor block and the no-D′ statement from the
  adversarial-review fix.
- Certificates/mesh-study prose ≥736 that mentions the trace weight: sweep and update.
- Refresh all numbers from the regenerated artifacts (verify-artifacts drives the inline
  fit values; regenerate the two SI tables from the CSVs as before — see the todo's
  review section for the procedure and the (4,8,3) zero-floor reporting pattern; re-check
  whether that phenomenon persists under the new trace row and report what you find).

**SI:**
- Kernel-stability lemma (Lemma S3) and the theorem proof: revert to the bd1104e
  structure (no trace term in a_{0,h}; Θ eliminated through the b-side with the c-family
  inf-sup), keeping the dry-form weights from the current version. Lemma S2 (already the
  c-family) likely needs little change — verify rather than assume.
- σ/admissibility/rate/sensitivity numbers: regenerate.

**Gates (both commits as applicable):** `pytest tests/unit -q`, the integration test,
`pytest --collect-only -q`, `make verify-artifacts`, `make latex`, `make latex-si`
(0 undefined refs), style linter on both docs, `git diff --check`, and a rendered-PDF
check (pdftotext prose anchors) that the new trace-row note is present and the
"uniformly nondegenerate" note is gone.

**Final step (after all edits and gates, as the closing deliverable):** rebuild the
latexdiff of the finished documents against the original send-out commit
`bd1104e70b16ab0e402ac2320a4a70e4bc4b4ee1` (short: `bd1104e`; verify with
`git rev-parse bd1104e`):
`make latexdiff LATEXDIFF_BASE=bd1104e` (manuscript) and
`make latexdiff DOC=supplementary_information.tex LATEXDIFF_BASE=bd1104e` (SI).
Include both diff PDFs in the docs commit and point Rob at their paths
(`artifacts/papers/{manuscript_tipm,supplementary_information}-latexdiff.pdf`) in the
final report.

**Housekeeping:** update the trace-row statements in
`~/.claude/projects/-workspace-flowcell/memory/tipm-dry-gas-conventions.md`,
`.claude/review-notes.md` (standing structural decisions — read Rob's current edit
first), and append to the review section of `tasks/todo-tipm-dry-form-and-review.md`
that the trace-row decision was reversed and why (V_P has no continuous trace).

Both commits end with `Co-Authored-By: <the executing agent's attribution>`. If anything
you find contradicts this prompt (a sign convention that doesn't work out, a solver that
won't converge on the ρ-row, an anchor that moved), surface it in the plan or stop and
report — do not silently adapt.
