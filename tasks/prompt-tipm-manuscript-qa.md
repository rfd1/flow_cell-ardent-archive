You are picking up after a completed working session in `/workspace-flowcell` (the TIPM
manuscript repo). Your job this session: answer Rob's questions about the changes made to
`latex/manuscript_tipm.tex` and `latex/supplementary_information.tex` in that session —
explain, justify, or reconsider specific edits. Do NOT redo work, re-run pipelines, or edit
anything unless Rob asks.

**What happened (three commits on `main`, unpushed; the base is Rob's review commit
`f7a8cc7`, and the send-out/latexdiff base is `bd1104e`):**

1. `a348f67` — switched the code (`src/flowcell_1d/flow_cell.py`) from the humid-gas to the
   exact dry-N₂ gas balance: affine source `(P_feed + P_gw − P)` (= manuscript `P₊ − P`),
   gas weight `(P − P_gw)·λ_G·K_yy` (= `Λ_G^N`), frozen reaction weight exactly 1 (μ̄
   deleted), bd1104e observable prefactors restored
   (`Ug_out = P_atm/(P_atm−P_gw)·∫Ug`, `Ul_out = ∫(Ul − P_gw/(P_atm−P_gw)·Ug)`). The dry
   budget is now exact by construction; the humid budget is a derived diagnostic. Dead
   humid well-posedness helpers were retired.
2. `c0de4bc` — regenerated all artifacts on the new code (refit K\*=0.72876 (+2.5%),
   Q_π\*=0.71860 (−2.7%), objective 0.71570; residuals 6.57% gas / 5.92% water), rewrote
   manuscript + SI to the dry form, resolved all 12 of Rob's `\comment{}` markers, updated
   the verifier contract (admissibility table now 8 columns; defect column dropped), and
   rebuilt latexdiff PDFs vs `bd1104e` for BOTH documents.
3. `eb2b602` — reworded two intro claims that implicitly leaned on the superseded draft
   ("carries no compositional modeling step", "an exact discrete formulation") and captured
   the lesson as CORE-CANDIDATE `no-implicit-contrast-with-prior-draft` in
   `.claude/review-contributions.md`.

**Read these before answering (in order):**

1. `tasks/todo-tipm-dry-form-and-review.md` — the executed spec, including its
   "## Review (executed 2026-07-12)" section (gates, deviations, findings). Authoritative.
2. `git log -3` (full messages) and `git diff f7a8cc7..HEAD -- latex/` — the actual edits
   Rob will ask about, with the decisions documented in the commit messages.
3. `.claude/review-notes.md` — captured repo facts (purpose pattern, standing structural
   decisions, parameter truth-sources).
4. Memory: `~/.claude/projects/-workspace-flowcell/memory/` (dry-gas conventions,
   verifier contracts).
5. `CLAUDE.md` + `AGENTS.md` §7–8 — truth-source hierarchy, house style, honesty rules.

**Decisions and facts you will likely be asked about (all user-approved or
adversarially verified during the session):**

- Dry form chosen on the merits: it is the exact nitrogen balance under the stated
  physics, kills the −2.5% quantified-neglect narrative, and makes the frozen reaction
  weight 1 (simplifying Assumption 2 and SI Lemma S3). The outlet trace row eq:36e KEPT
  the division-free `V_P(1)` form, now justified by nondegeneracy (Λ^W(1)=ν>0, whereas the
  ρ(Θ)-row carries λ_G(s_Θ)→0 in its denominator where the computed outlet states live).
- Assumption 1 (`ass:closures`) moved to Section 2 as primitive hypotheses on λ_G, λ_L,
  p_c (Rob's direction: assume in the dimensional section, derive in the scaled section).
  Section 3 derives, inline at the definition sites: Λ^W bounded below on [0,1], Φ strictly
  increasing with bounded Ψ′ on Φ(I_s), and Λ_G^N>0.
- Because that restructure made `p_c ∈ C²((0,1])` with `p_c′<0 on (0,1]` a primitive and
  the raw VGM law violates it at s=1, Section 5 now exhibits the regularized closure's
  capillary pressure `p_c(s) := ∫_s^1 D(σ)/λ_L(σ) dσ` and discharges the clause (the
  additive constant below s_ℓ is immaterial; only p_c′ enters the model).
- Adversarial-review corrections (verify via code before defending): the junction
  curvature (D^VGM)″(s_ℓ) is 4.240e4 at the manuscript baseline R = p_e/p_out = 0.0977054
  (`VGM_Expressions(R=0.0977054, m=0.59, a=0.5, b=0.5).junction_curvatures()` →
  (1204.075, 42403.125)); the previously quoted 3.863e3 came from the legacy class default
  R=0.0089, so M₂=10000 CAPS the diffusion curvature ~4.2× below its junction value (both
  docs reworded accordingly). The E_h enumeration in rem:newton-decomposition gained the
  affine-factor block (∂_P of (P−P_G^w), proportional to λ_G itself) and dropped the
  spurious D′ (D enters only through the value Ψ′=Λ^W/(νD)). The Discussion's membrane
  term gained its p_G^w offset. Strict monotonicity of both constructed closure pieces is
  stated with code-verified witnesses (cap quadratic factor ≥ 3c₃ ≈ 2.04 > 0 from
  `capped_raw_vgm_certificate`; wet-end ℓ′ > 13 on [s_ℓ,1]).
- Honest new measurement: at (d,N₀,j)=(4,8,3) the recovered max saturation reaches 1.0 in
  double precision and the dense-sampled gas floor underflows to zero (the finer (4,8,4)
  recovers a nonzero floor); both docs state the certificate there rests on the directly
  measured σ_min(A₀)>0.
- Rate story: d=1 flux self-convergence rates cleaned up under the dry form (1.076→1.001,
  1.059→0.999); the d=3 gas-flux table entries remain `--‡` = "wide-interval consistency
  diagnostic" (fit CI ±1.68–2.24, R²<0.9, finest differences residual-scale: consistent
  with convergence, but no quotable rate — this phrasing was explained to Rob already).
- Verifier contracts pinned — do not reword: FIT_VALUE_PATTERNS inline phrasings
  ("K^\star=", "\mathcal{Q}_\pi^\star=", "gas term in \eqref{eq:81} is", "water term is",
  "objective value is"), Table-1 row labels, the 8-column admissibility row format, and
  the frozen label `sec:si-continuation` (displayed terminology is "regularization").
- The comment-8 passage (elliptic-regularity citations: Gröger 1989, Dauge 1992,
  Haller-Dintelmann et al.) is byte-identical to Rob's commit; only its marker was removed,
  per his instruction. The rationale (pre-empting the mixed Dirichlet–Neumann/global-C¹
  objection without claiming a proof) was delivered to him in chat.

**How to work:** verify against the actual files/CSVs/code before asserting anything
(truth-source hierarchy in `CLAUDE.md`); quote `file:line`; push back per `AGENTS.md` §7
when a premise is unsupported; don't edit or commit unless asked. If Rob asks for an edit,
run the gates `AGENTS.md` §8 requires for the touched surface (style linter, `make latex` /
`make latex-si`, `make verify-artifacts`, latexdiff vs `bd1104e` when the docs change)
before reporting done.

After reading, confirm readiness in a few sentences and wait for Rob's questions.
