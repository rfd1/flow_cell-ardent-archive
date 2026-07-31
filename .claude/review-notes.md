# Review notes (repo-specific facts captured by past review runs)

Repo-specific facts the `revise-for-review` skill captures so the *next* run turns a
question into a one-word confirm instead of a fresh interview. A review run reads this at
the start (skill Inputs / §0) and appends to it in §8, after you approve the ledger. This
file stays in this repo and is never distributed; portable lessons go to
`.claude/review-contributions.md` instead.

Organize by **document class** (headings match each class's `notes_ref` in
`review-config.yaml`), then the shared sections at the end.

<!-- Provenance dates are allowed here (internal knowledge file). Tag each fact with the
     run/date that established it. Seeded 2026-07-12 during onboarding. -->

## manuscript

- **Audience / target venue:** Transport in Porous Media (Springer). Active submission
  target per `AGENTS.md` §8.
- **Purpose pattern (default):** (i) model + apparatus, (ii) 2D→1D reduction,
  (iii) expanded mixed FEM + frozen-linearization well-posedness with measured
  certificates, (iv) constructed closures discharging the assumptions,
  (v) calibration to flow-cell data. _(Captured 2026-07-12, first run.)_
- **Page / length limit:** none enforced (journal has no hard page cap).
- **Build / output caveats:** builds via `./scripts/build_paper.sh {file}` →
  `artifacts/papers/{docname}.pdf` (`LATEX_OUT_DIR` defaults to `artifacts/papers`).
  Equivalent Make targets: `make latex` (manuscript), `make latex-si` (SI). The §7 render
  gate needs `pdftotext` (poppler-utils); the build needs `pdflatex`+`bibtex`.
  When regenerating artifacts mid-revision (manuscript uncompilable or its numbers still
  stale), run `FORCE=1 RUN_LATEX=0 RUN_VERIFY=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh`
  — the script's default latex+verify stages would otherwise fail spuriously (2026-07-12). Canonical
  sources: `submission/manuscript_tipm.tex`, `latex/supplementary_information.tex`,
  `submission/references.bib`, `SUBMISSION_CHECKLIST.md`. Treat old `papers/flow-cell-1d/…`
  and `latex/manuscript_tipm.tex` paths as stale unless the user confirms a separate checkout
  is in scope. The manuscript moved into the self-contained upload package `submission/`
  (2026-07-31): it compiles in place there, `make latex` copies the PDF to
  `artifacts/papers/`, and `submission/` carries flat copies of the two figures it
  includes, which `make verify-artifacts` compares byte for byte against
  `artifacts/figures/flow-cell-1d/`. The manuscript is
  `\documentclass[pdflatex,sn-basic,referee]{sn-jnl}` (2026-07-31): the class loads
  `geometry`, `natbib`, `hyperref` and `amsthm` and issues its own
  `\bibliographystyle`, so never add those to the preamble; theorem environments must
  be declared under `thmstyleone`/`thmstyletwo` with independent counters; tables use
  `booktabs` rules with `\caption`+`\label` above the `tabular`. `sn-jnl.cls` and
  `sn-basic.bst` are vendored beside the manuscript because they are not in TeX Live;
  their upstream source, versions and LPPL terms are under "Vendored template files" in
  `README.md`, and `sn-jnl.cls` is CR-only, so leave its line endings alone.
  `latex/references.bib` is a symlink to `submission/references.bib`, so documents under
  `latex/` resolve `\bibliography{references}` without `BIBINPUTS`; the build scripts still
  export it because the latexdiff build compiles out of a scratch directory.
  The upload manifest is `SUBMISSION_FILES` in the `Makefile`, and `make verify-artifacts`
  fails when it stops matching what the manuscript source needs, so a new `\includegraphics`
  has to be added there too.
  The SI is still `article`-class. `scripts/build_latexdiff.sh` hides the sibling
  `.bbl` during `latexdiff-vc --flatten`, which would otherwise inline it and emit
  `\csname \DIFadd{urlstyle}\endcsname` that does not compile.
- **Standing structural decisions:** (2026-07-12 run) Constitutive-closure
  hypotheses are ASSUMED once in the dimensional section (`ass:closures`,
  Section 2) and DERIVED in the scaled section — never
  re-assumed (user direction on Rob's comment 6). The two-phase operating
  regime is its own numbered assumption (`ass:regime`, placed before
  `ass:closures`; user direction 2026-07-12), so the displayed numbers are
  regime = 1, closures = 2, reference state = 3; always cite assumptions by
  label, never by displayed number (the humidity bound stays the displayed
  equation `eq:gas-mixture`). The outlet trace row is the ρ-coupled flux form
  `Θ̂ρ(Θ)N^N(1) − Θ̂N^W(1) = 0` (eq:36e; user decision 2026-07-12 REVERSING the
  earlier V_P(1) choice): V_P ∈ X_d has no continuous trace, so the outlet
  relation is imposed through the flux traces in S_h^d ⊂ H¹; the Θ-coupling
  lives in the `b_c` family (full problem c = ρ(Θ), frozen problem c = ρ̄),
  not in `a`, and Assumption `ass:reference` carries a trace-saturation gap
  (ρ̄ finite ⟺ s̄_Θ < 1; measured s_Θ ≈ 0.978, ρ̄ ≈ 4.4e2). Solver-level
  aids behind reported numbers must be DISCLOSED in the manuscript (Rob,
  2026-07-12): the calibration/sensitivity solves' single aid, the
  coarse-mesh warm-start retry (mesh continuation), is stated in
  `sec:solver`, with the note that the mesh-refinement study needs no such
  retry. The Jacobian-only outlet η-shift was REMOVED from the fit path
  (Rob, later 2026-07-12): it never rescued a stalled solve (the retry
  did), the mesh study always ran shift-free, and all fit/sensitivity
  conditions converge without it; the FlowCell adaptive machinery stays
  dormant for exploratory scripts. The
  displayed terminology is "regularization" (not "continuation"); the SI label
  `sec:si-continuation` stays frozen. Funding + Competing Interests are
  mandatory for Springer/TIPM and must never be deleted from
  "Statements and Declarations".
- **Standing structural decisions (round 2, 2026-07-12/13):** Section 5 is
  ordered closures, then solver, then mesh study: 5.1 "Constitutive
  closures" (self-motivated opening; the capillary pressure is implied by
  the regularized pair (λ_L, D)), 5.2 a single fused "Newton solution and
  linearization certificates" subsection with run-in `\paragraph` heads
  (Method / Saturation recovery / Measured certificates and admissibility
  margins), 5.3 "Mesh-refinement study"; the Kirchhoff-inverse table
  construction lives in SI Section S1. Solver-only requirements are stated
  honestly as DISTINCT from the assumptions: the well-posedness analysis
  uses only `ass:closures`, while the Newton assemblies additionally need
  the mobility derivatives bounded up to the wet end (D enters the
  Jacobian only through the value Ψ′ = Λ^W/(νD)); never claim the solver
  needs "exactly" the assumed regularity. The SI keeps a local shorthand
  where it is heavily used even when the main text drops it (θ = 1 − s
  stays in the SI S2 asymptotics; the main text spells out 1 − s). The
  linearization-comparison material (Newton decomposition, Weyl/Banach,
  the frozen-iteration error map `eq:frozen-error-map`) is MAIN TEXT at
  the end of the FEM section, not a remark, and the paragraph leads with
  how the work compares the two linearizations (Rob, 2026-07-13).
- **Standing structural decisions (round 3, 2026-07-13, Rob):** The headline story
  is the calibrated model→measurement chain (2D model → symmetry reduction →
  expanded mixed FEM → two-parameter fit, residuals 6.57%/5.92%); the abstract and
  Article Highlights lead with physics/calibration, and the singular-value highlight
  bullet was replaced by the fit-result bullet. This SUPERSEDES the round-2 emphasis
  on the measured certificates as a headline item. The certificate thread is stated
  ONCE: one condensed paragraph at the end of the FEM section (decomposition
  `A₁ = A₀ + E` plus the error map `eq:frozen-error-map`, with Weyl/Banach cited as
  standard rather than derived) plus exactly one quantitative sentence in 5.2
  (measured ϱ range 115–125 per Table S1, not the looser "110–130"); the full
  interpretation and tables live in SI S1. This SUPERSEDES the round-2 decision that
  the linearization-comparison material is a full main-text passage leading with the
  comparison. The Lemma 1 (symmetry) proof lives in SI S3 as an UNNUMBERED
  `\begin{proof}[Proof of Lemma 1 of the main text]` right after `lem:dyadic-density`
  (unnumbered so the typed "Supplementary Lemma S3" reference in the main text stays
  correct); the main text keeps the statement plus a 3–4-sentence sketch. The
  two-sided-bound remark (`rem:two-sided`, `eq:barsh`) was folded into two sentences
  of prose after `ass:reference`; the manuscript now has no remark environments.
  SI policy is move-don't-copy, so every piece of content has exactly one home: the
  E₂ definition and rate-fit model live in main 5.3 (SI S1 points to them), the
  dry-nitrogen budget-identity derivation lives in the SI S1 mass-conservation
  passage, and the dry-end cap construction lives in SI S2 beside the admissibility
  discussion. latexdiff readability vs `bd1104e` is explicitly NOT a goal for this
  round; co-authors get the change memo
  `tasks/memo-tipm-simplification-coauthors-2026-07.md` instead. The Introduction
  KEEPS its full method preview (Rob declined to compress it). Word-target note:
  the round aimed for 7,000–7,500 source words; the achieved floor is ≈8,260
  because the retained mandates (Method-paragraph disclosures, admissibility
  numbers tied to `ass:reference`, intro preview, Declarations) plus the genuinely
  new round-1/2 content bound it; deeper cuts need Aggressive-tier moves Rob
  declined (Sec 3/4 restructure). Round-2 decisions that STILL STAND: Section 5
  ordering (closures → solver → mesh study) with the fused 5.2 and run-in
  `\paragraph` heads; solver-only requirements stated as distinct from the
  well-posedness assumptions; the SI-local θ = 1 − s shorthand; and all round-1
  mandates (disclosures, ρ-coupled trace row, regularization terminology,
  Funding/Competing-Interests).
- **House style (Rob, 2026-07-12):** a `$$…$$`/display equation may open
  mid-sentence; the sentence's punctuation is set at the end of the
  mathematics, inside the display (e.g. `…\lambda_G(\Psi(\Pi-P)).$$`). The
  vendored linter's `inline-display` rule only covers `.md` files, so this
  is swept by judgment in `.tex`.
- **Recurring P7 corrections:** keep calibration distinct from validation,
  self-convergence distinct from a proof, and singular-value diagnostics distinct from
  nonlinear guarantees (AGENTS.md §8). Every number/figure/table value must trace to
  code, data, or artifact provenance.

## note

- **Audience:** internal engineering co-workers (`internal-engineering`). These are the
  theory/implementation notes (`relative_mobility_theory_note.tex`,
  `kirchhoff_inverse_implementation_note.tex`) — derivations and implementation records,
  not journal-facing prose.
- **Build / output caveats:** same build/output as the manuscript class
  (`./scripts/build_paper.sh {file}` → `artifacts/papers/{docname}.pdf`).
- **Standing structural decisions:** the notes are the derivation truth-source that the
  manuscript defers to (see the truth-source hierarchy in `CLAUDE.md`).

## Shared facts and process rules

- _(workflow rules the user makes permanent land here, each with the date established)_

## Parameter truth-sources

A contested parameter resolved in a past run records its ground-truth `file:line` here,
so §4 verifies against the record instead of re-deriving the question.

| Symbol / quantity | Truth source (file:line) | Value / note | Resolved |
|---|---|---|---|
| Gas balance form (dry N₂) | `src/flowcell_1d/flow_cell.py` `_express_in_variational_form_kirchhoff` | source `(P_feed+P_gw−P)`, weight `(P−P_gw)λ_G K`; frozen reaction weight ≡ 1 (no μ̄) | 2026-07-12 |
| Fit values K*, Q_π* | `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-capped-vgm-*-relative-w10-final.json` | K*=0.72876, Q_π*=0.71860, objective 0.71570 | 2026-07-12 |
| Manuscript inline fit phrasings | `scripts/verify_manuscript_artifacts.py` `FIT_VALUE_PATTERNS` | pins "K^\star=", "\mathcal{Q}_\pi^\star=", "gas term in \eqref{eq:81}", "water term is", "objective value is" — do not reword | 2026-07-12 |
| Admissibility table contract | `scripts/verify_manuscript_artifacts.py` `ADMISSIBILITY_ROW_RE` | 8 columns (defect column removed with the dry switch); fixtures mirror it | 2026-07-12 |

## Open questions (deferred, multi-run)

- _(none yet)_
