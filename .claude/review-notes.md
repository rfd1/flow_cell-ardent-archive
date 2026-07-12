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
- **Purpose pattern (default):** _(not yet captured — fill on the first run)_
- **Page / length limit:** none enforced (journal has no hard page cap).
- **Build / output caveats:** builds via `./scripts/build_paper.sh {file}` →
  `artifacts/papers/{docname}.pdf` (`LATEX_OUT_DIR` defaults to `artifacts/papers`).
  Equivalent Make targets: `make latex` (manuscript), `make latex-si` (SI). The §7 render
  gate needs `pdftotext` (poppler-utils); the build needs `pdflatex`+`bibtex`. Canonical
  sources: `latex/manuscript_tipm.tex`, `latex/supplementary_information.tex`,
  `latex/references.bib`, `SUBMISSION_CHECKLIST.md`. Treat old `papers/flow-cell-1d/…`
  paths as stale unless the user confirms a separate checkout is in scope.
- **Standing structural decisions:** _(none captured yet)_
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
| _(none captured yet)_ | | | |

## Open questions (deferred, multi-run)

- _(none yet)_
