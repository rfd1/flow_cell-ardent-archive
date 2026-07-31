# CLAUDE.md — flow_cell

`AGENTS.md` is this repo's primary operating manual — read it first. This file adds the
**truth-source hierarchy** and **house-style** rules that the `revise-for-review` skill
reads on every run. Keep both in sync with `AGENTS.md` §8 (TIPM manuscript work).

## Truth-source hierarchy

When documents, code, and prose disagree, ground truth is (highest authority first):

1. **Python code and tests** under `src/flowcell_1d/` and `tests/` — the implementation.
2. **Generated data / artifacts** under `artifacts/` (figures, tables, simulation outputs
   with provenance), refreshed by `make update-artifacts` and checked by
   `make verify-artifacts`.
3. **Theory / implementation notes** (`latex/relative_mobility_theory_note.tex`,
   `latex/kirchhoff_inverse_implementation_note.tex`) — the derivations.
4. **Manuscript / SI prose** (`submission/manuscript_tipm.tex`,
   `latex/supplementary_information.tex`).

Every manuscript number, figure, table value, and quantitative claim must trace to code,
data, or artifact provenance (AGENTS.md §8). Canonical sources are the files above plus
`submission/references.bib` and `SUBMISSION_CHECKLIST.md`; treat old `papers/flow-cell-1d/…`
and `latex/manuscript_tipm.tex` paths as stale unless the user confirms a separate checkout
is in scope. `submission/` is the uploadable main-text package: manuscript, bibliography,
and flat figure copies at one level, compiled in place by `make latex`.

## House style (enforced by `revise-for-review` + `style_lint.py`)

These rules are swept on every review run, not only where a reviewer marked them.
Mechanical rules carry a `[linter rule-id]` and are checked by the vendored linter
(`.claude/skills/revise-for-review/scripts/style_lint.py`, with this repo's extra rules in
`.claude/lint/rules.json`); semantic rules (no tag) need human judgment.

### Portable typography (shipped CORE linter rules)

- No em-dashes in body text; recast or use a spaced en-dash. `[emdash-tex, emdash-md]`
- No `\!\cdot\!`; write a plain `\cdot` (add `\,` not `\!` if a symbol collides).
  `[cdot-kern]`
- A "not applicable" table cell is `N/A`, never a bare `---` (which renders as a banned
  em-dash). `[na-cell]`
- No `$$...$$` inline in a sentence or table cell; use `$...$` inline, reserve `$$...$$`
  for standalone display lines. `[inline-display]`
- No `^`/`_` with no base in `.md` math (`^\circ` alone breaks KaTeX); write Unicode units
  (`100 °C`). `[caret-no-base]`
- No non-native LaTeX macros in `.md` math: use `\boldsymbol`/`\mathbf`, `\dfrac`,
  `\mathrm`, `\text`, not `\bm` or local shorthands. `[md-pkg-macro]`
- `\sim` is for asymptotic/order-of-magnitude scaling; for "approximately a value" write
  `\approx` (or `\mathcal O(\cdot)`). `[sim-value, review-tier]`
- Prefer label-based cross-references (`\cref{eq:...}`) over typed numbers ("eq. (12)"),
  so renumbering can't silently break a citation. `[typed-eqref, review-tier]`
- "Is defined as" uses `\coloneqq` (or `:=`), never `\equiv`; reserve `\equiv` for an
  identity that holds for all values. `[equiv-def, review-tier]`

### Portable structure (semantic; swept, not linted)

- Lead every displayed equation/weak form with prose and define each symbol at first use
  (shipped CORE-1).
- Boundary conditions and case enumerations go in display equations or tables, not bullet
  lists (P6).
- No revision-history framing or "(added DATE)" blocks in document prose; write for a
  first-time reader (shipped CORE-3).

<!-- Repo-specific notation rules go below (add as review runs surface them). Each
     regex-catchable notation rule gets a [rule-id] here AND a matching entry in
     .claude/lint/rules.json. -->

### Repo-specific notation

- A percentage is `$6.57$~\%`: the number in math, the math closed, then a tied space
  before `\%`. Same form for signed values (`$-6.57$~\%`) and in every document, so the
  manuscript and SI read alike. `[percent-tie]`
