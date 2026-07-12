<!-- ============================================================================
     revise-for-review: portable house-style seed.
     /revise-for-review:setup pastes this block into your repo's CLAUDE.md (under a
     "House style" heading). These are the audience-independent, regex-catchable rules
     the shipped linter (style_lint.py) enforces. Add your repo's own notation rules
     below the seed (and mirror their regexes into .claude/lint/rules.json) as review
     runs surface them; each gets a [rule-id] in brackets.
     ============================================================================ -->

## House style (enforced by `revise-for-review` + `style_lint.py`)

These rules are swept on every review run, not only where a reviewer marked them.
Mechanical rules carry a `[linter rule-id]` and are checked by the shipped linter
(`${CLAUDE_PLUGIN_ROOT}/scripts/style_lint.py`, with this repo's extra rules in
`.claude/lint/rules.json`); semantic rules (no tag) need human judgment.

### Portable typography (shipped CORE linter rules)

- No em-dashes in body text; recast or use a spaced en-dash. `[emdash-tex, emdash-md]`
- No `\!\cdot\!`; write a plain `\cdot` (add `\,` not `\!` if a symbol collides).
  `[cdot-kern]`
- A "not applicable" table cell is `N/A`, never a bare `---` (which renders as a banned
  em-dash). `[na-cell]`
- No `$$...$$` inline in a sentence or table cell; use `$...$` inline, reserve `$$...$$`
  for standalone display lines. `[inline-display]`
- No `^`/`_` with no base in `.md` math (`^\circ` alone breaks KaTeX); write Unicode
  units (`100 °C`). `[caret-no-base]`
- No non-native LaTeX macros in `.md` math (KaTeX/MathJax know only built-ins): use
  `\boldsymbol`/`\mathbf`, `\dfrac`, `\mathrm`, `\text`, not `\bm` or local shorthands.
  `[md-pkg-macro]`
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

<!-- ---- Repo-specific notation rules go below (add as runs surface them) ----
     Each notation rule that a regex can catch gets a [rule-id] here AND a matching
     entry in .claude/lint/rules.json. Examples a chemistry/PDE repo might add:
       - Flux-scale ratios use F (F_j, F_T); the reaction rate is R, so never name a
         flux ratio R_j. [flux-ratio]
       - Radii are lowercase r (r_1, r_module); capital R is the reaction rate.
         [cap-r-radius]
       - Interface flux is \Phi, not \lambda (\lambda is thermal conductivity only).
         [lambda-flux]
-->
