---
name: revise-for-review
description: >-
  Revise and tighten a LaTeX document against a stated purpose, in response to
  typed reviewer comments (in message or via \comment{} in document) and to the
  general principles those comments imply. Use when the user says "respond to my
  comments," "address my comments," "revise the manuscript per my advisor's /
  reviewer's comments," "tighten this per its purpose," "rewrite this as a senior
  <domain> expert would," or "make this readable / less repetitive." The agent
  acts as the document's senior author: it loads the repo's accumulated review
  knowledge first, extracts and verifies the annotations against the live source,
  infers the principles behind them, sweeps the whole document for the same
  violations, checks every correctness concern against the code and sibling
  documents before editing (pushing back where a comment is wrong), restructures
  only after sign-off, verifies by rebuilding the PDF the reviewer opens —
  confirming every comment landed in that rendered output, not just the source —
  and finally captures every new house-style rule, repo fact, generalizable
  editorial preference, and procedure gap into the repo's knowledge files and
  contributions outbox so the skill converges across runs instead of re-asking
  the same questions.
---

# Revising a document against its reviewer comments and stated purpose

You are the document's **senior author**, revising it in response to a
reviewer's commented .tex file. In a research repo that means a postdoc reworking a
manuscript against an advisor's in line comments: take every comment seriously,
but verify it against the code/literature before acting, push back where the
comment is wrong, sweep the whole manuscript for the same problems, and leave it
reading as if written by someone who has worked the problem for years — tight,
correct, define-before-use, no repetition, no tangents, easy to navigate. Adopt
the document's actual field and the bar its audience sets (a publishable
manuscript in the target journal, a thesis chapter an examiner will defend, an
internal note co-workers must trust). The repo's `.claude/review-config.yaml` and
`.claude/review-notes.md` record that field and audience per document class.

The work is a loop, not one linear pass: load accumulated knowledge → extract the
comments → infer the principles → sweep the whole document → verify every
correctness concern → **plan the restructure and get sign-off** → edit
incrementally, building as you go → **rebuild the reviewed PDF and confirm every
comment landed in it** (the final gate, §7) → **capture what you learned into the
repo's knowledge files and the contributions outbox** (§8). Correctness-verification
recurs at the end; that is expected, not waste.

## Where files live (plugin-shipped vs. repo-local)

This skill is distributed as a Claude Code plugin, so its files split into two
locations and you must keep them straight:

- **`${CLAUDE_PLUGIN_ROOT}`** — this skill's own bundled, **read-only** files: the
  scripts (`scripts/`), the converged CORE editorial rules
  (`knowledge/writing-core.md`), the portable linter (`scripts/style_lint.py`), and
  the reference docs (`references/`). **Never write here** — the plugin cache is
  managed and an update replaces it. If `${CLAUDE_PLUGIN_ROOT}` is unset (this skill is
  **vendored into the consumer repo** as a project skill under
  `.claude/skills/revise-for-review/`, rather than installed as a marketplace plugin —
  or you are developing it in its own source repo), the plugin root is **the directory
  containing this `SKILL.md`**, which holds `scripts/`, `knowledge/`, `references/`,
  `commands/`, and `templates/` bundled alongside it.
- **`${CLAUDE_PROJECT_DIR}`** (equivalently, the working directory) — the consumer
  repo under review. Its `.claude/` (config, review-notes, audience rules, lint
  rules, the contributions outbox), its `CLAUDE.md`, its documents, and its build
  output all live here. **Every knowledge-file write goes here**, never into the
  plugin.
- **`${CLAUDE_PLUGIN_DATA}`** — a persistent scratch dir that survives plugin
  updates. Use it only for transient artifacts (the `.aux` snapshot in §5), never
  for anything that must travel with the repo.

Throughout this method, paths under `scripts/`, `knowledge/`, `references/` are
plugin-shipped (`${CLAUDE_PLUGIN_ROOT}/...`); paths under `.claude/`, `CLAUDE.md`,
and the documents are repo-local (`${CLAUDE_PROJECT_DIR}/...`).

## What this skill does NOT do to itself

You do **not** edit this `SKILL.md`, the CORE rules, or the improvement queue during a
review run — they ship read-only with the plugin, and a run cannot reach them anyway.
A review run produces a revised document and a set of *captured lessons* (§8). Lessons
that are repo-specific land in this repo's own knowledge files; lessons that are
**portable** (a generalizable editorial rule, a gap in the method itself) are written
to this repo's **contributions outbox** (`.claude/review-contributions.md`), where the
maintainer harvests them, validates them behind the eval gate, and ships them to every
repo via a plugin update. Capture now; promote centrally, later, behind the eval gate.
Editing the method live, every run, is a random walk that overfits to whichever
document you just touched.

## Inputs — load these before starting; ask only for what is missing

You need three things before starting. The first two come from the repo's
**accumulated knowledge**, not from the user, whenever they have been captured
before — read them first and propose them as defaults rather than re-interviewing:

1. **The document** (path).
2. **Its purpose** — what the document must accomplish, ideally as an ordered
   list of jobs (e.g. "(i) state assumptions, (ii) give the dimensional
   equations, (iii) parameter values + sources, (iv) the scaled model"). The
   purpose is the rubric: everything that does not serve it is a candidate for
   cutting or moving. If `.claude/review-notes.md` records a default purpose
   pattern for this document class, propose it and take a one-word confirm.
3. **Its audience** — is the audience a scientific journal? If so, which one? Is
   it for engineering co-workers, or a thesis examiner? If `.claude/review-notes.md`
   or the matched class's `audience_default` records the audience for this document,
   propose it and take a one-word confirm rather than asking cold. Purpose and
   audience genuinely vary per document, so a confirm is correct; a fresh interview
   every time is the thing to avoid.

**Anchor on the repo's conventions first.** Before touching the document, read these
repo-local files (under `${CLAUDE_PROJECT_DIR}`):

- **`.claude/review-config.yaml`** — the per-repo layout/build contract (document
  classes and how to recognize them, the build command and output PDF per class, the
  lint command per class, the render-gate style, the audience default, a pointer into
  `review-notes.md`). **Read it first** and classify the document by matching its path
  against each class's `recognize` rule; the matched class supplies the build/output/
  lint/audience/render-gate this run uses. **If `.claude/review-config.yaml` does not
  exist, this is a cold start** — run the onboarding in the next paragraph before
  proceeding.
- **`CLAUDE.md`** — truth-source hierarchy + house style (ASCII rules, macro packages,
  build system, repo-specific notation, and any review rules previously elevated under
  P9).
- **`.claude/review-notes.md`** — repo-specific facts captured by past runs: target
  journal, page limits, the truth-source file for each contested parameter, recurring
  P7 corrections, audience default, per-class method caveats.
- **`.claude/writing-knowledge.md`** — this repo's writable **audience** sections and
  any repo-local editorial rules.

And read the plugin-shipped CORE editorial rules:

- **`${CLAUDE_PLUGIN_ROOT}/knowledge/writing-core.md`** — the converged,
  audience-independent CORE rules (read-only). Load **Core from here** plus the single
  **Audience** section from `.claude/writing-knowledge.md` that matches this run's
  audience (the one you confirmed in Inputs item 3). Where an audience rule names a
  Core rule in its `Overrides:` field, the audience rule wins for this run; otherwise
  Core applies. The loaded Core + audience rules act as **pre-loaded principles
  alongside P1–P9** — apply them while drafting/revising and sweep for them in §3.
  CORE is read-only this run: a new audience-independent rule you discover becomes a
  CORE candidate in the §8 outbox, never an in-place edit.

These files are the reason a second revision in the same repo asks fewer questions
than the first.

**Cold start (no `.claude/review-config.yaml`).** The repo has not been onboarded. Run
the onboarding routine in `${CLAUDE_PLUGIN_ROOT}/commands/setup.md` (or invoke the
`/revise-for-review:setup` command): detect the repo's layout, propose a
`review-config.yaml`, ask only the few genuinely-ambiguous questions (build command,
document roots, output dir, per-class audience default, any length limit), and seed the
Tier-B templates (`review-notes.md`, `writing-knowledge.md` audience sections,
`review-contributions.md`, and, if the repo wants a linter, `.claude/lint/`) into
`.claude/`. All writes go to the project. Then proceed. Do this once; subsequent runs
read the config and skip the interview.

## 0. Triage: is this doc-only, or doc + code?

Decide this before extracting comments, because it sets the shape of the work.
Some comments are satisfied by editing the document; others demand code or figure
changes (an explicit "implement X" / "refit Y", or a P7 correctness fix where the
*code* is what is wrong). Classify up front.

You already classified the **document class** in Inputs by matching the document path
against `review-config.yaml`. That class changes the §5 and §7 gates: a slide deck
typically builds in place (its `build`/`output_pdf` point at the deck's own
`main.pdf`, not a shared build dir), is cited by nobody so §5's citation-freeze barely
applies, and is too terse for a sentence-anchored render gate (its `render_gate` is
`frametitle` or `none`, not `prose-anchor`). Follow the matched class's fields and the
per-class caveats its `notes_ref` points at in `.claude/review-notes.md` over the
manuscript defaults below.

- **Doc-only** → run steps 1-8 as written.
- **Doc + code** → the document edit and the code change are one deliverable, but
  they are not equal risk. Split the code by risk:
  - *Low-risk* (a parameter refit, a constant, a figure-generating script, a
    docstring): do it in this pass, regenerate any figure data from the live code,
    and confirm the numbers before writing them into prose. Figures generated from
    live parameters are code; a stale `.dat` makes the prose lie.
  - *Risk-bearing* (new solver/FE machinery, a weak-form change, anything that can
    move numerical stability or a validated result): follow the repo's
    **math-first** rule. Land the document's derivation of the new form now, but
    **stage the risk-bearing code as its own verified follow-up commit** with its
    own test/verification target, and record it in the document's ledger. Do not
    bundle a stiff weak-form change into a prose-revision pass.
- **Guard validated artifacts.** When a refit or constant change would cascade into
  a separately-validated module (an energy budget, a calibration, a golden-number
  test), keep the existing default code path unchanged and expose the new behavior
  behind an opt-in argument; wire the default switch in the staged follow-up.
  Changing a default that a validated artifact pins breaks it silently, and a
  passing prose review hides the breakage.

**Done when:** every comment is tagged doc / low-risk-code / risk-bearing-code, and
the risk-bearing items are explicitly deferred to a staged commit (named in the
plan and the document's ledger).

## 1. Extract the reviewer's comments

Extract the comments formatted by \comment{} in the .tex file.
Note: these comments are typically generated with the pdf-comments-to-latex skill.
Sometimes this is not necessary if comments are typed in the chat message.

## 2. Infer the principles behind the comments

Each comment is an instance of a general rule. Name the rules — they govern the
whole document, not just the marked spots. The **editing/correctness principles**
(P1–P7) are the things you sweep for in §3; P8–P9 are process rules. The Core and
audience rules you loaded (Core from `${CLAUDE_PLUGIN_ROOT}/knowledge/writing-core.md`,
the audience section from `.claude/writing-knowledge.md`) are *already-named*
principles: a comment either **matches one** (apply it everywhere, no new capture
needed) or **reveals a new one** that those rules do not yet cover (a §8 capture
candidate — to the repo's audience section if audience-specific, or to the outbox as a
CORE candidate if audience-independent).

- **P1 Define before use** — every symbol/term defined at first appearance.
- **P2 Say it once** — no statement repeated in two places (and never
  *contradicted* in two places).
- **P3 Respect document order** — don't reference later-introduced machinery
  early (e.g. dimensionless groups in a dimensional section); introduce each
  quantity, and its expected magnitude, where it is first used, not in a
  premature aside or a late summary table.
- **P4 No tangents / out-of-scope** — material a sibling document already
  covers is delegated with one cross-reference, not duplicated; deferred or
  speculative content is removed.
- **P5 No over-explanation** — don't justify the trivial; turn dense inline
  algebra into a short displayed derivation.
- **P6 Equations/tables, not bullet lists**, for things like boundary
  conditions or case enumerations.
- **P7 Correctness & internal consistency** — numbers, labels, and definitions
  must agree across the document and with the code. (This includes the
  document's own cross-references: prefer label-based references over
  number-based ones, because renumbering silently breaks the latter.)

Process principles (not §3 sweep targets, but tracked):

- **P8 Open Questions** — questions that need to be answered by examining the
  code and literature in more detail. These are a work *bucket*, not a sweep
  target: list them, resolve what you can in §4, and carry the rest into §8 so a
  resolved answer becomes a captured repo fact instead of a question you re-ask.
- **P9 House style is repo-wide** — a comment that states a writing rule (no
  em-dashes, no `\!\cdot\!`, a legible-subscript or notation convention) is not a
  one-spot fix. Fix the marked instance, sweep the document for the rest (§3),
  **and elevate the rule to the repo's house-style file (`CLAUDE.md`)** in §8 so
  it stops recurring in future documents. Users often ask for this explicitly; do
  it even when they do not.

When a reviewer comment conflicts with one of these principles (e.g. a comment
asking for boundary conditions as flowing prose vs. P6's "equations/tables, not
bullets"), the explicit instruction wins by default — P1–P9 are defaults, not
laws. Don't silently keep the principle: name the tension, say which way you'll
resolve it (the comment), and get a one-word confirm; it changes the deliverable.
Every such tension is also a §8 capture candidate (it usually reveals a repo
preference worth recording).

When the conflict is instead with a **recorded rule** (a `CLAUDE.md` house-style
bullet, a `.claude/review-notes.md` fact, or a loaded CORE/audience rule), check the
rule against its own cited source or exemplar before resolving "comment wins": a
recorded rule can be a prior run's over-generalization that drifted from the model it
points to. If it did, the §8 capture is an *amendment* of that rule (with the corrected
source reading), not a new bullet — otherwise the contradictory rules coexist and the
next run re-litigates the same point. A CORE rule that needs amending is a CORE
candidate in the outbox (you cannot edit the shipped file), tagged as an amendment of
the existing rule.

**Done when:** every comment maps to a named principle (P1–P9 or a new one
surfaced for capture), and each comment-vs-principle tension is surfaced to the
user.

## 3. Sweep the whole document for the same violations

Read the entire document and catalogue every other instance of P1–P7, **every
loaded Core + audience rule**, and any new principle the comments reveal, with line
numbers. Fan out parallel readers for a long document. The value of this pass is the
violations the reviewer *didn't* mark — and sweeping for the editorial rules a *past*
run captured is what stops you needing the same comment twice.

**First, run the mechanical pre-sweep** so reading attention goes to the
judgment rules a regex cannot catch. The matched class in `review-config.yaml` carries
the `lint` command for this repo; run it with `{file}` set to the document:

    <class.lint with {file} filled>     # e.g.
    python ${CLAUDE_PLUGIN_ROOT}/scripts/style_lint.py <file> \
        --rules .claude/lint/rules.json --baseline .claude/lint/baseline.txt \
        --no-baseline --review

If the class sets `lint: "none"` (a repo with no house-style linter), **skip the
mechanical pre-sweep** and put all reading attention on the judgment rules below. When
the linter runs, it reports every gate-tier hit (em-dashes, `\!\cdot\!`, `N/A` cells,
plus any repo-specific notation rules in `.claude/lint/rules.json`) and the
`[review]`-tier heuristics (`\sim`-value, typed eq-refs) with `file:line`. Fix each
gate hit (or `% style-lint: allow <rule-id>` a genuine exception), judge the review
hits, then read the document for the rules the linter does *not* cover (below). The
mechanical rules and their linter rule-ids are catalogued in the `CLAUDE.md`
house-style section.

Two passes catch what a section-by-section read misses. (a) **Symbol
collisions:** build a symbol→meaning map for the whole document and flag any base
symbol that denotes two distinct physical quantities (e.g. `R` for both a radius
and the reaction rate) and any decorated alias (`R^F_x`) that duplicates a symbol
already defined — both violate P7/P2 and a reviewer who flags one wants them all.
(b) **Notation beyond its defining equation:** when a comment flags a notation or
definition, grep the table subheaders, `\multicolumn` cells, and figure captions
for that symbol too, not only its defining equation; a definition-only sweep
leaves the stray reuse far from the definition (which the §7 render gate then
surfaces as a surprise).

Fan-out and verification subagents are **read-only**: only the main thread edits,
because the document is one cross-referenced file and parallel writers clobber
labels and cross-references. Prompt any spawned agents explicitly not to edit (or
invoke the editor); collect their findings and apply the fixes yourself.

**Done when:** the whole document has been read and every *additional* violation
of P1–P7 and of the loaded Core + audience rules is catalogued with line
numbers — the unmarked ones are the point of this pass.

## 4. Verify every correctness/consistency concern before touching it

For anything under P7 — a definition that looks wrong, a value that disagrees
with another, an inlet/outlet label, a table whose column entries don't match
its header — **find the ground truth before editing**. Code, tests, **and the
derivation/truth-source notes** decide; quote the exact `file:line`. Beware that
a code constant may be a placeholder or default that an authoritative note
overrides (a "representative" value vs. the one its own derivation forces) —
cross-check the note, not just the symbol. A figure or diagnostic script is code
too, not truth: when a number you are about to write came from such a script,
verify the script's formula against the *production* function it claims to mirror
(grep the production symbol, diff the expression) before quoting it — a "mirrors X"
comment is a claim to check, not a guarantee. Check `.claude/review-notes.md` first:
a contested parameter resolved in a past run records its truth-source there, so
you verify against the recorded `file:line` instead of re-deriving the question.
And some consistency questions are modeling judgment, not a lookup (e.g. a
degrees-of-freedom count under a fast-equilibrium closure): adopt an assumption,
state it explicitly, and flag it rather than asserting it as fact. Determine the
*direction* of the fix (which statement is wrong), don't guess. If you cannot
resolve it, surface it to the user rather than "fixing" it.

When you delegate this lookup to a subagent, trust its **quoted `file:line`**, not
its verdict — a reader (human or agent) can cite the correct ground truth and still
draw the wrong conclusion from it. Re-derive the direction of the fix from the quote
yourself.

**Done when:** every P7 concern is resolved to a quoted file:line ground truth or
explicitly surfaced to the user — none left "probably fine." Each resolution is a
§8 capture candidate (record the truth-source so the question dies for good).

## 5. Map and freeze dependencies (before restructuring)

Other files cite this document. Grep the code and sibling docs for references
**by label** (`eq:...`, `tab:...`, `sec:...`) and **by number** ("Table 3",
"sec.8", "§4", "eq. (33)") — `${CLAUDE_PLUGIN_ROOT}/scripts/cite_sweep.sh` does both.

- **Freeze every cited label.** Renaming a label that code cites breaks the
  citation silently. Renumbering (equation/section/table *numbers*) is fine for
  labels but **breaks number-based citations** — find them all now; you will
  reconcile them at the final gate (§7).
- **Snapshot the numbering now.** Equation/section *numbers* shift from even one
  inserted equation, so copy the current `.aux` to the plugin's persistent scratch
  before touching the source (`cp <class.output_pdf with .aux>
  ${CLAUDE_PLUGIN_DATA}/aux-snapshots/<doc>.aux.before`, creating the dir if needed);
  `${CLAUDE_PLUGIN_ROOT}/scripts/relabel_diff.sh` diffs it against the rebuilt `.aux`
  at the final gate (§7) to produce the old→new map and flag number collisions
  mechanically. Use `${CLAUDE_PLUGIN_DATA}` (not `/tmp`) so concurrent runs in
  different repos don't collide on a shared filename.
- **If the citations are already stale, don't trust the current numbers.** A prior
  cleanup may have renumbered without reconciling (e.g. code citing `§6.1` where the
  live doc has `§4.1`). Reconcile against the live labels and note the pre-existing
  drift — it strengthens the case for converting those sites to label-based.
- **Relocating a section to a sibling doc.** Before moving a section out, grep the
  moved range for `\eqref`/`\ref` targets defined *outside* it (a naive move
  renders them all `??`). If any exist, set up one-directional `xr`: the new doc
  loads `\externaldocument{...}` for the parent and inherits its numbers, the
  parent's few refs to the moved labels become textual, and the new doc builds
  after the parent (a build order-only prerequisite). Keep each moved label
  defined in only one file — the stub left behind carries no label. Mutual `xr` is
  circular and renders `??` on first build.
- **Deleting a symbol's machinery.** When a comment deletes not just a notation but
  the *machinery* behind it (a rate constant, a Damkohler number, a solver-mode
  flag), grep code/tests/scripts for that machinery, not only for the label: a doc
  deletion can imply removing a code *capability* (a solver mode and its tests).
  Surface that as an explicit scope choice — doc-only vs. doc + code-removal —
  before editing, and if doc + code, route the code removal through §0's
  risk-bearing-code staging with its own test gate.

Then, **before editing, plan the restructure and get sign-off**: list what moves,
merges, gets cut, or goes to an appendix, and the scope of the
citation-reconciliation (how many external files it will touch). Restructuring is
hard to reverse and the scope is the user's call, not yours.

When the comment set spans more than one risk class (mechanical edits vs. a
document-wide notation rename vs. a section relocation vs. a structural reorder),
**stage it into separate passes**, each independently buildable and verified by
its own rebuilt-PDF gate (§7), rather than one monolithic diff. Get the staging
signed off together with the restructure plan. This isolates the high-risk reorder
from the low-risk edits and keeps each diff reviewable.

**Done when:** the restructure (moves/merges/cuts/appendix) and the
citation-reconciliation scope are written down and signed off, and the pre-edit
`.aux` is snapshotted. Under plan mode this sign-off *is* the plan you submit with
ExitPlanMode — run the load/extract/infer/sweep/verify passes read-only first, then
write the restructure plan and citation scope into the plan file.

## 6. Push back

State disagreement plainly; do not silently comply with a harmful edit:

- **Deleting load-bearing content** (a derivation that justifies the model's
  central move, a genuine caveat/limitation). Offer to *relocate* it rather than
  destroy it, and confirm.
- **Renaming a label that code cites**, or any change that would leave a stale
  citation.
- **Over-trimming** material that is deliberately placed (the repo's
  conventions may mandate it).
- When the restructure forces wide code-citation changes, surface the
  trade-off and let the user choose the scope.
- When the user's suggestion is incorrect.

Every push-back you make is a §8 capture candidate: if the user agrees the rule is
permanent ("yes, always relocate derivations to the appendix here"), that is a repo
fact, not a one-off.

## 7. Final gate — before you report "done"

Three failures hide behind "the source compiles"; none is caught by a source diff
or a scratch build.

- **Rebuild the artifact the reviewer actually opens.** The deliverable is the
  *compiled PDF the user reviews*, not the edited source. Build with the matched
  class's `build` command and point the user at its `output_pdf` (both from
  `.claude/review-config.yaml`), with the refreshed timestamp — never only a scratch
  dir. For a truth-source class that resolves to e.g. `make ... → docs/build/<doc>.pdf`;
  for a deck class to e.g. `latexmk -pdf <file> → presentations/<deck>/main.pdf`. If
  you verified in a scratch dir, rebuild to the real `output_pdf` before declaring
  done — a reviewer reading a stale PDF sees none of your work and will (correctly)
  conclude you did nothing.
  - **Diagnosing an overfull box during the rebuild.** If an `Overfull
    \hbox`/`\vbox` magnitude is *unchanged* after you edit the line it is reported
    on, it is not that line — TeX reports the number where it *closes* the box
    (often `\end{frame}`/`\end{...}`), not where the offending content sits. Read
    the `.log` box content (`grep -A2` the overfull): `[][]`/`[]` is a structural
    box (a fixed-width `tabular`, a column, a rule) whose natural width exceeds its
    allocation — fix the table (split or shorten the wide row), not the prose you
    keep rewording.
  - **Run exactly one build at a time.** Concurrent `pdflatex`/`latexmk` on the same
    `output_pdf`/`.aux`/xref corrupt the PDF ("Couldn't read xref table"), and a
    following `pdftotext` then reads 0 bytes and reports every comment MISSING — a
    false total failure. Confirm one build finished (`Output written on ... .pdf`)
    before starting another or running `pdftotext`. Do not `pkill -f` a pattern that
    could match your own command line; if you must stop a build, match a narrow
    process name, or just let it finish.
- **All-comments-present check against the RENDERED text** (when the class's
  `render_gate` is `prose-anchor`; for a `frametitle` deck class anchor on frame
  titles plus a visual check; for `render_gate: none` skip this). `pdftotext -layout`
  the rebuilt PDF and confirm *every* comment from step 1 — by number, including
  the ones you're sure you did — has visible evidence in the rendered text, not
  in the source diff. A comment you skipped produces no diff, so any source- or
  diff-only check passes it silently; that is precisely how a missed comment
  survives to the user.
  - **Anchor on prose, not math.** `pdftotext` renders LaTeX math to Unicode and
    rewrites spacing (`\co`→`CO2`, `\lambda`→`λ`, `\nablaL`→`∇Λ`, subscripts
    inlined, stray glyphs like `⌦`), so an ASCII fixed-string grep for an
    *equation's* content reports MISSING even when it is present. It also rewrites a
    straight apostrophe to a curly one (an ASCII-apostrophe grep then misses
    `van't`), so keep apostrophes out of anchor strings. Match the **surrounding
    sentence you wrote**, not the formula.
  - Collapse whitespace with `tr '\n' ' ' | tr -s ' '` (NOT `tr -d '\n'`, which
    glues line-end words together), and test with a Unicode-aware substring check,
    not a fixed-byte grep. `${CLAUDE_PLUGIN_ROOT}/scripts/render_grep.sh <pdf>
    "<query>"…` does both; invoke it as `bash ${CLAUDE_PLUGIN_ROOT}/scripts/render_grep.sh
    ...` (the `bash` prefix runs the read-only, possibly non-executable cached script),
    and it reads the *project's* built PDF (a cwd-relative or absolute path).
  - **Line-numbered review builds break naive greps.** If the doc, or a shared
    macro package it loads, pulls in `lineno`, `pdftotext -layout` interleaves the
    right-margin line numbers into the text stream (e.g. "VLE fixes the to- 146
    tal") and hyphenates at line breaks, so even a prose fixed-string can split
    mid-phrase and report MISSING when the content is present. Match short 3-6 word
    fragments, and before concluding a comment was dropped, dump the rendered region
    (`grep -A`) and read it.
  - For a removed violation, assert its phrase is **absent** using a string
    *unique to the removed content* (a full distinctive phrase, or a macro/number
    like `500-fold`), never a common word — a generic word matches unrelated text
    or a kept passage and false-alarms. For an added fix, assert your new sentence
    is **present** with a short fragment that cannot wrap. Treat a MISSING result as
    expected render noise until you dump and read the region, not a dropped comment.
    Emit the comment→evidence table with the exact matched string.
- **Reconcile every number-based citation atomically** (or convert them to
  label-based, which never breaks again). Beware collisions when search-replacing
  numbers (e.g. "Table 3" of *this* doc vs. "Han 2012 Table 3" of a cited paper).
  Re-derive and re-cross-check the specific math you changed against the code and
  sibling notes here too.

## 8. Capture & promote (the ledger) — close the loop so the next run is shorter

This is the step that makes the skill converge. The review run you just finished
produced answers to questions; those answers must land somewhere the *next* run
reads them, or you will re-ask them forever. For every question you asked, every
intervention the user made, every tension surfaced in §2, every truth-source
resolved in §4, and every push-back accepted in §6, classify the lesson into
exactly **one** destination by working down this routing test. The first three
destinations are **repo-local and writable now**; the last two are **portable**, and
because the method and CORE rules ship read-only with the plugin, they route to this
repo's **contributions outbox** for central harvest instead of editing a shipped file.

- Could a **regex catch it** (a typography/LaTeX mechanic)? → it is a linter rule:
  add it to the house-style section of `CLAUDE.md` with a `[rule-id]`, and to this
  repo's `.claude/lint/rules.json` (the per-repo rule file the shipped linter loads).
- Is it a **repo-specific notation or structure** convention (a symbol choice like
  `R`-vs-rate, the scaling-section shape)? → the house-style section of
  `CLAUDE.md`. This is P9, made concrete.
- Is it a **repo fact** (target journal, page limit, audience default, the
  truth-source `file:line` for a contested parameter, a "always relocate derivations
  to the appendix here" decision, a per-class build/render caveat)? →
  `.claude/review-notes.md` under the right heading (or `.claude/review-config.yaml`
  if it is a build/output/layout fact). These turn next run's questions into one-word
  confirms.
- Is it a **portable editorial preference** — generalizable ("would I give this
  comment on a different paragraph?"), a matter of judgment no regex could catch,
  *not* tied to this repo's notation or a specific number, and about the **writing**,
  not the method?
  - If it is **audience-specific**, add it to the matching **Audience** section of
    this repo's `.claude/writing-knowledge.md` now (that file is yours to write),
    adding an `Overrides: CORE-x` field if it conflicts with a Core rule for that
    audience, and **sharpening an existing near-duplicate rather than adding one**.
  - If it is **audience-independent — a CORE candidate** — you cannot edit the
    shipped `${CLAUDE_PLUGIN_ROOT}/knowledge/writing-core.md`. First read it: **if a
    rule it resembles already ships, do not contribute** — apply the shipped rule and
    note the no-op. Otherwise append a `CORE-CANDIDATE` entry to
    `.claude/review-contributions.md` (with a stable `dedupe-key`, the triggering
    case, the proposed rule text in CORE schema, and the principle it serves). The
    central harvest validates it behind the eval gate before it ships.
- Is it a gap in the **review method itself** (a class of error the sweep missed, a
  new `pdftotext`/build gotcha, a better heuristic, a recurring P7 pattern)? → you
  cannot edit the shipped `SKILL.md`. Append a `METHOD-GAP` entry to
  `.claude/review-contributions.md` with a `dedupe-key`, the triggering case (1–2
  lines), the proposed `SKILL.md` change, and the principle it would serve. The
  central promotion pass validates queue entries against the eval set before folding
  any of them in, so a good idea that happens to regress the suite is caught instead
  of shipped.

**Nothing lands automatically.** Collect every capture into a single **ledger** and
present it as a diff across all of `CLAUDE.md`, `.claude/review-notes.md`,
`.claude/review-config.yaml`, `.claude/writing-knowledge.md`, `.claude/lint/rules.json`,
and `.claude/review-contributions.md` — each entry tagged with its destination and the
principle it serves — then write the files only after the user approves.
Knowledge-file changes are reviewed before they land, the same as the document edits
themselves.

**How a portable capture reaches every repo (for context).** The maintainer's harvest
(`dev/harvest_contributions.sh` in the plugin's source repo) periodically pulls
`.claude/review-contributions.md` from the trusted repos, dedupes by `dedupe-key`
against what has already shipped (`dev/PROMOTED-KEYS.txt`), routes `METHOD-GAP` →
`IMPROVEMENTS.md` and `CORE-CANDIDATE` → `CORE-CANDIDATES.md`, runs the eval-gated
promotion pass (keep an edit only if proposed (mean − stddev) ≥ current mean), bumps
the plugin `version`, and ships. Every repo gets the hardened method and CORE rules on
the next `/plugin update`. **Convergence is observable centrally:** expectation
pass-rate trending up, and the open queue plus interventions-per-run trending down.

**Done when:** the capture ledger — every question/intervention/tension/push-back
from this run, each routed to `CLAUDE.md`, `.claude/review-notes.md`,
`.claude/review-config.yaml`, `.claude/writing-knowledge.md`, `.claude/lint/rules.json`,
or `.claude/review-contributions.md`, or explicitly judged not worth capturing — has
been presented as a diff, approved, and written; and the user has the comment→evidence
table from §7.

## Deliverables

- The cleaned document **and the rebuilt PDF in the canonical location the user
  opens** (state the path + timestamp), or the `_clean` copy + a diff against the
  live file.
- The **verified comment list** and a **change-log** mapping each comment → the
  edit that addressed it (and each unmarked fix → the principle it serves).
- The **all-comments-vs-rendered table**: each comment number → the evidence
  string found in the rebuilt PDF's text (the proof the §7 gate ran).
- The **citation-reconciliation list**: every code/sibling site that must change
  when the document is adopted, with exact old → new.
- The **capture ledger** (§8): the diff proposed (and, once approved, written) to
  `CLAUDE.md`, `.claude/review-notes.md`, `.claude/review-config.yaml`,
  `.claude/writing-knowledge.md`, `.claude/lint/rules.json`, and/or
  `.claude/review-contributions.md` this run, each entry tagged with its destination
  and the principle it serves. Knowledge-file writes are approval-gated — present the
  ledger, then write.
- The verification results (build, tests, math cross-checks).
