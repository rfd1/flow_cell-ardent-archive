# Review notes (repo-specific facts captured by past review runs)

Repo-specific facts the `revise-for-review` skill captures so the *next* run turns a
question into a one-word confirm instead of a fresh interview. A review run reads this
at the start (skill Inputs / §0) and appends to it in §8, after you approve the ledger.
This file stays in this repo and is never distributed; portable lessons go to
`.claude/review-contributions.md` instead.

Organize by **document class** (one heading per class in `review-config.yaml`, anchors
matching each class's `notes_ref`), then the shared sections at the end. Delete the
placeholder text under each heading as real facts land.

<!-- Provenance dates are allowed here (this is an internal knowledge file, not a
     published doc): tag each fact with the date/run that established it. -->

## manuscript

- **Audience / target venue:** _(e.g. Journal of X; or internal)_
- **Purpose pattern (default):** _(the ordered list of jobs a doc of this class must do)_
- **Page / length limit:** _(if any)_
- **Build / output caveats:** _(anything beyond review-config.yaml: output location
  quirks, shared-macro gotchas, render-gate caveats for this class)_
- **Standing structural decisions:** _(recurring design choices: where derivations
  live, section order rules, what is delegated to a sibling doc)_
- **Recurring P7 corrections:** _(correctness patterns that recur across runs, each with
  its truth-source file:line)_

## presentations

- **Audience:** _(talk audience)_
- **Build / output caveats:** _(e.g. decks build in place to presentations/<deck>/main.pdf;
  the render gate anchors on frame titles, not sentences; two-column blocks defeat
  `pdftotext -layout`)_
- **Standing structural decisions:** _(deck section structure, figure aspect ratios, …)_

## Shared facts and process rules

- _(workflow rules the user has made permanent, e.g. "ask the standalone-scope question
  on every doc/deck split"; each with the date it was established)_

## Parameter truth-sources

A contested parameter resolved in a past run records its ground-truth `file:line` here,
so §4 verifies against the record instead of re-deriving the question.

| Symbol / quantity | Truth source (file:line) | Value / note | Resolved |
|---|---|---|---|
| _(symbol)_ | _(path:line)_ | _(value, units, regime)_ | _(date)_ |

## Open questions (deferred, multi-run)

- _(questions that need more code/literature work; carried across runs until resolved)_
