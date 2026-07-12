# Review contributions (outbox — portable lessons headed to the central skill)

The `revise-for-review` skill writes here in §8 when a lesson is **portable** (it would
help every repo, not just this one) but the skill can't apply it locally because the
method and CORE rules ship read-only with the skill. Two kinds of entry:

- **`CORE-CANDIDATE`** — a generalizable, audience-independent editorial rule that belongs
  in the shipped CORE set (`writing-core.md`). It passed the portability test:
  generalizable, judgment-not-mechanical, not tied to this repo's notation or a number,
  about the writing not the method.
- **`METHOD-GAP`** — a gap in the review method itself (a class of error the §3 sweep
  missed, a build/`pdftotext` gotcha, a better heuristic, a recurring P7 pattern) that
  would become a `SKILL.md` change.

Repo-specific lessons do **not** go here — they go to this repo's `CLAUDE.md`,
`.claude/review-notes.md`, `.claude/review-config.yaml`, or `.claude/writing-knowledge.md`.

The maintainer harvests this file from the trusted repos, dedupes by `dedupe-key`, runs
the eval-gated promotion, ships the result via a skill version bump, and prunes promoted
entries. Until an entry is promoted-and-pruned, leave it here.

## Entry format

```
### <TYPE> <dedupe-key> — <one-line title>
- **type:** CORE-CANDIDATE | METHOD-GAP
- **dedupe-key:** short-stable-slug          # the same lesson from N repos shares this
- **repo:** flow_cell @ <short-commit>       # filled at capture; helps the maintainer
- **triggering case:** what happened (1–2 lines).
- **proposed change:** for CORE-CANDIDATE, the rule text in CORE schema; for METHOD-GAP,
  the specific SKILL.md section + wording.
- **principle:** P1–P9, a CORE-n it amends, or `new`.
- **status:** open
```

Before adding a `CORE-CANDIDATE`, read
`.claude/skills/revise-for-review/knowledge/writing-core.md` — if the rule already ships,
don't contribute; apply it and note the no-op.

---

<!-- New entries below this line. Newest first. -->

### CORE-CANDIDATE no-implicit-contrast-with-prior-draft — A clause must inform a first-time reader, not negate an invisible predecessor
- **type:** CORE-CANDIDATE
- **dedupe-key:** no-implicit-contrast-with-prior-draft
- **repo:** flow_cell @ c0de4bc
- **triggering case:** After switching the gas balance from a humid to a dry-N2 form, the
  intro said the gas balance "carries no compositional modeling step" — grammatically
  clean, no revision markers, but informative only to a reader who knows the superseded
  draft neglected a composition-gradient term. The user flagged it and reports the
  pattern recurs often after rewrites.
- **proposed change:** (amendment sharpening CORE-3; relates CORE-2)
  ### CORE-<n> — State the property a first-time reader needs, not the absence of a defect only a prior draft had
  - **Imperative:** When a revision removes an approximation, workaround, or limitation,
    do not describe the new state by negating the old one ("carries no X step",
    "requires no Y correction", "without the Z approximation") unless X/Y/Z is
    introduced in the current document. A clause whose entire content is the negation
    of something no longer on the page is invisible-predecessor framing: it passes the
    CORE-3 marker test (no dates, no "previously") and the CORE-2 test (no alternative
    described), yet still only carries meaning against the old draft. State the
    positive property instead, scoped to its hypotheses (e.g. "under the stated
    closures this balance is exact" rather than "carries no compositional modeling
    step").
  - **Detection heuristic for the sweep:** in a diff-driven revision, grep the new
    prose for negations ("no", "not", "without", "-free") whose object does not occur
    elsewhere in the document; each hit is a candidate.
  - **Rationale:** Same as CORE-3 — the document must stand alone — but the violation
    carries no lexical marker, so the CORE-3 sweep misses it; it arises specifically
    when prose is rewritten against a predecessor the writer still has in mind.
  - **Relates:** amends CORE-3 (write for a first-time reader); complements CORE-2 (no
    dead alternatives); P2.
  - **Scope:** always; most acute in revision passes that remove machinery.
- **principle:** amends CORE-3
- **status:** open
