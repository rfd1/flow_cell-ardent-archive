# Writing knowledge — local (audience sections + repo-local editorial rules)

This repo's **writable** editorial-rules file. The audience-independent CORE rules ship
with the skill (read-only, at `.claude/skills/revise-for-review/knowledge/writing-core.md`);
this file holds only:

- **Audience sections** — editorial rules that fire for one audience/venue this repo
  writes for. An audience rule may **override** a Core rule for that audience via an
  `Overrides: CORE-x` field.
- **Repo-local editorial rules** — generalizable-but-repo-flavored prose preferences you
  want swept here that are not yet (or never will be) shipped CORE.

The `revise-for-review` skill loads **Core + the single Audience section matching this
run's audience** at the start of each run, applies them while revising, and sweeps for
them in §3. A new **audience-independent** rule discovered during a run goes to
`.claude/review-contributions.md` as a `CORE-CANDIDATE`; a new **audience-specific** rule
goes here.

## Rule schema

```
### <AUD>-<n> — <short imperative title>
- **Imperative:** the directive, stated as an instruction.
- **Overrides:** CORE-<n>   (only when it conflicts with a Core rule for this audience)
- **Rationale:** the editorial reason it holds.
- **Relates:** the skill principle it elaborates (P1–P9), or `new`.
- **Scope:** when it fires (`always`, `results sections`, `abstracts`, …).
- **Example:** optional before → after.
- **Provenance:** date + one-line origin (which run/comment surfaced it).
```

IDs are **stable** so they can be referenced. Use a short audience prefix (`TIPM-1`,
`INT-1`, …).

---

## Audience: transport-in-porous-media

Journal manuscript + SI voice (target venue Transport in Porous Media). Seed rules below
distilled from `AGENTS.md` §8; add more (in the schema above) as review runs surface them.

### TIPM-1 — Claim no more than the evidence supports
- **Imperative:** when wording overstates convergence, validation, robustness, accuracy,
  generality, novelty, or theoretical guarantees, qualify it to the strongest *defensible*
  statement. Keep calibration ≠ validation, self-convergence ≠ proof, singular-value
  diagnostics ≠ nonlinear guarantees.
- **Rationale:** reviewer credibility; the manuscript must survive adversarial reading.
- **Relates:** P7 (correctness) + push-back (§6).
- **Scope:** always (abstract, results, conclusions especially).
- **Provenance:** 2026-07-12, seeded from AGENTS.md §8.

### TIPM-2 — Author voice, not assistant voice
- **Imperative:** write as the paper's computational-scientist author. Avoid generic
  transitions, padded summaries, inflated claims, and repetitive "this paper
  demonstrates/shows" phrasing; reread drafted prose for flow, rhythm, and paragraph logic.
- **Rationale:** prose must not read as AI-generated.
- **Relates:** new.
- **Scope:** always.
- **Provenance:** 2026-07-12, seeded from AGENTS.md §8.

### TIPM-3 — Every quantity traces to provenance
- **Imperative:** every number, figure, table value, and quantitative claim must trace to
  code, data, or artifact provenance; never invent citations, author metadata, ORCIDs,
  funding, conflicts, or data/code-availability statements.
- **Rationale:** submission integrity.
- **Relates:** P7.
- **Scope:** always.
- **Provenance:** 2026-07-12, seeded from AGENTS.md §8.

## Audience: internal-engineering

Voice for the internal theory/implementation notes (engineering co-workers who must trust
and build on the derivations). No rules captured yet — add them as runs surface them.

<!-- e.g. INT-1 — state each modeling assumption explicitly at the point it is used. -->

## Repo-local editorial rules (audience-independent, not shipped CORE)

<!-- Optional. Generalizable prose rules you want swept in THIS repo but too repo-flavored
     to ship as CORE. If one proves truly portable, promote it via a CORE-CANDIDATE in
     .claude/review-contributions.md. -->
