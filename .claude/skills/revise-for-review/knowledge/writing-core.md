# Writing knowledge — CORE (shipped, read-only)

Portable editorial judgment for drafting and revising LaTeX documents — the
generalizable, audience-independent writing preferences that should stop the same
comment from being given twice, in any repo. The `revise-for-review` skill loads this
at the start of every run, applies it while drafting/revising, and sweeps for it in its
§3 pass.

**This file ships with the plugin and is read-only.** A review run never edits it. A
new audience-independent rule discovered during a run is written as a `CORE-CANDIDATE`
to the consumer repo's `.claude/review-contributions.md` outbox; the maintainer
harvests it, validates it behind the eval gate, and ships it here in a later plugin
version. Repo-local editorial rules and per-audience rules live in each repo's writable
`.claude/writing-knowledge.md`, not here.

**This file holds audience-independent editorial judgment only.** Other homes exist;
route a lesson here (as a CORE candidate) only if it is none of them:

- **Mechanical** typography/LaTeX (em-dashes, `\!\cdot\!`, non-native `.md` macros,
  inline display math) → the linter (`scripts/style_lint.py` + the repo's
  `.claude/lint/rules.json`) and the `CLAUDE.md` house-style section, carrying a
  `[rule-id]`.
- **Repo-specific notation or structure** (a repo's symbol choices like `R`-vs-rate or
  `\lambda`-vs-flux, a scaling-section shape) → the repo's `CLAUDE.md` house-style
  section.
- **A repo fact** (a parameter's truth-source `file:line`, a document's
  audience/journal, a page limit) → the repo's `.claude/review-notes.md`.
- **Audience-specific** editorial judgment (a rule that fires only for one journal /
  examiner / venue) → the matching Audience section of the repo's
  `.claude/writing-knowledge.md`, with an `Overrides: CORE-x` field if it conflicts
  with a Core rule for that audience.
- **A gap in the review *method* itself** (a class of error the sweep missed, a build
  gotcha) → the outbox as a `METHOD-GAP`.

A rule belongs here when **all** of these hold: it is **generalizable** ("would I give
this comment on a different paragraph?"), it is **judgment, not mechanical** (no regex
could catch it), it is **portable** (about the writing, not about one model's notation
or a specific number), it is **audience-independent**, and it is **about the
prose/structure, not the method**.

## How this file is used

- **Load** (skill Inputs / §0). The skill loads **Core from here** plus the single
  **Audience** section matching the run's audience, from the repo's
  `.claude/writing-knowledge.md`. On conflict, an audience rule that names a Core rule
  in its `Overrides:` field wins *for that audience*; otherwise Core applies.
- **Apply** (drafting/revising). Loaded rules act as pre-loaded principles alongside
  the skill's P1–P9.
- **Sweep** (skill §3). Every loaded rule is a sweep target, exactly like P1–P7: the
  document is checked for every instance, not only where a reviewer marked one. This is
  the half that actually stops the repeat comment.

## Rule schema

Each rule is one subsection:

```
### CORE-<n> — <short imperative title>
- **Imperative:** the directive, stated as an instruction.
- **Rationale:** the editorial reason it holds.
- **Relates:** the skill principle it elaborates (P1–P9), or `new`.
- **Scope:** when it fires (`always`, `results sections`, `abstracts`, …).
- **Example:** optional before → after; REQUIRED when the imperative is hard to
  apply from its statement alone. (Examples may draw on the repo a rule was first
  elevated from; the imperative is what generalizes.)
- **Provenance:** date + one-line origin (which run/comment surfaced it).
```

IDs are **stable** so an audience rule can override a Core rule by name. Provenance
dates are allowed here: this is an internal knowledge file, not a published `docs/`
document, so the "no `(added DATE)` blocks" rule does not apply.

---

## Core (audience-independent)

### CORE-1 — Lead every displayed equation with prose; define each symbol at first use
- **Imperative:** Treat a displayed equation (or a weak/variational form) as a clause
  in a sentence, not a figure. Lead into it with prose, and name every symbol it
  introduces in the surrounding text or a definitions table right where it appears —
  never deferred with an "introduced where it first appears" promise that sends the
  reader hunting. Define every bilinear and linear form explicitly rather than gesturing
  at it. When many groups appear at once, collect them in a definitions table (symbol,
  formula, magnitude, where each enters) before the equation that uses them.
- **Rationale:** A reader should never have to hunt forward for a definition; an
  equation that arrives cold forces a re-read and hides whether it is even correct.
- **Relates:** P1 (define before use), P3 (respect document order).
- **Scope:** always.
- **Provenance:** 2026-06-24, migrated from a repo CLAUDE.md house-style section;
  originally elevated from energy-doc review comments ("Equations need to be written
  like they are parts of a sentence … nobody knows what the equation means", "never
  present a weak form without defining all forms").

### CORE-2 — No dead alternatives
- **Imperative:** State the chosen formulation directly, on its own terms. Do not
  describe an approach you know is wrong and will not use, even to motivate or contrast
  the one you do use — naming a discarded alternative forces the reader to load a dead
  idea before the live one and reads as re-litigating a settled choice.
- **Rationale:** The reader wants the live idea, not a tour of the rejected ones;
  contrast-with-the-wrong-thing is a draft-thinking artifact, not exposition. This is
  the contrapositive of CORE-3: not just no revision history, but no dead alternatives.
- **Relates:** P4 (no tangents / out-of-scope).
- **Scope:** always.
- **Example:** Do not write "a Dirichlet inlet over-determines the problem, so instead
  we use …"; state the Danckwerts inlet condition directly and say what it enforces.
- **Provenance:** 2026-06-24, migrated from a repo CLAUDE.md house-style section;
  elevated from an energy-doc review (a caption calling a condition "no longer used"; a
  paragraph motivating the live inlet by first describing the rejected one's failure).

### CORE-3 — Write for a first-time reader, not one who followed the revision history
- **Imperative:** A document must read as a standalone reference for someone new to it.
  State the result directly; no revision-history framing ("the previous version said X",
  "we corrected on date Z", "Stage C/D", "ASYMPTOTIC vs NUMERICAL", "this is the
  load-bearing observation"), and no dated "(added …)" blocks. Revision context belongs
  in commit messages, PR descriptions, and project logs — not the document. The same
  holds for docstrings of public entry points and user-facing enum values: describe what
  the thing does, not the staged path that produced it.
- **Rationale:** Revision scaffolding is meaningful only to someone who watched the
  document change; to everyone else it is noise that obscures the current state.
- **Relates:** P2 (say it once), P4 (no tangents).
- **Scope:** always — the document body. Project logs are exempt; they are where
  revision history is supposed to live.
- **Provenance:** 2026-06-24, migrated from a repo CLAUDE.md "Don'ts" section.

### CORE-4 — Derive a limit's structure; don't assert a too-strong claim verbatim
- **Imperative:** When a reviewer's stated claim is directionally right but literally
  too strong, write the precise version rather than copying the overstatement. State
  what the singular limit actually does — which balance survives it, what becomes
  indeterminate, what is slaved to what — instead of asserting a sweeping negative
  ("there is no X") that a careful reader can falsify. A derivation that shows the
  mechanism is both correct and more convincing than the slogan it replaces.
- **Rationale:** A truth source must withstand a skeptical re-derivation; an
  overstated claim invites the "I don't believe you" the reviewer would otherwise
  raise. Precision is what makes the claim defensible.
- **Relates:** P7 (correctness), new.
- **Scope:** always, but especially singular-perturbation / asymptotic / limiting
  arguments.
- **Example:** Not "there is no outer limit for temperature" (false — the conduction
  term is regular and T has a bulk field); instead "T has an outer field, but its
  reaction-heat source survives the ε→0 limit as the indeterminate `Da·R̂` (= the
  finite equilibrium rate `∇·N`), so it cannot be dropped by invoking the species
  equilibrium; T is solved with the species."
- **Provenance:** 2026-06-24, from an asymptotics temperature-treatment review (major
  comment 1): the reviewer's "show there is no outer limit for temperature" was
  reframed to the precise indeterminate-source statement.

### CORE-5 — Build a derivation in dependency order; never argue in a circle
- **Imperative:** Each step may rest only on what is already established. Do not
  justify a term as subleading by appealing to a dominant balance you have not yet
  presented, and do not reuse a distinguished-limit (or closure) result to prove the
  very thing that result depends on. If step B needs result A, derive A first; if two
  results are mutually coupled, derive them together in one place rather than letting
  each silently assume the other.
- **Rationale:** A skeptical reader follows the logic forward; a forward reference or
  a self-referential proof reads as hand-waving even when the conclusion is correct,
  and it hides genuine gaps.
- **Relates:** P7 (correctness), CORE-4.
- **Scope:** always, especially asymptotic / dominant-balance / matched-layer
  arguments.
- **Example:** Fix the distinguished limit `δ=√ε` from the diffusion–reaction balance
  *first*, then rank curvature/axial/convection as subleading against it (not "the
  curvature term is subleading" before any balance is shown); and prove temperature
  smoothness from the already-established `Da_s=δ⁻²`, in the same merged section as the
  species limit it is coupled to through `κ`, rather than re-asserting `Da_s=δ⁻²` to
  prove it.
- **Provenance:** 2026-06-24, asymptotics review: circular curvature/temperature
  arguments reordered into one dependency-ordered "which fields develop a layer"
  section.

### CORE-6 — Motivate each reformulation and approximation where you introduce it
- **Imperative:** When you introduce a change of variables, an invariant set, or any
  reformulation, say in the same breath what it buys (and minimise how many such
  transforms the reader must learn). When a result is an approximation, state at the
  point it is made that its accuracy is bounded/quantified and where — do not leave the
  reader anxious until a later section. Prefer a table to parallel per-case prose
  paragraphs that compare the same quantities across cases.
- **Rationale:** A reformulation the reader must decode without a stated payoff, or an
  approximation whose error appears only pages later, both cost trust; parallel prose
  paragraphs bury a comparison a table makes scannable.
- **Relates:** P3 (document order), P5 (no over-explanation), P6 (tables not bullets).
- **Scope:** always.
- **Example:** Introduce the reaction invariants as "the combinations the reaction
  leaves unchanged, which separate the slow modes from the reactive one" (not bare);
  label the closed form "a linearised-about-equilibrium approximate form" and point to
  the depletion bound + BVP that license it *where it is derived*; replace the
  Absorber/Stripper paragraphs with one comparison table.
- **Provenance:** 2026-06-24, asymptotics review.
