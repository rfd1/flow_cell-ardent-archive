# Writing knowledge — local (audience sections + repo-local editorial rules)

This repo's **writable** editorial-rules file. The audience-independent CORE rules ship
with the plugin (read-only, at `${CLAUDE_PLUGIN_ROOT}/knowledge/writing-core.md`); this
file holds only:

- **Audience sections** — editorial rules that fire for one audience/venue this repo
  writes for. An audience rule may **override** a Core rule for that audience via an
  `Overrides: CORE-x` field.
- **Repo-local editorial rules** — generalizable-but-repo-flavored prose preferences you
  want swept here that are not yet (or never will be) shipped CORE.

The `revise-for-review` skill loads **Core (from the plugin) + the single Audience
section matching this run's audience** at the start of each run, applies them while
revising, and sweeps for them in §3. A new **audience-independent** rule discovered
during a run does NOT go here — it goes to `.claude/review-contributions.md` as a
`CORE-CANDIDATE` for central harvest. A new **audience-specific** rule goes here.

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

IDs are **stable** so they can be referenced. Use a short audience prefix (`JMS-1`,
`THESIS-1`, …). Provenance dates are allowed here (internal knowledge file).

---

## Audience: <name your first audience, e.g. the target journal>

<!-- No rules captured yet. Replace the heading with your real audience key (it must
     match an `audience_default` in review-config.yaml), then add rules in the schema
     above as runs surface them. Add one section per audience this repo writes for. -->

## Audience: <a second audience, e.g. internal / examiner / talk>

<!-- No rules captured yet. -->

## Repo-local editorial rules (audience-independent, not shipped CORE)

<!-- Optional. Generalizable prose rules you want swept in THIS repo but that are too
     repo-flavored to ship as CORE. If one of these turns out to be truly portable,
     promote it by adding a CORE-CANDIDATE to .claude/review-contributions.md. -->
