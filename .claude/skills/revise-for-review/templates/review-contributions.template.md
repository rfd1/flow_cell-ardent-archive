# Review contributions (outbox — portable lessons headed to the central plugin)

The `revise-for-review` skill writes here in §8 when a lesson is **portable** (it would
help every repo, not just this one) but the skill can't apply it locally because the
method and CORE rules ship read-only with the plugin. Two kinds of entry:

- **`CORE-CANDIDATE`** — a generalizable, audience-independent editorial rule that
  belongs in the shipped CORE set (`writing-core.md`). It passed the portability test:
  generalizable, judgment-not-mechanical, not tied to this repo's notation or a number,
  about the writing not the method.
- **`METHOD-GAP`** — a gap in the review method itself (a class of error the §3 sweep
  missed, a build/`pdftotext` gotcha, a better heuristic, a recurring P7 pattern) that
  would become a `SKILL.md` change.

Repo-specific lessons do **not** go here — they go to this repo's `CLAUDE.md`,
`.claude/review-notes.md`, `.claude/review-config.yaml`, or `.claude/writing-knowledge.md`.

The maintainer's `dev/harvest_contributions.sh` (in the plugin's source repo)
periodically pulls this file from the trusted repos, dedupes by `dedupe-key`, runs the
eval-gated promotion, ships the result via a plugin `version` bump, and prunes the
promoted entries from this file. Until an entry is promoted-and-pruned, leave it here.

## Entry format

```
### <TYPE> <dedupe-key> — <one-line title>
- **type:** CORE-CANDIDATE | METHOD-GAP
- **dedupe-key:** short-stable-slug          # the same lesson from N repos shares this
- **repo:** <repo-name> @ <short-commit>     # filled at capture; helps the maintainer
- **triggering case:** what happened (1–2 lines).
- **proposed change:** for CORE-CANDIDATE, the rule text in CORE schema; for METHOD-GAP,
  the specific SKILL.md section + wording.
- **principle:** P1–P9, a CORE-n it amends, or `new`.
- **status:** open                            # the maintainer flips this on harvest
```

`dedupe-key` is the important field: pick a short, stable slug describing the lesson
(`tables-over-parallel-prose`, `render-gate-tectonic-footnote-order`), so the same
lesson contributed from three repos collapses to one (which is *stronger* evidence, not
noise). Before adding a `CORE-CANDIDATE`, read
`${CLAUDE_PLUGIN_ROOT}/knowledge/writing-core.md` — if the rule already ships, don't
contribute; apply it and note the no-op.

---

<!-- New entries below this line. Newest first. -->
