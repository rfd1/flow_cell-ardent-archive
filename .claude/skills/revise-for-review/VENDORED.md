# Provenance — vendored `revise-for-review` skill

This directory is a **vendored copy** of the `revise-for-review` plugin, installed as a
repo-local Claude Code project skill so `/revise-for-review` works in every session of
this repo (including Claude Code on the web, where there is no bind-mounted marketplace).

- **Source:** `rfd1/revision-skills` → `plugin/` (marketplace `rdj-skills`, plugin
  `revise-for-review`, v1.0.0, MIT, © Rob DeJaco).
- **What was copied:** the skill (`SKILL.md`) plus its runtime dependencies —
  `scripts/`, `knowledge/`, `references/`, `commands/`, `templates/`. The upstream
  `dev/` auto-improve harness, README, and marketplace scaffolding were intentionally
  left out.
- **Layout change:** in the source the skill lives at `plugin/skills/revise-for-review/`
  with its support dirs one level up under `plugin/`. Here everything is flattened so the
  support dirs sit **alongside** `SKILL.md`, making this directory the plugin root.
- **One edit to `SKILL.md`:** the "Where files live" section's `${CLAUDE_PLUGIN_ROOT}`-unset
  fallback was changed from "the `plugin/` directory two levels above this `SKILL.md`" to
  "the directory containing this `SKILL.md`" to match the flattened layout. No other content
  was modified.

## Updating

Re-copy `plugin/{skills/revise-for-review/SKILL.md,scripts,knowledge,references,commands,templates}`
from a fresh `rfd1/revision-skills` checkout into this directory (flattening `skills/revise-for-review/SKILL.md`
to `./SKILL.md`), then re-apply the one-line fallback edit above.

Repo-local knowledge the skill accrues at review time (`.claude/review-config.yaml`,
`.claude/review-notes.md`, `.claude/writing-knowledge.md`, `.claude/review-contributions.md`,
`.claude/lint/`) lives outside this directory and is never touched by an update.
