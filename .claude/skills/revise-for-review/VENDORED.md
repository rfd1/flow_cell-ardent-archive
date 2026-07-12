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

Edits to the plugin are made in the `rfd1/revision-skills` repo (the canonical source).
To pull an update into this repo, run the sync script from the repo root against a local
`revision-skills` checkout (pull it first so it's current):

```bash
(cd ../revision-skills && git pull)          # or wherever your clone lives
scripts/sync-revise-skill.sh ../revision-skills
git diff --staged -- .claude/skills/revise-for-review   # review, then commit & push
```

The script re-copies `plugin/{skills/revise-for-review/SKILL.md, scripts, knowledge,
references, commands, templates}` into this directory (flattening `SKILL.md` to `./SKILL.md`)
and re-applies the one-line fallback edit automatically. It is idempotent; it does not touch
this `VENDORED.md`. Then `git pull` where you run Claude Code — an existing skill reloads live,
so no container rebuild is needed unless the update introduced a new system dependency (a
Dockerfile change).

(If the script errors that it can't find the fallback sentence, the upstream "Where files
live" section changed — update the pattern in `scripts/sync-revise-skill.sh`.)

## Am I on the latest?

Each sync stamps the source commit into `SOURCE.md` (the `source-commit:` line). To check
whether this vendored snapshot matches your `revision-skills` clone without changing
anything:

```bash
(cd ../revision-skills && git pull)                       # make the clone current first
scripts/sync-revise-skill.sh --check ../revision-skills   # exit 0 = up to date, 1 = behind
```

It prints the vendored commit vs. the clone's HEAD. A `-dirty` suffix means the clone has
uncommitted plugin edits (commit them in `revision-skills` for clean provenance).

Repo-local knowledge the skill accrues at review time (`.claude/review-config.yaml`,
`.claude/review-notes.md`, `.claude/writing-knowledge.md`, `.claude/review-contributions.md`,
`.claude/lint/`) lives outside this directory and is never touched by an update.
