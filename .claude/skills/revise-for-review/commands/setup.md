---
description: Onboard the current repo to revise-for-review — detect its layout, seed the per-repo Tier-B knowledge files, and (optionally) wire the marketplace into settings so collaborators auto-install.
argument-hint: "(no args) — run once per repo; safe to re-run (idempotent)"
allowed-tools: Read, Write, Edit, Glob, Grep, Bash
---

You are onboarding **the current repo** (the working directory, `${CLAUDE_PROJECT_DIR}`)
to the `revise-for-review` skill. The skill's method, scripts, CORE rules, and linter
ship read-only with the plugin under `${CLAUDE_PLUGIN_ROOT}`; this command seeds the
repo's **writable Tier-B** knowledge files from the bundled templates. Every write goes
to the project, never to the plugin. **Be idempotent:** if a target file already exists,
do not clobber it — show a diff against the template and let the user merge, or skip.

If `${CLAUDE_PLUGIN_ROOT}` is unset (you are running from the plugin's own source repo,
not as an installed plugin), use the `plugin/` directory that contains this command as
the template root.

## 1. Detect the repo's layout

Read-only first. Determine:
- Where `.tex` documents live (`Glob` `**/*.tex`, excluding `build/`, `out/`, any vendor
  dirs). Group them into likely **document classes** by directory and filename pattern
  (e.g. a `docs/` or `paper/` tree of manuscripts; a `presentations/*/main.tex` set of
  decks; `chapters/*.tex` of a thesis).
- The **build system**: presence of a `Makefile` (and which targets build PDFs), a
  `latexmkrc`/`.latexmkrc`, a `tectonic`/`Tectonic.toml`, or none. Propose the build
  command and output-PDF path per class accordingly.
- Whether the repo has a **house-style linter** already, or wants the shipped one.
- Whether a `CLAUDE.md` exists.

## 2. Propose `.claude/review-config.yaml`

From the detection, draft `${CLAUDE_PROJECT_DIR}/.claude/review-config.yaml` using
`${CLAUDE_PLUGIN_ROOT}/templates/review-config.template.yaml` as the schema. Fill in one
class block per detected class, with `recognize.path_glob`, `build`, `output_pdf`,
`lint`, `audience_default`, `render_gate`, `notes_ref`. **Ask only the genuinely
ambiguous things** (do not interrogate what you can detect):
- the build command + output-PDF path, if detection was inconclusive;
- the truth-source dir / which file wins on disagreement (for `truth_source_hierarchy`);
- the default audience per class (becomes a one-word confirm on later runs);
- any page/length limit;
- whether to use the shipped linter (`lint:` = the `python ${CLAUDE_PLUGIN_ROOT}/scripts/style_lint.py …`
  invocation) or `lint: "none"`.
Show the proposed YAML and get a confirm before writing.

## 3. Seed the Tier-B knowledge files (idempotent)

For each, create it from the template **only if absent**; otherwise report "exists,
skipped" and offer a diff:
- `.claude/review-notes.md`            ← `templates/review-notes.template.md`
- `.claude/writing-knowledge.md`       ← `templates/writing-knowledge-local.template.md`
- `.claude/review-contributions.md`    ← `templates/review-contributions.template.md`
- If using the linter, also seed:
  - `.claude/lint/rules.json`          ← `templates/lint-rules.local.template.json`
  - `.claude/lint/baseline.txt`        ← `templates/style_lint_baseline.template.txt`

Rewrite the audience-section placeholders in `writing-knowledge.md` to the real audience
keys you used in `review-config.yaml`'s `audience_default` fields.

## 4. Paste the portable house-style seed into `CLAUDE.md`

Append `${CLAUDE_PLUGIN_ROOT}/templates/claude-housestyle.fragment.md` into the repo's
`CLAUDE.md` under a "House style" heading (creating `CLAUDE.md` if it is absent). If a
House-style section already exists, show the fragment and let the user merge the missing
bullets rather than duplicating. The portable typography rules in the fragment match the
shipped linter; repo-specific notation rules are added later as runs surface them (and
mirrored into `.claude/lint/rules.json`).

## 5. (Optional) Wire the marketplace so collaborators auto-install

Offer to add to `.claude/settings.json` (project scope, committed) so anyone who clones
and trusts the repo is prompted to install the plugin:

```jsonc
{
  "extraKnownMarketplaces": {
    "<marketplace-name>": { "source": { "source": "github", "repo": "<owner>/<repo>" } }
  },
  "enabledPlugins": { "revise-for-review@<marketplace-name>": true }
}
```

Fill `<owner>/<repo>` and `<marketplace-name>` from how the user installed the plugin
(ask if unknown). Only do this if the user wants collaborators to get it automatically.

## 6. Report

Summarize what was created vs. skipped, the proposed `review-config.yaml` classes, and
the one or two facts still worth filling in `review-notes.md` (audience, purpose
pattern). Tell the user the skill is ready: invoking `revise-for-review` on a document
will now read this config and skip the cold-start interview.
