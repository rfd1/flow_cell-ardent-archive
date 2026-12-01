# Archive of Ardent-Technology-Solutions/flow_cell

A copy of every branch of the private repository `Ardent-Technology-Solutions/flow_cell`,
made on 1 December 2026, before that repository is retired. The work continues in
`rfd1/flow_cell`. Nothing here is developed further.

## What is here

- **Every branch of the Ardent repository, under its own name** (21 branches), with the head
  it had on 1 December 2026. Each head was compared with Ardent's after the copy: all equal.
- **Two pull-request heads whose branches had been deleted**, as the branches `pull/9-head`
  and `pull/17-head`. Their commits were on no branch.
- **This branch, `archive-index`**: this file and `pull-requests/`, the text of Ardent's 16
  pull requests and 2 issues (description, comments, reviews and review comments on the
  code), one Markdown file each, and `threads.json`, the same as returned by the GitHub API.

Ardent had no tags and no releases. Not copied: GitHub Actions logs, repository settings, and
the test-merge refs that GitHub makes for open pull requests.

## How it relates to `rfd1/flow_cell`

Ardent's `main` (`6cfb949`, the submitted manuscript, 31 July 2026) has 383 commits, from
12 February 2025. It is an ancestor of `rfd1/flow_cell`'s `main`, so that history is also
there. What exists only here is on the other branches: 101 commits, about 18 MB of files.
The Lean formalization (`claude/paper-proofs-lean-ssqh69`, Ardent pull request 18) was merged
into `rfd1/flow_cell` as its pull request 9.

Most merged pull requests were squash-merged, so the commits of their branches are only on
those branches.

## Branches

"In Ardent's `main`" says whether the branch head is an ancestor of Ardent's `main`.
"What it was" is the pull request's title, or the last commit's subject where there is no
pull request.

| Branch | Head | Last commit | In Ardent's `main` | Pull request | What it was |
|---|---|---|---|---|---|
| `main` | `6cfb949` | 2026-07-31 | is `main` | none | Add cover letter and submit manuscript |
| `align-full-newton-manuscript-story` | `d95593f` | 2026-03-27 | no | #3 (open) | Align full-Newton workflow and manufactured validation story |
| `assess/picard-new-mesh` | `83af48d` | 2026-03-26 | no | none | Assess Picard iteration on aligned memo mesh |
| `claude/devcontainer-claude-code` | `e1a097b` | 2026-07-12 | yes | none | Wire Claude Code into the devcontainer for revise-for-review |
| `claude/devcontainer-non-vscode-access-m77zih` | `bbe01eb` | 2026-07-12 | no | #14 (open) | Enable devcontainer use without VS Code |
| `claude/install-revise-for-review-plugin-cfyarp` | `282a6b3` | 2026-07-12 | yes | none | Onboard flow_cell to revise-for-review (config + knowledge seeds) |
| `claude/manuscript-peer-review-label-7hf9ho` | `7c4b158` | 2026-07-31 | no | none | Drop SUBMISSION_CHECKLIST.md in favor of the journal's own form |
| `claude/manuscript-review-simplify-jooyqa` | `b70a2b4` | 2026-07-13 | no | #15 (merged) | Move the symmetry-lemma proof to SI S3 and fold the two-sided remark into the reference-state assumption |
| `claude/paper-proofs-lean-ssqh69` | `12274d0` | 2026-09-16 | no | #18 (open) | Add Lean 4 formalization of manuscript proofs (22 modules, 7161 lines) |
| `copilot/check-float64-rebuild-status` | `8005ada` | 2026-04-03 | no | #10 (merged) | Mark float64 clean-rebuild CI gate closed |
| `copilot/create-2d-implementation-with-dolfinx` | `e97c346` | 2026-03-27 | no | #1 (merged) | Add iterative linear solver backend with GMRES + fieldsplit preconditioner |
| `copilot/fix-ci-dolfinx-container-issue` | `e54a5ce` | 2026-03-26 | yes | #2 (merged) | Add comment-triggered CI workflow to bypass per-commit approval for bot PRs |
| `copilot/fix-copilot-setup-scripts-workflow` | `8ee586e` | 2026-03-26 | no | #4 (merged) | Fix Copilot Setup Steps bootstrap execution on GitHub Actions |
| `copilot/fix-permission-denied-error` | `694398a` | 2026-05-05 | no | #13 (merged) | fix: shell script permissions + use devcontainer image in CI |
| `copilot/fix-tests-python-app-yml` | `e923821` | 2026-05-05 | no | #12 (merged) | Fix stale test assertions after Kirchhoff endpoint gate demotion |
| `copilot/implement-2d-code-dolfinx` | `7a23dfd` | 2026-03-25 | yes | none | Add in-progress nonlinear manufactured benchmark diagnostics |
| `copilot/review-track-a-current-work` | `85e33b6` | 2026-04-08 | no | #11 (merged) | Replace unverifiable L∞ margin hypotheses with computable iterate-local certificate |
| `copilot/update-agents-md` | `d0d763d` | 2026-04-03 | no | #7 (merged) | Update AGENTS.md to reflect first draft checklist and regularization experiments |
| `full-newton-memo-alignment` | `f41d035` | 2026-03-27 | no | none | Align memo diagnostics with full-Newton-first workflow |
| `pull/17-head` | `1ce05dc` | 2026-07-31 | no | #17 (merged) | Prepare submission package for Transport in Porous Media |
| `pull/9-head` | `f8aa089` | 2026-04-03 | no | #9 (merged) | Multi-k manufactured convergence sweep, two-layer theory-verifiable regularization framework, and agent prompts |
| `spike/memo-multiphenicsx-experimental` | `f49798b` | 2026-03-28 | no | #5 (merged) | Spike/memo multiphenicsx experimental |
| `tipm-submission-package` | `6106ba2` | 2026-07-31 | no | #16 (closed) | Prepare the TIPM main text: self-contained submission/ package in the Springer Nature template |

## Using it

```bash
git clone https://github.com/rfd1/flow_cell-ardent-archive
git -C flow_cell-ardent-archive checkout <branch>
```

To bring one branch into a clone of `rfd1/flow_cell`:

```bash
git fetch https://github.com/rfd1/flow_cell-ardent-archive <branch>
```
