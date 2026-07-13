# Prompt for the next agent (copy-paste as the task message)

---

Enter plan mode and prepare an execution plan for the TIPM dry-form switch and review-comment revision, then execute it after approval.

**Start by reading, in this order:**
1. `tasks/todo-tipm-dry-form-and-review.md` — the approved work specification. Treat it as the authoritative scope and direction: the decisions in it (dry-N₂ gas balance in the code, keep the code's outlet trace row, revise the manuscript with the revise-for-review skill, latexdiff base `bd1104e`, two-commit structure) were made by the user and are not open for re-litigation.
2. `AGENTS.md` — operating manual, especially §7 (intellectual honesty/pushback) and §8 (TIPM manuscript rules + hard gates).
3. `git show 63f49fe` — Rob's review commit: 12 `\comment{...}` annotations + direct edits in `latex/manuscript_tipm.tex`. Note `\comment` is undefined, so HEAD's manuscript does not compile until the markers are resolved.
4. `revision-skills/plugin/skills/revise-for-review/SKILL.md` — the skill that governs Phase C. The repo is a cold start (no `.claude/review-config.yaml`); proposed onboarding values are in the todo.
5. The project memory `~/.claude/projects/-workspace-flowcell/memory/tipm-humid-gas-conventions.md` — CAUTION: it describes the humid-gas system as ground truth; this task *changes* that. Update the memory at the end (the todo's housekeeping item).

**Your planning obligations (before ExitPlanMode):**
- Re-verify the todo's line anchors against the current working tree (they were taken at `63f49fe`; do not trust them blindly).
- Confirm the load-bearing facts yourself before editing: the manuscript pipeline runs `formulation="kirchhoff"` with `cgw_gradient_model="full"`; the code's dry source is `(P_feed + P_gw − P)`; the pre-E5 observable formulas at `git show bd1104e:src/flowcell_1d/flow_cell.py` are the revert target; the old dry-form equations at `git show bd1104e:latex/manuscript_tipm.tex` (eq:20/33/35/36, a-form, discrete-a0) are the manuscript reversion reference — EXCEPT the trace row (eq:36e stays in its current V_P(1) form) and the Assumption-block architecture (kept, with Assumption 1 moving to Section 2 per the todo's item C2-6).
- The plan must preserve these hard constraints: the passage at manuscript lines ~617–622 (elliptic-regularity citations) is NOT edited — only its `\comment` marker is removed; the `sec:si-continuation` label string is kept even though the displayed "continuation" terminology is renamed to "regularization"; deleted Funding/Competing-Interests paragraphs are restored (mandatory for Springer/TIPM); verify-contract phrasings in `scripts/verify_manuscript_artifacts.py` (FIT_VALUE_PATTERNS inline forms, Table-1 row labels, Table-S1 column order) are preserved.
- Sequence: Phase A (code, commit 1, gated by unit + integration tests) → Phase B (artifact regeneration ≈1–1.5 h on the dolfinx env; STOP and report if the refit moves K* or Q_π* by >10%) → Phase C (manuscript + SI via the revise-for-review skill; all 12 comments; dry-form reversion; regenerated numbers) → Phase D (adversarial review, full gates, latexdiff vs `bd1104e` for BOTH documents, commit 2, housekeeping).
- Environment: `/dolfinx-env/bin/python3`; `export PYTHONPATH="/workspace-flowcell/src:$PYTHONPATH"` — never overwrite the ambient PYTHONPATH.

**Deliverables at the end of execution (per the todo's verification section):** green gates (`pytest tests/unit -q`, integration test, `make verify-artifacts`, `make latex`, `make latex-si`, `git diff --check`), the rendered-PDF comment→evidence table from the skill's §7 gate, both latexdiff PDFs against `bd1104e`, two commits with the `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>` trailer, updated memory/checklist/todo review section, and — in your chat report — the comment-8 explanation text from the todo (the user asked for it in chat, not in the manuscript).

If anything you find contradicts the todo (an anchor that moved, a formula that doesn't match, a gate that can't run), surface it in your plan rather than silently adapting.

---
