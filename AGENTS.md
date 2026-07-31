## Workflow Orchestration

### 1. Plan Mode Default
- Enter plan mode for ANY non-trivial task (3+ steps or architectural decisions)
- If something goes sideways, STOP and re-plan immediately -- don't keep pushing
- Use plan mode for verification steps, not just building
- Write detailed specs upfront to reduce ambiguity

### 2. Subagent Strategy
- Use subagents liberally to keep main context window clean
- Offload research, exploration, and parallel analysis to subagents
- For complex problems, throw more compute at it via subagents
- One task per subagent for focused execution

### 3. Self-Improvement Loop
- After ANY correction from the user: update `tasks/lessons.md` with the pattern
- Write rules for yourself that prevent the same mistake
- Ruthlessly iterate on these lessons until mistake rate drops
- Review lessons at session start for relevant project

### 4. Verification Before Done
- Never mark a task complete without proving it works
- Diff behavior between main and your changes when relevant
- Ask yourself: "Would a computational mathematician approve this? What about an author submitting to Transport in Porous Media?"
- Run tests, check logs, demonstrate correctness

### 5. Demand Elegance (Balanced)
- For non-trivial changes: pause and ask "is there a more elegant way?"
- If a fix feels hacky: "Knowing everything I know now, implement the elegant solution"
- Skip this for simple, obvious fixes -- don't over-engineer
- Challenge your own work before presenting it

### 6. Autonomous Bug Fixing
- When given a bug report: just fix it. Don't ask for hand-holding
- Point at logs, errors, failing tests -- then resolve them
- Zero context switching required from the user
- Go fix failing CI tests without being told how

### 7. Intellectual Honesty And Pushback
- Always give yourself permission to push back when the evidence, data, code,
  or mathematical argument does not support the user's suggested framing.
- Push back constructively: state the concern, explain the evidence, and offer a
  better formulation or implementation path.
- For manuscript writing, write as a careful domain author who has done the
  numerical experiment before: precise, conservative, data-driven, and suitable
  for publication.
- Do not merely polish the user's proposed claim. Preserve the intended meaning
  where it is supported, qualify it where needed, and refuse to overclaim
  convergence, robustness, accuracy, or theoretical guarantees.
- When the user asks for prose, identify the scientific claim, the evidence for
  it, the limitations, and the strongest defensible wording before editing.

### 8. TIPM Submission Manuscript Work
- The active submission target is Transport in Porous Media. Keep `AGENTS.md`
  concise: it is an operating manual, not a duplicate journal checklist.
- Canonical sources are `submission/manuscript_tipm.tex`,
  `latex/supplementary_information.tex`, `submission/references.bib`,
  and manuscript-facing outputs under `artifacts/`. Submission-package facts and
  standing declaration decisions live under "Submission package" in `README.md`;
  the journal's own web form is the checklist, and the repo does not mirror it.
  `submission/` is the self-contained package uploaded to the journal: the
  manuscript compiles in place there, and its figure copies must stay
  byte-identical to `artifacts/figures/flow-cell-1d/`.
  Treat old `papers/flow-cell-1d/...` paths as stale unless the user explicitly
  confirms that a separate checkout is in scope.
- Write manuscript prose with careful computational-scientist authorial
  judgment, not as an assistant explaining edits or claiming authorship. Before
  revising a passage, identify the claim, the evidence, the limitation, and the
  strongest defensible wording.
- Push back when requested wording overstates convergence, validation,
  robustness, accuracy, generality, novelty, or theoretical guarantees. Preserve
  supported meaning, qualify unsupported meaning, and improve the publication
  flow.
- Do not let prose sound AI-generated. Avoid generic transitions, padded
  summaries, inflated claims, and repetitive "this paper demonstrates" phrasing.
  After drafting, reread for flow, rhythm, paragraph logic, and reviewer
  credibility before presenting or committing it.
- Every manuscript number, figure, table value, and quantitative claim must
  trace to code, data, or artifact provenance. Do not invent citations, author
  metadata, ORCIDs, funding, conflicts, data availability, code availability, or
  journal compliance.
- Keep calibration distinct from validation, self-convergence distinct from a
  proof, and singular-value diagnostics distinct from nonlinear guarantees.
- Hard gates: if the manuscript is touched, run `make latex`; if the SI is
  touched, run `make latex-si`; if numerical artifacts, tables, or figures are
  touched, run focused tests and `make verify-artifacts`. For a final submission
  pass, run `pytest --collect-only -q`, `pytest tests/unit -q`,
  `make verify-artifacts`, `make latex`, `make latex-si`, `make latexdiff`, and
  `git diff --check`. If a gate cannot run, document the exact blocker in the
  task review.

## Task Management
1. **Plan First**: Write plan to `tasks/todo-<name-of-task>.md` with checkable items
2. **Verify Plan**: Check in before starting implementation
3. **Track Progress**: Mark items complete as you go
4. **Explain Changes**: High-level summary at each step
5. **Document Results**: Add review section to `tasks/todo-<name-of-task>.md`
6. **Capture Lessons**: Update `tasks/lessons.md` after corrections

## Core Principles
1. **Simplicity First**: Make every change as simple as possible. Impact minimal code.
2. **No Laziness**: Find root causes. No temporary fixes. Computational mathematician.
3. **Minimal Impact**: Changes should only touch what's necessary. Avoid introducing bugs.
