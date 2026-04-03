Review the current Track A approach in this repo with an open mind.

Focus on whether promoting the iterate-local assembled discrete theorem to the
headline result is sound and honest, whether the code-side
stability-certificate implementation is the right computational validation
story, and what the best next step is to actually finish Track A.

Context:

- We implemented localized parameter diagnostics and an assembled
  restricted-coercivity certificate on `Z_h = ker(B)` in the memo backend.
- We rewrote the manuscripts so the local discrete theorem is the headline
  result and the old mesh-uniform theorem is supplementary.
- We validated the artifact path on real manufactured cases for `k=1`,
  policy=`auto` and `exact-newton-nu-1e-2`, but the full seven-policy
  `k=1,2` sweep is still unfinished.

Please inspect these files in particular:

- `research/papers/manuscripts/memo-new-linearization.tex`
- `research/papers/manuscripts/flow-cell.tex`
- `src/flowcell/memo_backend/stability.py`
- `src/flowcell/memo_backend/constitutive.py`
- `src/flowcell/memo_backend/manufactured.py`
- `scripts/run_memo_manufactured_convergence.py`

What I want from you:

1. A candid review of the approach, especially any conceptual risks or
   overclaims.
2. Whether the current theorem/manuscript framing is the right way to present
   this work.
3. Whether Track A should be considered closed only after the remaining
   manufactured evidence sweep, or if another step is more important.
4. A concrete recommended next step, with rationale.

Please do not make code changes. Return findings first, then open
questions/assumptions, then your recommended next step.
