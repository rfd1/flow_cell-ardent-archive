# Track 3B Part 1 Review

## Summary

Here is the honest summary of what we did, and why the result does not seem
successful enough for the manuscript.

- We implemented the Track A code path for a local discrete stability
  certificate: localized diagnostics, restricted coercivity on
  `Z_h = ker(B_h)`, witness localization, and
  `-stability-certificate.csv` outputs in the manufactured workflow.
- We added manuscript text in
  `research/papers/manuscripts/memo-new-linearization.tex` and
  `research/papers/manuscripts/flow-cell.tex` trying to make the local
  discrete theorem the main theorem story.
- We also added a pedagogical bridge note in
  `research/papers/manuscripts/coercivity-solvability-bridge.tex` to explain
  how coercivity relates to solvability of `Ax=b` and the mixed KKT system.
- The new certificate did produce meaningful diagnostics on real manufactured
  runs: for example, the `auto` policy had a positive, nearly flat local
  coercivity constant, while several more aggressive policies had large
  negative values.
- But we did not get a rate-bearing theorem. The new result is a discrete
  invertibility/stability theorem, not an a priori error estimate or
  convergence-rate theorem.
- The manuscript integration was not successful. The story became "we can
  certify the frozen discrete subproblem after assembly," which is
  mathematically legitimate but not a strong centerpiece for a manufactured
  solution validation section.

## Assessment

The main criticism is likely correct.

The purpose of a manufactured linear benchmark is to compare observed
convergence against theory, even if only for one frozen linear subproblem.
A theorem whose main conclusion is essentially "the assembled discrete linear
system is well posed" is much weaker for the paper, especially if it is
evaluated after assembly and after solve setup. That makes it more useful as
an internal diagnostic or as an ingredient for later Newton-Kantorovich work
than as a flagship manuscript theorem.

The main caveat is:

- The local certificate is not completely tautological.
- A solver succeeding in practice is not the same as a quantitative
  well-posedness result.
- `lambda > 0` on `ker(B)` plus inf-sup gives an inverse bound, not just a
  yes/no rank statement.
- That matters for conditioning, robustness, policy comparison, and possibly
  Phase 4b Newton-Kantorovich work.

But even with that caveat, the conclusion is still:

- As a paper result, this is probably too post hoc and too weak relative to
  what the manufactured study is supposed to validate.
- It should likely be demoted to a short remark, appendix note, or internal
  diagnostic rather than kept as the main theorem story.

## Suggested Next Step

The next attempt should be aimed at a rate-relevant theorem for the frozen
linear manufactured problem, or else a clear decision that no such theorem is
currently reachable and the paper should avoid overclaiming.

Better targets include:

- a mixed-method quasi-optimality theorem for the frozen linearized subproblem;
- an a priori error estimate in the natural norm(s);
- a best-approximation result;
- or an expected convergence-rate theorem for the discrete spaces in use.

That would align with why the manufactured convergence study exists in the
first place.

## Prompt For Another Agent

```text
Review the current Track A work with a skeptical finite-element-analysis mindset and try again from first principles.

Context:
- The repo currently contains a local discrete well-posedness / restricted-coercivity theorem in:
  - `research/papers/manuscripts/memo-new-linearization.tex`
  - `research/papers/manuscripts/flow-cell.tex`
- There is also a pedagogical note:
  - `research/papers/manuscripts/coercivity-solvability-bridge.tex`
- The code-side Track A certificate machinery is implemented and emits stability sidecars.
- However, the current theorem is fundamentally a discrete invertibility/stability result for one frozen mixed linear system, not a convergence-rate theorem.

Core concern:
- This is probably not a strong manuscript result for a manufactured linear benchmark.
- The purpose of the manufactured benchmark is to compare observed convergence rates against theory, even if only for one frozen linear subproblem.
- A theorem that mainly says "the assembled discrete linear system you solved is well posed" feels too post hoc and not very valuable as the main paper theorem.

Your task:
1. Audit the current Track A theorem story and say clearly whether it should be:
   - kept as a main theorem,
   - demoted to a short remark or appendix theorem,
   - or removed from the manuscript-facing theory story entirely.
2. Investigate whether the frozen manufactured linear subproblem can support a stronger theorem that is actually relevant to convergence studies:
   - a mixed quasi-optimality theorem,
   - an a priori error estimate,
   - a norm-equivalent best-approximation result,
   - or an expected convergence-rate result for the discrete spaces in use.
3. Be explicit about the norm(s) in which such a theorem would naturally live.
4. Decide whether the trace-strengthened norm `||·||_{Q_{h,Gamma}}` should appear in a rate theorem, or whether it is only useful for stability bookkeeping.
5. If a rate-bearing theorem is feasible, sketch exactly what assumptions, lemmas, and manuscript restructuring would be needed.
6. If it is not feasible, say so plainly and recommend the best honest manuscript position.

What I want back:
- Findings first, with severity and candor.
- Then the missing theorem target you recommend.
- Then a concrete manuscript strategy:
  - what stays in `flow-cell.tex`,
  - what stays in `memo-new-linearization.tex`,
  - what gets demoted to appendix or internal note.
- Then, if justified, implement the manuscript rewrite to reflect that recommendation.

Important perspective:
- Do not be impressed by the current local certificate just because it is computable.
- Judge it by manuscript value for a manufactured convergence study.
- Distinguish carefully between:
  - solvability of a single assembled discrete linear system,
  - quantitative inverse bounds,
  - a priori FEM error theory,
  - and actual convergence-rate predictions.
- Be willing to conclude that the current Track A direction was the wrong target.
```

## Bottom Line

The work was not useless, but it did not hit the right manuscript target.
The strongest current value of the local certificate is as:

- an internal diagnostic;
- a possible Phase 4b inverse-bound input;
- and maybe a brief explanatory sentence in the paper.

It does not currently justify being the main theorem for the manufactured
convergence story.
