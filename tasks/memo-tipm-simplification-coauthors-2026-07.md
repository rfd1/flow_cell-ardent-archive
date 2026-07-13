# Memo to co-authors: July 2026 simplification pass on the TIPM manuscript

**From:** Rob (with agent assistance)
**Date:** 2026-07-13
**Scope:** presentation only. **No result, rate, fitted value, table entry, or figure
changed.** Every quantitative claim kept its value and its provenance; material moved
between the main text and the SI, or was stated once instead of several times. One
stated range was tightened, not changed: Section 5.2 now quotes the tabulated 115 to 125
spectral radius (Table S1) instead of the looser 110 to 130 of the earlier draft.

## Why

Between the draft you received on May 13 and the July revision rounds, the main text
grew from 16 to 20 rendered pages, mostly from the frozen-linearization diagnostics.
The solver-certificate story had come to be stated in five places (abstract, highlights,
introduction, end of Section 4, Section 5.2, and again in the Discussion), and
Section 5.1 repeated the SI's closure construction nearly verbatim. This pass restores
the proportions around the paper's contribution – the calibrated chain from the 2D
model through the symmetry reduction and mixed finite elements to the two-parameter fit
(6.57% gas / 5.92% water) – while keeping the analysis intact.

## Sizes

| Version | Rendered words | Pages |
|---|---|---|
| May 13 draft sent to you (`bd1104e`) | 8,097 | 16 |
| Pre-simplification (July 13, `81d312b`) | 10,636 | 20 |
| After this pass | 9,575 | 18 |

The residual growth over the May draft is the genuinely new content from the July
rounds: the dry-nitrogen exact-balance formulation, the three formal assumptions with
measured coefficient floors, the Newton-vs-frozen decomposition with its error map, and
the Statements and Declarations block.

## What moved where

| Item | Was | Now |
|---|---|---|
| Lemma 1 (symmetry) proof | Full ~70-line induction in Section 3 | Statement + 4-sentence sketch in Section 3; full proof in SI S3 beside the density lemma it uses |
| Two-sided saturation remark | 20-line Remark 1 after Assumption 3 | Two sentences of prose after Assumption 3 |
| Newton decomposition + error map | Derived at end of Section 4, re-narrated in 5.2, re-derived in Discussion | One paragraph at end of Section 4 (Weyl/Banach cited, not derived); one quantitative sentence in 5.2 (measured spectral radius 115–125); Discussion cites 5.2 |
| Certificate narration in 5.2 | ~475 words restating SI Table S1/S2 numbers | Halved; per-level numbers live in SI Tables S1–S2 |
| Dry-end cap construction | Full construction in Section 5.1 | Two-sentence summary in 5.1; construction in SI S2 with the admissibility discussion that motivates it |
| Wet-end extension polynomials + junction curvatures | Displayed in Section 5.1 (duplicating SI S2.4) | Matching conditions and imposed values (s_ℓ, M1, M2) stay in 5.1; polynomials and curvature numbers single-homed in SI S2.4 |
| Dry-N2 budget identity derivation | Displayed + derived in Section 5.3 | Two sentences in 5.3; identity, derivation, and interpretation in the SI S1 mass-conservation passage |
| Reduced scalar-search display | argmin display in Section 6 | One sentence |
| Regularization-sensitivity recap | Full paragraph of numbers in Section 6 | One sentence + SI S2 pointer (numbers single-homed in SI Table S3) |
| Abstract / highlights | Centered on singular-value measurements | Lead with the model-to-measurement chain; close on the 6.57%/5.92% fit; one sentence on the solvability/diagnostics work |
| SI duplicates | E2 definition, rate-fit model, and certificate narrative stated in both documents | Single-homed (definitions in main Section 5.3; diagnostics interpretation in SI S1) |

## Reading advice

The latexdiff against the May 13 draft is noisy by design – whole blocks moved between
documents – so please read the new PDF fresh and use this memo as the map. Section
order, theorem/assumption numbering, all tables, both figures, and all reported values
are unchanged.
