# Lessons

- When a request about "writing" could mean stdout logging or writing a log file, prefer clarifying that destination before implementing anything persistent.
- When the user asks for a TODO in a LaTeX manuscript, make it rendered text in the document unless they explicitly ask for a source-only comment.
- When a user asks for manuscript terminology help, prefer the least intrusive reviewer-safe wording first; do not introduce extra model constants unless the user explicitly wants a fuller formal definition.
- When explaining sign properties of a transformed variable, check both the sign of the integrand and the orientation of the definite integral before describing the function's range.
- When rewriting a nondimensionalized manuscript section, keep already dimensionless quantities in their existing notation unless a new symbol clearly improves readability; do not introduce a capital saturation variable by default.
- When cleaning up manuscript notation, preserve the established source-term and coefficient conventions (`P_+ - P`, direct linear structure) and avoid layering helper symbols like `F_N` or extra mobilities unless they clearly make the exposition easier to read.
- When transformed coefficients are reused after a variable change, introduce them at the first transformed strong-form equation and keep the same names downstream; avoid temporary hats or duplicate aliases unless they distinguish genuinely different objects.
- When a manuscript request asks to "write out the derivation," default to providing the derivation in chat unless the user explicitly asks for source edits.
- When stating regularity for fluxes in a strong-form PDE, do not assume continuity alone is enough; require interior differentiability or an explicitly weak-divergence space so `\nabla\cdot \mathbf{N}` is well defined in the intended sense.
- When the user asks to finish a long numerical test, keep polling and reporting heartbeat status until the run reaches a real verdict; do not stop at infrastructure or an early smoke result.
- When testing whether "Picard converges," distinguish pure fixed-point Picard from a damped/globalized Picard variant; do not treat a backtracking line-search failure as the definitive pure-Picard verdict unless the user explicitly asked for damped Picard.
- When a coefficient-sensitivity linearization includes all places the Newton variable enters the rescaled coefficients, call it Newton, not a Picard supplement; reserve Picard names for frozen-coefficient ablations.
- When building a LaTeX diff for a copied manuscript folder, compile from the canonical manuscript directory or set `LATEX_SOURCE_DIR` there so relative `\graphicspath` and bibliography files resolve.
- For raw mixed saddle-point matrix singular values, validate numerical nonsingularity with an absolute floating-point floor rather than a Frobenius-scaled dense-conditioning threshold; coefficient-norm singular values can have meaningful mesh scaling without indicating singularity.
- When a manuscript edit is paused because a computational artifact is missing, keep the remaining manuscript sentence as an explicit open task; if the user later changes the plan, rerun the matching computation and fill the sentence before regenerating final PDFs.
