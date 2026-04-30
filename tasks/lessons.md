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
