import Mathlib

/-- Smoke test: Mathlib is available. -/
theorem flowcell_smoke (x : ℝ) (hx : 0 < x) : 0 < x ^ (2 : ℝ) := by positivity
