import FlowCell.SaddlePoint.MixedSpaces

/-!
# Continuity of the frozen forms (SI, "Continuity of the frozen forms", lines 1215-1235)

The SI paragraph "Continuity of the frozen forms" records the bounds

  `|a_{0,h}(q_h, q̂_h)| ≤ C_{a,h}(q̄_h) ‖q_h‖ ‖q̂_h‖`,
  `|b(q_h, w_h)| ≤ C_{b,h} ‖q_h‖ ‖w_h‖`,
  `|b_c(w_h, q̂_h)| ≤ C_{c,h} ‖w_h‖ ‖q̂_h‖`,

"these constants may depend on the fixed mesh and on the frozen state, which is sufficient
for the finite-dimensional result used in the main text". This file states them for the
abstract mixed spaces of `MixedSpaces.lean` (`bForm_continuity`, `bcForm_continuity`,
`a0Form_continuity`), for traceability.

## Remark

In finite dimension every bilinear form is continuous (`exists_continuity_const`: a linear
map between finite-dimensional normed spaces is continuous,
`LinearMap.toContinuousLinearMap`, and a continuous bilinear map is bounded by its operator
norm, `ContinuousLinearMap.le_opNorm₂`). The paper's continuity constants therefore impose no
restriction on the discrete problem, and they are not a hypothesis of the abstract
saddle-point theorem `saddle_point_solvable` (`Abstract.lean`); this is finding 2 of the
project `README.md` ("Continuity of the forms is automatic in finite dimension and is not a
hypothesis anywhere"). The SI's Cauchy-Schwarz and trace-continuity argument would give
explicit constants, which the finite-dimensional result does not need.
-/

namespace FlowCell.SaddlePoint

section abstract

variable {Q W : Type*} [NormedAddCommGroup Q] [NormedSpace ℝ Q] [FiniteDimensional ℝ Q]
  [NormedAddCommGroup W] [NormedSpace ℝ W] [FiniteDimensional ℝ W]

/-- **Every bilinear form on finite-dimensional normed spaces is continuous**: there is
`C ≥ 0` with `|B(q, w)| ≤ C ‖q‖ ‖w‖` for all `q`, `w`. The constant is the operator norm of
`B` viewed as a continuous bilinear map `Q →L[ℝ] W →L[ℝ] ℝ`. -/
theorem exists_continuity_const (B : Q →ₗ[ℝ] W →ₗ[ℝ] ℝ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (q : Q) (w : W), |B q w| ≤ C * ‖q‖ * ‖w‖ := by
  -- `B` as a continuous bilinear map, via continuity of linear maps in finite dimension
  let B' : Q →L[ℝ] W →L[ℝ] ℝ := LinearMap.toContinuousLinearMap
    ((LinearMap.toContinuousLinearMap : (W →ₗ[ℝ] ℝ) ≃ₗ[ℝ] (W →L[ℝ] ℝ)).toLinearMap ∘ₗ B)
  have hB'apply : ∀ q w, B' q w = B q w := fun _ _ => rfl
  refine ⟨‖B'‖, B'.opNorm_nonneg, fun q w => ?_⟩
  have h := B'.le_opNorm₂ q w
  rwa [hB'apply, Real.norm_eq_abs] at h

end abstract

variable {L S : Type*} [NormedAddCommGroup L] [InnerProductSpace ℝ L]
  [NormedAddCommGroup S] [InnerProductSpace ℝ S] [FiniteDimensional ℝ S]
  (M : MixedFESpaces L S)

/-- **Continuity of `b`** (SI lines 1225-1235): `|b(q_h, w_h)| ≤ C_{b,h} ‖q_h‖ ‖w_h‖` for a
constant `C_{b,h} ≥ 0` depending only on the mesh (here: on `M`). -/
theorem bForm_continuity :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (q : Qh M) (w : Wh S), |bForm M q w| ≤ C * ‖q‖ * ‖w‖ :=
  exists_continuity_const (bForm M)

/-- **Continuity of `b_c`** (SI lines 1225-1235): `|b_c(w_h, q̂_h)| ≤ C_{c,h} ‖w_h‖ ‖q̂_h‖`
for a constant `C_{c,h} ≥ 0` depending only on the mesh and on `c`. -/
theorem bcForm_continuity (c : ℝ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (w : Wh S) (q : Qh M), |bcForm M c w q| ≤ C * ‖w‖ * ‖q‖ :=
  exists_continuity_const (bcForm M c)

/-- **Continuity of `a_{0,h}`** (SI lines 1215-1224):
`|a_{0,h}(q_h, q̂_h)| ≤ C_{a,h}(q̄_h) ‖q_h‖ ‖q̂_h‖` for a constant `C_{a,h}(q̄_h) ≥ 0` depending
on the mesh and on the frozen state (here: on `M` and the frozen weights `Wt`). -/
theorem a0Form_continuity (Wt : FrozenWeights M) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ q q' : Qh M, |a0Form M Wt q q'| ≤ C * ‖q‖ * ‖q'‖ :=
  exists_continuity_const (a0Form M Wt)

end FlowCell.SaddlePoint
