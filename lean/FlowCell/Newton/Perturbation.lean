import Mathlib

/-!
# Perturbation bounds for the frozen Newton linearization

Source: `submission/manuscript_tipm.tex`, the paragraph around eq:frozen-error-map
("Standard perturbation bounds, Weyl's singular-value inequality and the Banach lemma relate
the nonsingularity of the two matrices through the size of `E_h`"), and
`latex/supplementary_information.tex`, Section S1 (the additive Weyl bound
`σ_min(A_1) ≥ σ_min(A_0) - ‖E‖₂`, the Banach criterion `‖A_0⁻¹ E‖ < 1`, and the frozen-iteration
error map `e^{k+1} = -A_0⁻¹ E e^k` "to first order", with the matrices evaluated at `q⋆`).

Everything is stated for continuous linear maps between real normed spaces `E`, `F`, so it
applies verbatim to the finite-dimensional discrete operators `A_{0,h}`, `E_h`, `A_{1,h}`.

* `sigmaMin A` is the minimum modulus `⨅ ‖A x‖` over the unit sphere. In finite dimensions this
  is the smallest singular value, the quantity measured along the solves; that identification is
  not needed here, only the operational meaning "how much `A` can shrink a unit vector".
* `sigmaMin_add_ge` is the Weyl-type bound `σ_min(A) - ‖B‖ ≤ σ_min(A + B)`.
* `banach_lemma` is the Banach lemma: if `‖A⁻¹ B‖ < 1` then `A + B` is invertible with
  `‖(A + B)⁻¹‖ ≤ ‖A⁻¹‖ / (1 - ‖A⁻¹ B‖)`.
* `frozenMap` is the frozen fixed-point map `q ↦ A_0(q)⁻¹ (A_0(q) q - F(q))`, and
  `frozenMap_hasFDerivAt` / `frozen_error_map_isLittleO` are eq:frozen-error-map: its Fréchet
  derivative at a root `q⋆` of `F` is `-A_0(q⋆)⁻¹ E` with `E = A_1 - A_0(q⋆)` the difference
  between the Jacobian `A_1 = F'(q⋆)` and the frozen operator.

The root is called `qstar` in the Lean code because `⋆` is the postfix `star` notation.
-/

noncomputable section

namespace FlowCell.Newton

open Filter Asymptotics Topology

variable {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

/-! ### Minimum modulus -/

/-- The minimum modulus of `A`, `σ_min(A) = ⨅_{‖x‖ = 1} ‖A x‖`. This is the operational meaning
of the measured `σ_min(A_{0,h})` and `σ_min(A_{1,h}^k)` of the manuscript: in finite
dimensions it coincides with the smallest singular value, but only the infimum over the unit
sphere is used below.

Convention: when `E` is trivial the unit sphere is empty and the real infimum of the empty
family is `0` (`Real.iInf_of_isEmpty`), see `sigmaMin_of_subsingleton`. Statements that need a
nonempty sphere assume `[Nontrivial E]`. -/
def sigmaMin (A : E →L[ℝ] F) : ℝ := ⨅ x : Metric.sphere (0 : E) 1, ‖A x‖

/-- The family `x ↦ ‖A x‖` on the unit sphere is bounded below (by `0`). -/
theorem bddBelow_range_norm (A : E →L[ℝ] F) :
    BddBelow (Set.range fun x : Metric.sphere (0 : E) 1 => ‖A x‖) :=
  ⟨0, by rintro _ ⟨x, rfl⟩; exact norm_nonneg _⟩

/-- `σ_min(A) ≥ 0`. -/
theorem sigmaMin_nonneg (A : E →L[ℝ] F) : 0 ≤ sigmaMin A :=
  Real.iInf_nonneg fun _ => norm_nonneg _

/-- The trivial-space convention: on a trivial space the unit sphere is empty and
`σ_min(A) = 0`. -/
theorem sigmaMin_of_subsingleton [Subsingleton E] (A : E →L[ℝ] F) : sigmaMin A = 0 := by
  have : IsEmpty (Metric.sphere (0 : E) 1) := ⟨fun x => by
    have hx : ‖(x : E)‖ = 1 := mem_sphere_zero_iff_norm.mp x.2
    rw [Subsingleton.elim (x : E) 0, norm_zero] at hx
    exact zero_ne_one hx⟩
  exact Real.iInf_of_isEmpty _

/-- `σ_min(A) ≤ ‖A x‖` for every unit vector `x`. -/
theorem sigmaMin_le (A : E →L[ℝ] F) {x : E} (hx : ‖x‖ = 1) : sigmaMin A ≤ ‖A x‖ :=
  ciInf_le (bddBelow_range_norm A) (⟨x, mem_sphere_zero_iff_norm.mpr hx⟩ : Metric.sphere (0 : E) 1)

/-- `σ_min(A) ‖x‖ ≤ ‖A x‖` for every `x` (scale `x` to the unit sphere). -/
theorem sigmaMin_mul_norm_le (A : E →L[ℝ] F) (x : E) : sigmaMin A * ‖x‖ ≤ ‖A x‖ := by
  rcases eq_or_ne x 0 with rfl | hx
  · simp
  · have hn : ‖x‖ ≠ 0 := norm_ne_zero_iff.mpr hx
    have hx1 : ‖(‖x‖⁻¹ : ℝ) • x‖ = 1 := norm_smul_inv_norm hx
    have h := sigmaMin_le A hx1
    rw [map_smul, norm_smul, norm_inv, norm_norm] at h
    calc sigmaMin A * ‖x‖ ≤ ‖x‖⁻¹ * ‖A x‖ * ‖x‖ := by gcongr
      _ = ‖A x‖ * (‖x‖⁻¹ * ‖x‖) := by ring
      _ = ‖A x‖ := by rw [inv_mul_cancel₀ hn, mul_one]

/-- The unit sphere of a nontrivial real normed space is nonempty. -/
theorem nonempty_unitSphere [Nontrivial E] : Nonempty (Metric.sphere (0 : E) 1) :=
  (NormedSpace.sphere_nonempty.mpr zero_le_one).to_subtype

/-- Weyl-type perturbation bound (SI Section S1, "the additive Weyl bound
`σ_min(A_{1,h}) ≥ σ_min(A_{0,h}) - ‖E_h‖₂`"): `σ_min(A) - ‖B‖ ≤ σ_min(A + B)`. -/
theorem sigmaMin_add_ge [Nontrivial E] (A B : E →L[ℝ] F) :
    sigmaMin A - ‖B‖ ≤ sigmaMin (A + B) := by
  have := nonempty_unitSphere (E := E)
  refine le_ciInf fun x => ?_
  have hx : ‖(x : E)‖ = 1 := mem_sphere_zero_iff_norm.mp x.2
  have h1 : sigmaMin A ≤ ‖A x‖ := sigmaMin_le A hx
  have h2 : ‖B x‖ ≤ ‖B‖ := by simpa [hx] using B.le_opNorm x
  have h3 : ‖A x‖ ≤ ‖A x + B x‖ + ‖B x‖ := norm_le_add_norm_add _ _
  rw [add_apply]
  linarith

/-- A positive minimum modulus forces injectivity (`A x = 0` gives `σ_min(A) ‖x‖ ≤ 0`). -/
theorem injective_of_sigmaMin_pos (A : E →L[ℝ] F) (h : 0 < sigmaMin A) :
    Function.Injective A := by
  rw [injective_iff_map_eq_zero]
  intro x hx
  have hle := sigmaMin_mul_norm_le A x
  rw [hx, norm_zero] at hle
  have : ‖x‖ ≤ 0 := le_of_mul_le_mul_left (by rwa [mul_zero]) h
  exact norm_le_zero_iff.mp this

/-- The SI's use of the Weyl bound: a perturbation smaller than `σ_min(A)` cannot destroy
injectivity, `‖B‖ < σ_min(A)` gives `A + B` injective. -/
theorem injective_add_of_norm_lt_sigmaMin [Nontrivial E] (A B : E →L[ℝ] F)
    (h : ‖B‖ < sigmaMin A) : Function.Injective (A + B) :=
  injective_of_sigmaMin_pos _ (by linarith [sigmaMin_add_ge A B])

/-- Converse in finite dimensions: an injective `A` has positive minimum modulus (the unit
sphere is compact and `x ↦ ‖A x‖` is continuous and nowhere zero on it). Together with
`injective_of_sigmaMin_pos` this identifies `σ_min(A) > 0` with nonsingularity, the sense in
which the manuscript reads the measured `σ_min(A_{0,h})` as a certificate. -/
theorem sigmaMin_pos_of_injective [FiniteDimensional ℝ E] [Nontrivial E] (A : E →L[ℝ] F)
    (h : Function.Injective A) : 0 < sigmaMin A := by
  have := nonempty_unitSphere (E := E)
  obtain ⟨x, hx, hmin⟩ := (isCompact_sphere (0 : E) 1).exists_isMinOn
    (NormedSpace.sphere_nonempty.mpr zero_le_one) A.continuous.norm.continuousOn
  have hx1 : ‖x‖ = 1 := mem_sphere_zero_iff_norm.mp hx
  have hx0 : x ≠ 0 := by
    rintro rfl
    simp at hx1
  have hpos : 0 < ‖A x‖ := by
    rw [norm_pos_iff]
    intro hAx
    exact hx0 (h (hAx.trans (map_zero A).symm))
  exact lt_of_lt_of_le hpos (le_ciInf fun y => (isMinOn_iff.mp hmin) y y.2)

/-! ### The Banach lemma -/

/-- The Banach lemma (SI Section S1, "the operator norm `‖A_{0,h}⁻¹ E_h‖₂`, the quantity the
Banach criterion requires below unity"): if `A` is invertible and `‖A⁻¹ B‖ < 1`, then `A + B`
is invertible, with `‖(A + B)⁻¹‖ ≤ ‖A⁻¹‖ / (1 - ‖A⁻¹ B‖)`.

Proof: `A + B = A (1 - (-(A⁻¹ B)))`, and `1 - t` with `‖t‖ < 1` is a unit whose inverse is the
Neumann series `∑ tⁿ`, of norm at most `(1 - ‖t‖)⁻¹`. -/
theorem banach_lemma [CompleteSpace E] (A : E ≃L[ℝ] E) (B : E →L[ℝ] E)
    (h : ‖(A.symm : E →L[ℝ] E).comp B‖ < 1) :
    ∃ C : E ≃L[ℝ] E, (C : E →L[ℝ] E) = (A : E →L[ℝ] E) + B ∧
      ‖(C.symm : E →L[ℝ] E)‖ ≤
        ‖(A.symm : E →L[ℝ] E)‖ / (1 - ‖(A.symm : E →L[ℝ] E).comp B‖) := by
  set T : E →L[ℝ] E := (A.symm : E →L[ℝ] E).comp B with hT
  have hT' : ‖-T‖ < 1 := by rwa [norm_neg]
  refine ⟨ContinuousLinearEquiv.ofUnit (A.toUnit * Units.oneSub (-T) hT'), ?_, ?_⟩
  · change ((A.toUnit * Units.oneSub (-T) hT' : (E →L[ℝ] E)ˣ) : E →L[ℝ] E) = _
    rw [Units.val_mul, Units.val_oneSub, sub_neg_eq_add, mul_add, mul_one]
    change (A : E →L[ℝ] E) + (A : E →L[ℝ] E) * T = _
    congr 1
    ext x
    simp [hT]
  · change ‖(((A.toUnit * Units.oneSub (-T) hT')⁻¹ : (E →L[ℝ] E)ˣ) : E →L[ℝ] E)‖ ≤ _
    rw [mul_inv_rev, Units.val_mul]
    change ‖(∑' n : ℕ, (-T) ^ n) * (A.symm : E →L[ℝ] E)‖ ≤ _
    have h1 := tsum_geometric_le_of_norm_lt_one (-T) hT'
    have h2 : ‖(1 : E →L[ℝ] E)‖ ≤ 1 := ContinuousLinearMap.norm_id_le
    rw [norm_neg] at h1
    calc ‖(∑' n : ℕ, (-T) ^ n) * (A.symm : E →L[ℝ] E)‖
        ≤ ‖∑' n : ℕ, (-T) ^ n‖ * ‖(A.symm : E →L[ℝ] E)‖ := norm_mul_le _ _
      _ ≤ (1 - ‖T‖)⁻¹ * ‖(A.symm : E →L[ℝ] E)‖ := by
          gcongr
          linarith
      _ = ‖(A.symm : E →L[ℝ] E)‖ / (1 - ‖T‖) := by rw [div_eq_mul_inv, mul_comm]

/-! ### The frozen fixed-point iteration -/

/-- The frozen fixed-point map of the manuscript (eq:frozen-error-map): given the frozen
operator `A0 q` and the residual `Fres q` at the current iterate `q`, the next iterate solves
`A0(q) q⁺ = A0(q) q - Fres(q)`, i.e. `q⁺ = A0(q)⁻¹ (A0(q) q - Fres(q))`, written with the ring
inverse `Ring.inverse` of the algebra `E →L[ℝ] E` (which is `0` at non-units). -/
def frozenMap (A0 : E → (E →L[ℝ] E)) (Fres : E → E) (q : E) : E :=
  Ring.inverse (A0 q) (A0 q q - Fres q)

/-- A root `qstar` of the residual at which the frozen operator is invertible is a fixed point
of the frozen map. -/
theorem frozenMap_fixed {A0 : E → (E →L[ℝ] E)} {Fres : E → E} {qstar : E}
    (hunit : IsUnit (A0 qstar)) (h0 : Fres qstar = 0) : frozenMap A0 Fres qstar = qstar := by
  unfold frozenMap
  rw [h0, sub_zero, ← mul_apply_eq_comp (Ring.inverse (A0 qstar)) (A0 qstar) qstar,
    Ring.inverse_mul_cancel _ hunit, one_apply_eq_self]

/-- The ring inverse of an invertible continuous linear map is its inverse equivalence. -/
theorem ringInverse_coe (Ainv : E ≃L[ℝ] E) :
    Ring.inverse (Ainv : E →L[ℝ] E) = (Ainv.symm : E →L[ℝ] E) :=
  Ring.inverse_unit Ainv.toUnit

/-- eq:frozen-error-map of the manuscript, differential form: at a root `qstar` of the residual
where the frozen operator `A0 qstar` is invertible (with inverse `Ainv.symm`), the frozen map
is Fréchet differentiable with derivative `-A0(qstar)⁻¹ E`, where `E = A1 - A0 qstar` is the
difference between the Jacobian `A1` of the residual and the frozen operator. The derivative
`A0'` of the frozen operator drops out because `Fres qstar = 0`. -/
theorem frozenMap_hasFDerivAt [CompleteSpace E] (A0 : E → (E →L[ℝ] E))
    (A0' : E →L[ℝ] (E →L[ℝ] E)) (Fres : E → E) (A1 : E →L[ℝ] E) (qstar : E)
    (Ainv : E ≃L[ℝ] E) (hA : (Ainv : E →L[ℝ] E) = A0 qstar)
    (hA0 : HasFDerivAt A0 A0' qstar) (hF : HasFDerivAt Fres A1 qstar) (h0 : Fres qstar = 0) :
    HasFDerivAt (frozenMap A0 Fres) (-((Ainv.symm : E →L[ℝ] E).comp (A1 - A0 qstar))) qstar := by
  have hinv0 : HasFDerivAt (Ring.inverse : (E →L[ℝ] E) → (E →L[ℝ] E))
      (-ContinuousLinearMap.mulLeftRight ℝ (E →L[ℝ] E) (Ainv.symm : E →L[ℝ] E)
        (Ainv.symm : E →L[ℝ] E)) (A0 qstar) := by
    rw [← hA]
    exact hasFDerivAt_ringInverse (𝕜 := ℝ) Ainv.toUnit
  have hinv : HasFDerivAt (fun q => Ring.inverse (A0 q))
      ((-ContinuousLinearMap.mulLeftRight ℝ (E →L[ℝ] E) (Ainv.symm : E →L[ℝ] E)
        (Ainv.symm : E →L[ℝ] E)).comp A0') qstar := hinv0.comp qstar hA0
  have hres : HasFDerivAt (fun q => A0 q q - Fres q)
      (((A0 qstar).comp (ContinuousLinearMap.id ℝ E) + A0'.flip qstar) - A1) qstar :=
    (hA0.clm_apply (hasFDerivAt_id qstar)).sub hF
  have hprod := hinv.clm_apply hres
  refine hprod.congr_fderiv ?_
  rw [h0, sub_zero, ← hA, ringInverse_coe]
  ext x
  simp [ContinuousLinearMap.mulLeftRight_apply]
  abel

/-- eq:frozen-error-map of the manuscript, "to first order": writing `q = qstar + e`, the new
error `frozenMap (qstar + e) - qstar` equals `-A0(qstar)⁻¹ E e` up to `o(‖e‖)` as `e → 0`. -/
theorem frozen_error_map_isLittleO [CompleteSpace E] (A0 : E → (E →L[ℝ] E))
    (A0' : E →L[ℝ] (E →L[ℝ] E)) (Fres : E → E) (A1 : E →L[ℝ] E) (qstar : E)
    (Ainv : E ≃L[ℝ] E) (hA : (Ainv : E →L[ℝ] E) = A0 qstar)
    (hA0 : HasFDerivAt A0 A0' qstar) (hF : HasFDerivAt Fres A1 qstar) (h0 : Fres qstar = 0) :
    (fun e : E => frozenMap A0 Fres (qstar + e) - qstar -
      (-((Ainv.symm : E →L[ℝ] E).comp (A1 - A0 qstar))) e) =o[𝓝 0] fun e => e := by
  have hd := frozenMap_hasFDerivAt A0 A0' Fres A1 qstar Ainv hA hA0 hF h0
  rw [hasFDerivAt_iff_isLittleO_nhds_zero, frozenMap_fixed ⟨Ainv.toUnit, hA⟩ h0] at hd
  exact hd

end FlowCell.Newton

end
