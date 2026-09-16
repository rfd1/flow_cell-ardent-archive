import FlowCell.VGM.Raw

/-!
# Capped van Genuchten–Mualem gas mobility

This file formalizes the dry-end `C²` cap of the raw VGM gas mobility used by the computed model
(`submission/manuscript_tipm.tex`, the paragraph after eqs. (72) discussing `b_G = 1 - 2m` and
`s_c = 0.15`; SI `sec:si-admissibility`, the displayed `λ_G(s)` with `h(x) = c₃x³ + c₄x⁴ + c₅x⁵`),
as implemented in `src/flowcell_1d/constitutive_variants.py`
(`capped_raw_vgm_certificate`, `capped_raw_vgm_gas_mobility_numeric`).

With `b_G = 1 - 2m < 0` the raw law `λ_G^VGM` of `FlowCell.VGM.Raw` (eq. 72c) loses monotonicity
near `s = 0`, so on `[0, s_c]` it is replaced by

* `λ_G(s) = 1 - A · h(s/s_c)` with `A := 1 - λ_G^VGM(s_c)`, for `0 ≤ s ≤ s_c`,
* `λ_G(s) = λ_G^VGM(s)` for `s_c ≤ s ≤ 1`,

where the quintic `h` has the coefficients of the Python code
(`α = -s_c λ'(s_c)/A`, `β = -s_c² λ''(s_c)/A`, `c₃ = 10 - 4α + β/2`, `c₄ = 7α - β - 15`,
`c₅ = β/2 - 3α + 6`), chosen so that value, first and second derivative match the raw law at `s_c`
(`cap_value`, `cap_deriv`, `cap_deriv2`) and `h(0) = h'(0) = h''(0) = 0`.

The main results are:

* a reusable two-sided gluing lemma `hasDerivAt_piecewise` (and its continuity twin
  `continuousAt_piecewise`) for functions of the form `fun y => if y ≤ c then f₁ y else f₂ y`;
* `C²` regularity of the capped law on `(0, 1)`: `lamGcap_hasDerivAt`, `lamGcap'_hasDerivAt`,
  `lamGcap''_continuousOn`;
* the monotonicity certificate of the code (`q_pos_on_Icc`: the quadratic factor
  `q(x) = 3c₃ + 4c₄x + 5c₅x²` of `h'(x) = x² q(x)` is positive on `[0, 1]` as soon as it is positive
  at `0`, at `1` and at any interior critical point), and `h_strictMonoOn`;
* the analytic monotonicity of the raw law beyond `s* = (1 - 1/(2m))^{m/(1-m)}`
  (`lamG'_neg_of_sstar_lt`), obtained from the log-derivative form and the Bernoulli bound
  `A(s) ≤ (1 - s)/m` of `FlowCell.VGM.Raw`;
* the numeric facts for the manuscript constants `m = 0.59`, `s_c = 0.15`
  (`sstar_lt_sc_manuscript`: `s* < s_c`; `capA_pos_manuscript`: `λ_G^VGM(s_c) < 1`), proved by
  bracketing real powers between exact rational powers (`norm_num`);
* the gas clauses of manuscript Assumption `ass:closures` for the capped law
  (`lamGcap_closure`, and its manuscript specialization `lamGcap_closure_manuscript`, whose only
  remaining hypothesis is the sign certificate `q > 0` on `[0, 1]` that the Python tests check).

Real powers are `Real.rpow`, written `x ^ (y : ℝ)`, as in `FlowCell.VGM.Raw`.
-/

namespace FlowCell.VGM

open Real Set Filter Topology

/-! ### Gluing lemmas for `fun y => if y ≤ c then f₁ y else f₂ y` -/

/-- Two-sided gluing of derivatives at the junction `c`: if `f₁` and `f₂` are differentiable at `c`
with the same value and the same derivative there, then so is the piecewise function
`fun y => if y ≤ c then f₁ y else f₂ y`. -/
theorem hasDerivAt_piecewise {f₁ f₂ : ℝ → ℝ} {d₁ d₂ c : ℝ}
    (h₁ : HasDerivAt f₁ d₁ c) (h₂ : HasDerivAt f₂ d₂ c) (hv : f₁ c = f₂ c) (hd : d₁ = d₂) :
    HasDerivAt (fun y => if y ≤ c then f₁ y else f₂ y) d₁ c := by
  rw [← hasDerivWithinAt_univ, ← Iic_union_Ici (a := c)]
  refine HasDerivWithinAt.union ?_ ?_
  · exact h₁.hasDerivWithinAt.congr_of_mem (fun y hy => ite_eq_left hy) (Set.mem_Iic.mpr le_rfl)
  · subst hd
    refine h₂.hasDerivWithinAt.congr_of_mem (fun y hy => ?_) (Set.mem_Ici.mpr le_rfl)
    rcases eq_or_lt_of_le (Set.mem_Ici.mp hy) with rfl | hlt
    · rw [ite_eq_left le_rfl]; exact hv
    · exact ite_eq_right (not_le.mpr hlt)

/-- Off the junction (`y < c`) the piecewise function inherits the derivative of `f₁`. -/
theorem hasDerivAt_piecewise_of_lt {f₁ f₂ : ℝ → ℝ} {d c y : ℝ} (hy : y < c)
    (h₁ : HasDerivAt f₁ d y) : HasDerivAt (fun z => if z ≤ c then f₁ z else f₂ z) d y := by
  refine h₁.congr_of_eventuallyEq ?_
  filter_upwards [Iio_mem_nhds hy] with z hz
  exact ite_eq_left (Set.mem_Iio.mp hz).le

/-- Off the junction (`y > c`) the piecewise function inherits the derivative of `f₂`. -/
theorem hasDerivAt_piecewise_of_gt {f₁ f₂ : ℝ → ℝ} {d c y : ℝ} (hy : c < y)
    (h₂ : HasDerivAt f₂ d y) : HasDerivAt (fun z => if z ≤ c then f₁ z else f₂ z) d y := by
  refine h₂.congr_of_eventuallyEq ?_
  filter_upwards [Ioi_mem_nhds hy] with z hz
  exact ite_eq_right (not_le.mpr (Set.mem_Ioi.mp hz))

/-- Two-sided gluing of continuity at the junction `c`. -/
theorem continuousAt_piecewise {f₁ f₂ : ℝ → ℝ} {c : ℝ}
    (h₁ : ContinuousAt f₁ c) (h₂ : ContinuousAt f₂ c) (hv : f₁ c = f₂ c) :
    ContinuousAt (fun y => if y ≤ c then f₁ y else f₂ y) c := by
  rw [← continuousWithinAt_univ, ← Iic_union_Ici (a := c)]
  refine ContinuousWithinAt.union ?_ ?_
  · exact h₁.continuousWithinAt.congr (fun y hy => ite_eq_left hy) (ite_eq_left le_rfl)
  · refine h₂.continuousWithinAt.congr (fun y hy => ?_) (by rw [ite_eq_left le_rfl]; exact hv)
    rcases eq_or_lt_of_le (Set.mem_Ici.mp hy) with rfl | hlt
    · rw [ite_eq_left le_rfl]; exact hv
    · exact ite_eq_right (not_le.mpr hlt)

/-- Off the junction (`y < c`) the piecewise function is continuous where `f₁` is. -/
theorem continuousAt_piecewise_of_lt {f₁ f₂ : ℝ → ℝ} {c y : ℝ} (hy : y < c)
    (h₁ : ContinuousAt f₁ y) : ContinuousAt (fun z => if z ≤ c then f₁ z else f₂ z) y := by
  refine h₁.congr ?_
  filter_upwards [Iio_mem_nhds hy] with z hz
  exact (ite_eq_left (Set.mem_Iio.mp hz).le).symm

/-- Off the junction (`y > c`) the piecewise function is continuous where `f₂` is. -/
theorem continuousAt_piecewise_of_gt {f₁ f₂ : ℝ → ℝ} {c y : ℝ} (hy : c < y)
    (h₂ : ContinuousAt f₂ y) : ContinuousAt (fun z => if z ≤ c then f₁ z else f₂ z) y := by
  refine h₂.congr ?_
  filter_upwards [Ioi_mem_nhds hy] with z hz
  exact (ite_eq_right (not_le.mpr (Set.mem_Ioi.mp hz))).symm

/-! ### Rational-power brackets for real powers -/

/-- `r < x^{p/q}` follows from `r^q < x^p` (nonnegative `x`, `r`; natural `p`, `q ≠ 0`); the
exponent is passed as any real `e = p/q`. -/
theorem lt_rpow_div_of_pow_lt {x r e : ℝ} (hx : 0 ≤ x) (hr : 0 ≤ r) {p q : ℕ} (hq : q ≠ 0)
    (he : e = (p : ℝ) / q) (h : r ^ q < x ^ p) : r < x ^ e := by
  have key : (x ^ e) ^ q = x ^ p := by
    rw [he, ← Real.rpow_natCast, ← Real.rpow_mul hx,
      div_mul_cancel₀ _ (Nat.cast_ne_zero.mpr hq), Real.rpow_natCast]
  rw [← pow_lt_pow_iff_left₀ hr (Real.rpow_nonneg hx _) hq, key]
  exact h

/-- `x^{p/q} < r` follows from `x^p < r^q` (nonnegative `x`, `r`; natural `p`, `q ≠ 0`). -/
theorem rpow_div_lt_of_pow_lt {x r e : ℝ} (hx : 0 ≤ x) (hr : 0 ≤ r) {p q : ℕ} (hq : q ≠ 0)
    (he : e = (p : ℝ) / q) (h : x ^ p < r ^ q) : x ^ e < r := by
  have key : (x ^ e) ^ q = x ^ p := by
    rw [he, ← Real.rpow_natCast, ← Real.rpow_mul hx,
      div_mul_cancel₀ _ (Nat.cast_ne_zero.mpr hq), Real.rpow_natCast]
  rw [← pow_lt_pow_iff_left₀ (Real.rpow_nonneg hx _) hr hq, key]
  exact h

/-! ### Definitions -/

/-- The cap amplitude `A := 1 - λ_G^VGM(s_c)` (Python `A = 1.0 - lambda_sc`). -/
noncomputable def capA (b m sc : ℝ) : ℝ := 1 - lamG b m sc

/-- The scaled slope `α := -s_c λ'(s_c)/A` at the junction (Python `alpha`). -/
noncomputable def capAlpha (b m sc : ℝ) : ℝ := -sc * lamG' b m sc / capA b m sc

/-- The scaled curvature `β := -s_c² λ''(s_c)/A` at the junction (Python `beta`). -/
noncomputable def capBeta (b m sc : ℝ) : ℝ := -(sc ^ 2) * lamG'' b m sc / capA b m sc

/-- Cap coefficient `c₃ = 10 - 4α + β/2` (Python `cap_a`). -/
noncomputable def c3 (b m sc : ℝ) : ℝ := 10 - 4 * capAlpha b m sc + capBeta b m sc / 2

/-- Cap coefficient `c₄ = 7α - β - 15` (Python `cap_b`). -/
noncomputable def c4 (b m sc : ℝ) : ℝ := 7 * capAlpha b m sc - capBeta b m sc - 15

/-- Cap coefficient `c₅ = β/2 - 3α + 6` (Python `cap_c`). -/
noncomputable def c5 (b m sc : ℝ) : ℝ := capBeta b m sc / 2 - 3 * capAlpha b m sc + 6

/-- The cap quintic `h(x) = c₃x³ + c₄x⁴ + c₅x⁵` (SI `sec:si-admissibility`). -/
noncomputable def h (b m sc : ℝ) (x : ℝ) : ℝ :=
  c3 b m sc * x ^ 3 + c4 b m sc * x ^ 4 + c5 b m sc * x ^ 5

/-- `h'(x) = 3c₃x² + 4c₄x³ + 5c₅x⁴`. -/
noncomputable def h' (b m sc : ℝ) (x : ℝ) : ℝ :=
  3 * c3 b m sc * x ^ 2 + 4 * c4 b m sc * x ^ 3 + 5 * c5 b m sc * x ^ 4

/-- `h''(x) = 6c₃x + 12c₄x² + 20c₅x³`. -/
noncomputable def h'' (b m sc : ℝ) (x : ℝ) : ℝ :=
  6 * c3 b m sc * x + 12 * c4 b m sc * x ^ 2 + 20 * c5 b m sc * x ^ 3

/-- The quadratic factor `q(x) = 3c₃ + 4c₄x + 5c₅x²` of `h'(x) = x² q(x)` (SI
`sec:si-admissibility`; Python `q_candidates`). -/
noncomputable def q (b m sc : ℝ) (x : ℝ) : ℝ :=
  3 * c3 b m sc + 4 * c4 b m sc * x + 5 * c5 b m sc * x ^ 2

/-- The capped gas mobility `λ_G` of the SI: `1 - A h(s/s_c)` on `s ≤ s_c`, the raw law beyond
(Python `capped_raw_vgm_gas_mobility_numeric`). -/
noncomputable def lamGcap (b m sc : ℝ) (s : ℝ) : ℝ :=
  if s ≤ sc then 1 - capA b m sc * h b m sc (s / sc) else lamG b m s

/-- Closed-form `λ_G'` of the capped law. -/
noncomputable def lamGcap' (b m sc : ℝ) (s : ℝ) : ℝ :=
  if s ≤ sc then -(capA b m sc / sc) * h' b m sc (s / sc) else lamG' b m s

/-- Closed-form `λ_G''` of the capped law. -/
noncomputable def lamGcap'' (b m sc : ℝ) (s : ℝ) : ℝ :=
  if s ≤ sc then -(capA b m sc / sc ^ 2) * h'' b m sc (s / sc) else lamG'' b m s

/-- The threshold `s* := (1 - 1/(2m))^{m/(1-m)}` beyond which the raw law with `b = 1 - 2m` is
strictly decreasing (`lamG'_neg_of_sstar_lt`). -/
noncomputable def sstar (m : ℝ) : ℝ := (1 - 1 / (2 * m)) ^ (m / (1 - m))

variable {b m sc s : ℝ}

/-! ### Polynomial identities -/

/-- `h(1) = 1`. -/
theorem h_one : h b m sc 1 = 1 := by unfold h c3 c4 c5; ring

/-- `h'(1) = α`. -/
theorem h'_one : h' b m sc 1 = capAlpha b m sc := by unfold h' c3 c4 c5; ring

/-- `h''(1) = β`. -/
theorem h''_one : h'' b m sc 1 = capBeta b m sc := by unfold h'' c3 c4 c5; ring

/-- `h(0) = 0`. -/
theorem h_zero : h b m sc 0 = 0 := by simp [h]

/-- `h'(0) = 0`. -/
theorem h'_zero : h' b m sc 0 = 0 := by simp [h']

/-- `h''(0) = 0`. -/
theorem h''_zero : h'' b m sc 0 = 0 := by simp [h'']

/-- `h'(x) = x² q(x)` (SI `sec:si-admissibility`). -/
theorem h'_eq (x : ℝ) : h' b m sc x = x ^ 2 * q b m sc x := by unfold h' q; ring

/-- `q(1) = α`. -/
theorem q_one : q b m sc 1 = capAlpha b m sc := by unfold q c3 c4 c5; ring

/-- `q(0) = 3c₃`. -/
theorem q_zero : q b m sc 0 = 3 * c3 b m sc := by simp [q]

/-- `h` is differentiable with derivative `h'`. -/
theorem hasDerivAt_h (x : ℝ) : HasDerivAt (h b m sc) (h' b m sc x) x := by
  have h3 := (hasDerivAt_pow 3 x).const_mul (c3 b m sc)
  have h4 := (hasDerivAt_pow 4 x).const_mul (c4 b m sc)
  have h5 := (hasDerivAt_pow 5 x).const_mul (c5 b m sc)
  refine ((h3.add h4).add h5).congr_deriv ?_
  unfold h'; push_cast; ring

/-- `h'` is differentiable with derivative `h''`. -/
theorem hasDerivAt_h' (x : ℝ) : HasDerivAt (h' b m sc) (h'' b m sc x) x := by
  have h2 := (hasDerivAt_pow 2 x).const_mul (3 * c3 b m sc)
  have h3 := (hasDerivAt_pow 3 x).const_mul (4 * c4 b m sc)
  have h4 := (hasDerivAt_pow 4 x).const_mul (5 * c5 b m sc)
  refine ((h2.add h3).add h4).congr_deriv ?_
  unfold h''; push_cast; ring

/-- `q` is differentiable with derivative `4c₄ + 10c₅x`. -/
theorem hasDerivAt_q (x : ℝ) :
    HasDerivAt (q b m sc) (4 * c4 b m sc + 10 * c5 b m sc * x) x := by
  have h1 := (hasDerivAt_id' (x := x)).const_mul (4 * c4 b m sc)
  have h2 := (hasDerivAt_pow 2 x).const_mul (5 * c5 b m sc)
  refine (((hasDerivAt_const x (3 * c3 b m sc)).add h1).add h2).congr_deriv ?_
  push_cast; ring

/-- `h` is continuous. -/
theorem continuous_h : Continuous (h b m sc) := by unfold h; fun_prop

/-- `q` is continuous. -/
theorem continuous_q : Continuous (q b m sc) := by unfold q; fun_prop

/-! ### Matching at the junction -/

/-- Value matching: `1 - A h(1) = λ_G^VGM(s_c)` (Python `splice_value_residual = 0`). -/
theorem cap_value : 1 - capA b m sc * h b m sc 1 = lamG b m sc := by
  rw [h_one]; unfold capA; ring

/-- Slope matching: `-(A/s_c) h'(1) = (λ_G^VGM)'(s_c)` (Python `splice_first_residual = 0`). -/
theorem cap_deriv (hA : capA b m sc ≠ 0) (hsc : sc ≠ 0) :
    -(capA b m sc / sc) * h' b m sc 1 = lamG' b m sc := by
  rw [h'_one]; unfold capAlpha; field_simp

/-- Curvature matching: `-(A/s_c²) h''(1) = (λ_G^VGM)''(s_c)` (Python
`splice_second_residual = 0`). -/
theorem cap_deriv2 (hA : capA b m sc ≠ 0) (hsc : sc ≠ 0) :
    -(capA b m sc / sc ^ 2) * h'' b m sc 1 = lamG'' b m sc := by
  rw [h''_one]; unfold capBeta; field_simp

/-! ### Derivatives of the polynomial branch -/

/-- The polynomial branch `s ↦ 1 - A h(s/s_c)` has derivative `-(A/s_c) h'(s/s_c)`. -/
theorem capPoly_hasDerivAt (s : ℝ) :
    HasDerivAt (fun y => 1 - capA b m sc * h b m sc (y / sc))
      (-(capA b m sc / sc) * h' b m sc (s / sc)) s := by
  have hdiv : HasDerivAt (fun y : ℝ => y / sc) (1 / sc) s := (hasDerivAt_id' (x := s)).div_const sc
  have hcomp := (hasDerivAt_h (b := b) (m := m) (sc := sc) (s / sc)).comp s hdiv
  refine ((hcomp.const_mul (capA b m sc)).const_sub 1).congr_deriv ?_
  ring

/-- The derivative branch `s ↦ -(A/s_c) h'(s/s_c)` has derivative `-(A/s_c²) h''(s/s_c)`. -/
theorem capPoly'_hasDerivAt (s : ℝ) :
    HasDerivAt (fun y => -(capA b m sc / sc) * h' b m sc (y / sc))
      (-(capA b m sc / sc ^ 2) * h'' b m sc (s / sc)) s := by
  have hdiv : HasDerivAt (fun y : ℝ => y / sc) (1 / sc) s := (hasDerivAt_id' (x := s)).div_const sc
  have hcomp := (hasDerivAt_h' (b := b) (m := m) (sc := sc) (s / sc)).comp s hdiv
  refine (hcomp.const_mul (-(capA b m sc / sc))).congr_deriv ?_
  ring

/-! ### `C²` regularity of the capped law on `(0, 1)` -/

/-- `λ_G^VGM''` is continuous at every `s ∈ (0, 1)` (its closed form is a finite combination of
real powers with positive bases). -/
theorem lamG''_continuousAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    ContinuousAt (lamG'' b m) s := by
  have hs0 := hs.1
  have hθ : 0 < 1 - s := sub_pos.mpr hs.2
  have hA : 0 < 1 - s ^ (1/m) := A_pos hm hs
  unfold lamG''
  fun_prop (disch := first
    | exact Or.inl hθ.ne' | exact Or.inl hs0.ne' | exact Or.inl hA.ne'
    | exact hθ.ne' | exact hA.ne' | exact pow_ne_zero _ hθ.ne' | exact pow_ne_zero _ hA.ne'
    | positivity)

/-- The capped law is differentiable on `(0, 1)` with derivative `lamGcap'` (matching slopes at
`s_c` by `cap_deriv`). -/
theorem lamGcap_hasDerivAt (hm : 0 < m) (hsc : 0 < sc) (hsc1 : sc < 1) (hA : capA b m sc ≠ 0)
    (hs : s ∈ Ioo (0:ℝ) 1) : HasDerivAt (lamGcap b m sc) (lamGcap' b m sc s) s := by
  unfold lamGcap lamGcap'
  rcases lt_trichotomy s sc with hlt | rfl | hgt
  · rw [ite_eq_left hlt.le]
    exact hasDerivAt_piecewise_of_lt hlt (capPoly_hasDerivAt s)
  · rw [ite_eq_left le_rfl]
    exact hasDerivAt_piecewise (capPoly_hasDerivAt s) (lamG_hasDerivAt hm hs)
      (by rw [div_self hsc.ne']; exact cap_value)
      (by rw [div_self hsc.ne']; exact cap_deriv hA hsc.ne')
  · rw [ite_eq_right (not_le.mpr hgt)]
    exact hasDerivAt_piecewise_of_gt hgt (lamG_hasDerivAt hm hs)

/-- `lamGcap'` is differentiable on `(0, 1)` with derivative `lamGcap''` (matching curvatures at
`s_c` by `cap_deriv2`). -/
theorem lamGcap'_hasDerivAt (hm : 0 < m) (hsc : 0 < sc) (hsc1 : sc < 1) (hA : capA b m sc ≠ 0)
    (hs : s ∈ Ioo (0:ℝ) 1) : HasDerivAt (lamGcap' b m sc) (lamGcap'' b m sc s) s := by
  unfold lamGcap' lamGcap''
  rcases lt_trichotomy s sc with hlt | rfl | hgt
  · rw [ite_eq_left hlt.le]
    exact hasDerivAt_piecewise_of_lt hlt (capPoly'_hasDerivAt s)
  · rw [ite_eq_left le_rfl]
    exact hasDerivAt_piecewise (capPoly'_hasDerivAt s) (lamG'_hasDerivAt hm hs)
      (by rw [div_self hsc.ne']; exact cap_deriv hA hsc.ne')
      (by rw [div_self hsc.ne']; exact cap_deriv2 hA hsc.ne')
  · rw [ite_eq_right (not_le.mpr hgt)]
    exact hasDerivAt_piecewise_of_gt hgt (lamG'_hasDerivAt hm hs)

/-- `lamGcap''` is continuous on `(0, 1)`: the capped law is `C²(0, 1)` (manuscript, the paragraph
after eqs. (72); SI `sec:si-admissibility`). -/
theorem lamGcap''_continuousOn (hm : 0 < m) (hsc : 0 < sc) (hsc1 : sc < 1)
    (hA : capA b m sc ≠ 0) : ContinuousOn (lamGcap'' b m sc) (Ioo 0 1) := by
  intro s hs
  apply ContinuousAt.continuousWithinAt
  unfold lamGcap''
  have hpoly : ContinuousAt (fun y : ℝ => -(capA b m sc / sc ^ 2) * h'' b m sc (y / sc)) s := by
    unfold h''; fun_prop
  rcases lt_trichotomy s sc with hlt | rfl | hgt
  · exact continuousAt_piecewise_of_lt hlt hpoly
  · exact continuousAt_piecewise hpoly (lamG''_continuousAt hm hs)
      (by rw [div_self hsc.ne']; exact cap_deriv2 hA hsc.ne')
  · exact continuousAt_piecewise_of_gt hgt (lamG''_continuousAt hm hs)

/-! ### Endpoints and continuity on the closed interval -/

/-- `λ_G(0) = 1` (dry-end normalization restored by the cap). -/
theorem lamGcap_zero (hsc : 0 ≤ sc) : lamGcap b m sc 0 = 1 := by
  simp [lamGcap, hsc, h_zero]

/-- `λ_G(1) = 0` (the wet end is the raw law, `lamG_one`). -/
theorem lamGcap_one (hm : 0 < m) (hsc1 : sc < 1) : lamGcap b m sc 1 = 0 := by
  simp [lamGcap, not_le.mpr hsc1, lamG_one hm]

/-- The capped law is continuous on `[0, 1]`: polynomial on `[0, s_c]`, `lamG_continuousOn` on
`[s_c, 1]`, agreement at `s_c` by `cap_value`. -/
theorem lamGcap_continuousOn (hm : 0 < m) (hm1 : m < 1) (hq : 0 < b + 2*m) (hsc : 0 < sc)
    (hsc1 : sc < 1) : ContinuousOn (lamGcap b m sc) (Icc 0 1) := by
  intro s hs
  unfold lamGcap
  have hpoly : ContinuousAt (fun y : ℝ => 1 - capA b m sc * h b m sc (y / sc)) s := by
    unfold h; fun_prop
  rcases lt_trichotomy s sc with hlt | rfl | hgt
  · exact (continuousAt_piecewise_of_lt hlt hpoly).continuousWithinAt
  · exact (continuousAt_piecewise hpoly (lamG_hasDerivAt hm ⟨hsc, hsc1⟩).continuousAt
      (by rw [div_self hsc.ne']; exact cap_value)).continuousWithinAt
  · have hraw : ContinuousWithinAt (lamG b m) (Icc 0 1) s := lamG_continuousOn hm hm1 hq s hs
    refine hraw.congr_of_eventuallyEq ?_ (ite_eq_right (not_le.mpr hgt))
    filter_upwards [mem_nhdsWithin_of_mem_nhds (Ioi_mem_nhds hgt)] with y hy
    exact ite_eq_right (not_le.mpr (Set.mem_Ioi.mp hy))

/-! ### The monotonicity certificate -/

/-- The certificate of the Python code (`q_candidates` in `capped_raw_vgm_certificate`; SI
`sec:si-admissibility`): a quadratic that is positive at `0`, at `1` and at every interior critical
point is positive on `[0, 1]`, since its minimum on the compact interval is attained at an endpoint
or at an interior point where the derivative `4c₄ + 10c₅x` vanishes. -/
theorem q_pos_on_Icc (h0 : 0 < q b m sc 0) (h1 : 0 < q b m sc 1)
    (hv : ∀ x ∈ Ioo (0:ℝ) 1, 4 * c4 b m sc + 10 * c5 b m sc * x = 0 → 0 < q b m sc x) :
    ∀ x ∈ Icc (0:ℝ) 1, 0 < q b m sc x := by
  obtain ⟨x₀, hx₀, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr zero_le_one)
    (continuous_q (b := b) (m := m) (sc := sc)).continuousOn
  have hpos : 0 < q b m sc x₀ := by
    rcases eq_or_lt_of_le hx₀.1 with h | h
    · rw [← h]; exact h0
    rcases eq_or_lt_of_le hx₀.2 with h' | h'
    · rw [h']; exact h1
    · have hloc : IsLocalMin (q b m sc) x₀ := hmin.isLocalMin (Icc_mem_nhds h h')
      exact hv x₀ ⟨h, h'⟩ (hloc.hasDerivAt_eq_zero (hasDerivAt_q x₀))
  intro x hx
  exact lt_of_lt_of_le hpos (isMinOn_iff.mp hmin x hx)

/-- If the quadratic factor is positive on `[0, 1]`, the cap quintic `h` is strictly increasing on
`[0, 1]` (`h' = x² q > 0` on `(0, 1)`). -/
theorem h_strictMonoOn (hq : ∀ x ∈ Icc (0:ℝ) 1, 0 < q b m sc x) :
    StrictMonoOn (h b m sc) (Icc 0 1) := by
  refine strictMonoOn_of_deriv_pos (convex_Icc 0 1) continuous_h.continuousOn ?_
  intro x hx
  rw [interior_Icc] at hx
  rw [(hasDerivAt_h x).deriv, h'_eq]
  exact mul_pos (pow_pos hx.1 2) (hq x ⟨hx.1.le, hx.2.le⟩)

/-! ### Monotonicity of the raw law beyond `s*` (`b = 1 - 2m`) -/

/-- The base `1 - 1/(2m)` of `s*` is positive for `m > 1/2`. -/
theorem sstar_base_pos (hm : 1/2 < m) : 0 < 1 - 1 / (2 * m) := by
  have : 1 / (2 * m) < 1 := by rw [div_lt_one (by linarith)]; linarith
  linarith

/-- The base `1 - 1/(2m)` of `s*` is below one for `m > 1/2`. -/
theorem sstar_base_lt_one (hm : 1/2 < m) : 1 - 1 / (2 * m) < 1 := by
  have hm0 : 0 < m := by linarith
  have : 0 < 1 / (2 * m) := by positivity
  linarith

/-- `s* > 0` for `1/2 < m < 1`. -/
theorem sstar_pos (hm : 1/2 < m) : 0 < sstar m :=
  Real.rpow_pos_of_pos (sstar_base_pos hm) _

/-- `s* < 1` for `1/2 < m < 1`. -/
theorem sstar_lt_one (hm : 1/2 < m) (hm1 : m < 1) : sstar m < 1 :=
  Real.rpow_lt_one (sstar_base_pos hm).le (sstar_base_lt_one hm)
    (div_pos (by linarith) (by linarith))

/-- `(s*)^{1/m - 1} = 1 - 1/(2m)`: `s*` is exactly the point where the log-derivative bound of
`lamG'_neg_of_sstar_lt` changes sign. -/
theorem sstar_rpow (hm : 1/2 < m) (hm1 : m < 1) : sstar m ^ (1/m - 1) = 1 - 1 / (2 * m) := by
  have hm0 : m ≠ 0 := by intro h; linarith
  have h1m : 1 - m ≠ 0 := by intro h; linarith
  unfold sstar
  rw [← Real.rpow_mul (sstar_base_pos hm).le]
  have : m / (1 - m) * (1/m - 1) = 1 := by field_simp
  rw [this, Real.rpow_one]

/-- Analytic monotonicity of the raw law with `b = 1 - 2m` beyond `s*` (SI
`sec:si-admissibility`, "on `[s_c, 1]` the raw law is strictly decreasing"): by the log-derivative
form `lamG'_eq_logDeriv` and the Bernoulli bound `A(s) ≤ (1 - s)/m`,
`λ_G'/λ_G ≤ (2m - 1 - 2m s^{1/m-1})/(1 - s) < 0` as soon as `s^{1/m-1} > 1 - 1/(2m)`, i.e.
`s > s*`. -/
theorem lamG'_neg_of_sstar_lt (hm : 1/2 < m) (hm1 : m < 1) (hs : sstar m < s) (hs1 : s < 1) :
    lamG' (1 - 2*m) m s < 0 := by
  have hm0 : 0 < m := by linarith
  have hs0 : 0 < s := lt_trans (sstar_pos hm) hs
  have hsI : s ∈ Ioo (0:ℝ) 1 := ⟨hs0, hs1⟩
  have hθ : 0 < 1 - s := sub_pos.mpr hs1
  have hApos : 0 < 1 - s ^ (1/m) := A_pos hm0 hsI
  have hAle : 1 - s ^ (1/m) ≤ (1 - s) / m := A_le hm0 hm1 ⟨hs0.le, hs1.le⟩
  have hu0 : 0 < s ^ (1/m - 1) := Real.rpow_pos_of_pos hs0 _
  -- the threshold inequality `s^{1/m-1} > 1 - 1/(2m)`
  have hu : 1 - 1 / (2 * m) < s ^ (1/m - 1) := by
    rw [← sstar_rpow hm hm1]
    exact Real.rpow_lt_rpow (sstar_pos hm).le hs (sub_pos.mpr (one_lt_one_div hm0 hm1))
  have hu' : 2 * m - 1 < 2 * m * s ^ (1/m - 1) := by
    have e : 1 - 1 / (2 * m) = (2 * m - 1) / (2 * m) := by field_simp
    rw [e, div_lt_iff₀ (by positivity)] at hu
    linarith
  rw [lamG'_eq_logDeriv hm0 hsI]
  apply mul_neg_of_pos_of_neg (lamG_pos hm0 hsI)
  have h2 : 2 * s ^ (1/m - 1) / ((1 - s) / m) ≤ 2 * s ^ (1/m - 1) / (1 - s ^ (1/m)) :=
    div_le_div_of_nonneg_left (by positivity) hApos hAle
  have h3 : 2 * s ^ (1/m - 1) / ((1 - s) / m) = 2 * s ^ (1/m - 1) * m / (1 - s) := by
    field_simp
  have h4 : -((1 - 2*m) / (1 - s)) - 2 * s ^ (1/m - 1) * m / (1 - s) < 0 := by
    rw [show -((1 - 2*m) / (1 - s)) - 2 * s ^ (1/m - 1) * m / (1 - s)
        = (2 * m - 1 - 2 * m * s ^ (1/m - 1)) / (1 - s) by ring]
    exact div_neg_of_neg_of_pos (by linarith) hθ
  linarith [h2, h3, h4]

/-! ### Numeric facts for the manuscript constants `m = 0.59`, `b = 1 - 2m`, `s_c = 0.15` -/

/-- `s* < s_c` for the manuscript constants: `s* = (9/59)^{59/41} < 3/20`, since
`(9/59)^59 < (3/20)^41` (exact rational arithmetic). -/
theorem sstar_lt_sc_manuscript : sstar (59/100) < 3/20 := by
  have e1 : (1:ℝ) - 1 / (2 * (59/100)) = 9/59 := by norm_num
  have e2 : (59/100 : ℝ) / (1 - 59/100) = 59/41 := by norm_num
  unfold sstar
  rw [e1, e2]
  exact rpow_div_lt_of_pow_lt (p := 59) (q := 41) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)

/-- `(3/20)^{100/59} > 1/25`, from `(3/20)^100 > (1/25)^59`. -/
theorem sc_rpow_gt_manuscript : (1/25 : ℝ) < (3/20 : ℝ) ^ (100/59 : ℝ) :=
  lt_rpow_div_of_pow_lt (p := 100) (q := 59) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)

/-- `(24/25)^{59/50} < 191/200`, from `(24/25)^59 < (191/200)^50`. -/
theorem rpow_bracket_A_manuscript : (24/25 : ℝ) ^ (59/50 : ℝ) < 191/200 :=
  rpow_div_lt_of_pow_lt (p := 59) (q := 50) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)

/-- `(17/20)^{-9/50} < 1031/1000`, from `(1000/1031)^50 < (17/20)^9`. -/
theorem rpow_bracket_theta_manuscript : (17/20 : ℝ) ^ (-(9/50) : ℝ) < 1031/1000 := by
  rw [Real.rpow_neg (by norm_num), inv_lt_comm₀ (by positivity) (by norm_num)]
  exact lt_rpow_div_of_pow_lt (p := 9) (q := 50) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)

/-- `λ_G^VGM(s_c) < 1` for the manuscript constants (the Python code raises if `A ≤ 0`):
`λ_G^VGM(3/20) = (17/20)^{-9/50} (1 - (3/20)^{100/59})^{59/50} < (1031/1000)(191/200) < 1`. -/
theorem lamG_sc_lt_one_manuscript : lamG (1 - 2*(59/100)) (59/100) (3/20) < 1 := by
  have e : lamG (1 - 2*(59/100)) (59/100) (3/20)
      = (17/20 : ℝ) ^ (-(9/50) : ℝ) * (1 - (3/20 : ℝ) ^ (100/59 : ℝ)) ^ (59/50 : ℝ) := by
    unfold lamG; norm_num
  rw [e]
  have h1 := sc_rpow_gt_manuscript
  have h2 : (3/20 : ℝ) ^ (100/59 : ℝ) ≤ 1 := Real.rpow_le_one (by norm_num) (by norm_num) (by norm_num)
  have hY : (1 - (3/20 : ℝ) ^ (100/59 : ℝ)) ^ (59/50 : ℝ) < 191/200 :=
    (Real.rpow_lt_rpow (by linarith) (by linarith) (by norm_num)).trans rpow_bracket_A_manuscript
  calc (17/20 : ℝ) ^ (-(9/50) : ℝ) * (1 - (3/20 : ℝ) ^ (100/59 : ℝ)) ^ (59/50 : ℝ)
      < (1031/1000) * (191/200) :=
        mul_lt_mul'' rpow_bracket_theta_manuscript hY (by positivity)
          (Real.rpow_nonneg (by linarith) _)
    _ < 1 := by norm_num

/-- `A = 1 - λ_G^VGM(s_c) > 0` for the manuscript constants. -/
theorem capA_pos_manuscript : 0 < capA (1 - 2*(59/100)) (59/100) (3/20) := by
  unfold capA; linarith [lamG_sc_lt_one_manuscript]

/-! ### The gas clauses of Assumption `ass:closures` for the capped law -/

/-- `λ_G' < 0` on `(0, 1)` given the certificate `q > 0` on `[0, 1]` and the raw-law sign on
`[s_c, 1)`: on `(0, s_c]` the derivative is `-(A/s_c) (s/s_c)² q(s/s_c) < 0`. -/
theorem lamGcap'_neg (hsc : 0 < sc) (hA : 0 < capA b m sc)
    (hcert : ∀ x ∈ Icc (0:ℝ) 1, 0 < q b m sc x) (hraw : ∀ s ∈ Ico sc 1, lamG' b m s < 0)
    (hs : s ∈ Ioo (0:ℝ) 1) : lamGcap' b m sc s < 0 := by
  unfold lamGcap'
  split_ifs with hle
  · have hx0 : 0 < s / sc := div_pos hs.1 hsc
    have hx1 : s / sc ≤ 1 := (div_le_one hsc).mpr hle
    rw [h'_eq, neg_mul]
    exact neg_neg_of_pos (mul_pos (div_pos hA hsc)
      (mul_pos (pow_pos hx0 2) (hcert (s / sc) ⟨hx0.le, hx1⟩)))
  · exact hraw s ⟨(not_le.mp hle).le, hs.2⟩

/-- The capped law is strictly decreasing on `[0, 1]` (manuscript `ass:closures`, gas clause). -/
theorem lamGcap_strictAntiOn (hm : 0 < m) (hm1 : m < 1) (hq : 0 < b + 2*m) (hsc : 0 < sc)
    (hsc1 : sc < 1) (hA : 0 < capA b m sc) (hcert : ∀ x ∈ Icc (0:ℝ) 1, 0 < q b m sc x)
    (hraw : ∀ s ∈ Ico sc 1, lamG' b m s < 0) : StrictAntiOn (lamGcap b m sc) (Icc 0 1) := by
  refine strictAntiOn_of_deriv_neg (convex_Icc 0 1) (lamGcap_continuousOn hm hm1 hq hsc hsc1) ?_
  intro x hx
  rw [interior_Icc] at hx
  rw [(lamGcap_hasDerivAt hm hsc hsc1 hA.ne' hx).deriv]
  exact lamGcap'_neg hsc hA hcert hraw hx

/-- The capped law is nonnegative on `[0, 1]`. -/
theorem lamGcap_nonneg (hm : 0 < m) (hm1 : m < 1) (hq : 0 < b + 2*m) (hsc : 0 < sc)
    (hsc1 : sc < 1) (hA : 0 < capA b m sc) (hcert : ∀ x ∈ Icc (0:ℝ) 1, 0 < q b m sc x)
    (hraw : ∀ s ∈ Ico sc 1, lamG' b m s < 0) (hs : s ∈ Icc (0:ℝ) 1) :
    0 ≤ lamGcap b m sc s := by
  have hanti := lamGcap_strictAntiOn hm hm1 hq hsc hsc1 hA hcert hraw
  have := hanti.antitoneOn hs (right_mem_Icc.mpr zero_le_one) hs.2
  rwa [lamGcap_one hm hsc1] at this

/-- The capped law is bounded by one on `[0, 1]`. -/
theorem lamGcap_le_one (hm : 0 < m) (hm1 : m < 1) (hq : 0 < b + 2*m) (hsc : 0 < sc)
    (hsc1 : sc < 1) (hA : 0 < capA b m sc) (hcert : ∀ x ∈ Icc (0:ℝ) 1, 0 < q b m sc x)
    (hraw : ∀ s ∈ Ico sc 1, lamG' b m s < 0) (hs : s ∈ Icc (0:ℝ) 1) :
    lamGcap b m sc s ≤ 1 := by
  have hanti := lamGcap_strictAntiOn hm hm1 hq hsc hsc1 hA hcert hraw
  have := hanti.antitoneOn (left_mem_Icc.mpr zero_le_one) hs hs.1
  rwa [lamGcap_zero hsc.le] at this

/-- The gas clauses of Assumption `ass:closures` for the capped law: continuity on `[0, 1]`, strict
monotonicity, normalization `λ_G(0) = 1`, `λ_G(1) = 0`, and `C²` regularity on `(0, 1)` with the
closed-form derivatives `lamGcap'`, `lamGcap''`. -/
theorem lamGcap_closure (hm : 0 < m) (hm1 : m < 1) (hq : 0 < b + 2*m) (hsc : 0 < sc)
    (hsc1 : sc < 1) (hA : 0 < capA b m sc) (hcert : ∀ x ∈ Icc (0:ℝ) 1, 0 < q b m sc x)
    (hraw : ∀ s ∈ Ico sc 1, lamG' b m s < 0) :
    ContinuousOn (lamGcap b m sc) (Icc 0 1) ∧ StrictAntiOn (lamGcap b m sc) (Icc 0 1) ∧
      lamGcap b m sc 0 = 1 ∧ lamGcap b m sc 1 = 0 ∧
      (∀ s ∈ Ioo (0:ℝ) 1, HasDerivAt (lamGcap b m sc) (lamGcap' b m sc s) s) ∧
      (∀ s ∈ Ioo (0:ℝ) 1, HasDerivAt (lamGcap' b m sc) (lamGcap'' b m sc s) s) ∧
      ContinuousOn (lamGcap'' b m sc) (Ioo 0 1) :=
  ⟨lamGcap_continuousOn hm hm1 hq hsc hsc1, lamGcap_strictAntiOn hm hm1 hq hsc hsc1 hA hcert hraw,
    lamGcap_zero hsc.le, lamGcap_one hm hsc1,
    fun _ hs => lamGcap_hasDerivAt hm hsc hsc1 hA.ne' hs,
    fun _ hs => lamGcap'_hasDerivAt hm hsc hsc1 hA.ne' hs,
    lamGcap''_continuousOn hm hsc hsc1 hA.ne'⟩

/-- The manuscript specialization (`m = 0.59`, `b_G = 1 - 2m`, `s_c = 0.15`): `A > 0` is
`capA_pos_manuscript`, the raw law is strictly decreasing on `[s_c, 1)` by
`lamG'_neg_of_sstar_lt` and `sstar_lt_sc_manuscript`, and the only remaining hypothesis is the
sign certificate `q > 0` on `[0, 1]` that the Python code checks
(`capped_raw_vgm_certificate`, `q_min ≥ -tolerance`). -/
theorem lamGcap_closure_manuscript
    (hcert : ∀ x ∈ Icc (0:ℝ) 1, 0 < q (1 - 2*(59/100)) (59/100) (3/20) x) :
    ContinuousOn (lamGcap (1 - 2*(59/100)) (59/100) (3/20)) (Icc 0 1) ∧
      StrictAntiOn (lamGcap (1 - 2*(59/100)) (59/100) (3/20)) (Icc 0 1) ∧
      lamGcap (1 - 2*(59/100)) (59/100) (3/20) 0 = 1 ∧
      lamGcap (1 - 2*(59/100)) (59/100) (3/20) 1 = 0 ∧
      (∀ s ∈ Ioo (0:ℝ) 1, HasDerivAt (lamGcap (1 - 2*(59/100)) (59/100) (3/20))
        (lamGcap' (1 - 2*(59/100)) (59/100) (3/20) s) s) ∧
      (∀ s ∈ Ioo (0:ℝ) 1, HasDerivAt (lamGcap' (1 - 2*(59/100)) (59/100) (3/20))
        (lamGcap'' (1 - 2*(59/100)) (59/100) (3/20) s) s) ∧
      ContinuousOn (lamGcap'' (1 - 2*(59/100)) (59/100) (3/20)) (Ioo 0 1) :=
  lamGcap_closure (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    capA_pos_manuscript hcert
    (fun _ hs => lamG'_neg_of_sstar_lt (by norm_num) (by norm_num)
      (lt_of_lt_of_le sstar_lt_sc_manuscript hs.1) hs.2)

end FlowCell.VGM
