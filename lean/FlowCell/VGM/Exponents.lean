import FlowCell.VGM.Raw

/-!
# Endpoint asymptotics and admissible exponents of the raw VGM closures

This file formalizes the endpoint asymptotics of the raw van Genuchten–Mualem closures of
`latex/supplementary_information.tex`, `sec:si-endpoint-asymptotics`, and the exponent
criteria of Proposition S1 (`prop:admissible-exponents`, parts (i) and (ii)).  The
definitions `A`, `lamL`, `lamG`, `lamG'`, `lamG''` and the derivative certificates are those of
`FlowCell.VGM.Raw`; throughout, `θ := 1 - s` and `q_G := b + 2m`.

Main results (all filters are one-sided: `𝓝[>] 0` for the dry end, `𝓝[<] 1` for the wet end):

* Stage A, expansions of `A(s) = 1 - s^{1/m}` at the wet end (SI, `A(s) = θ/m + O(θ²)`):
  `A_div_theta_tendsto` (`A/θ → 1/m`), `A_sub_theta_div_m_isBigO` (`A - θ/m = O(θ²)`),
  `theta_div_A_tendsto` (`θ/A → m`) and `theta_div_A_sub_isBigO` (`θ/A - m = O(θ)`).
* Stage B, Proposition S1 (i): `lamL_isEquivalent` (`λ_L ~ m² s^{a+2/m}` as `s → 0⁺`) and the
  continuous-extension criterion `lamL_tendsto_zero_iff` (`λ_L(s) → 0` iff `a > -2/m`).
* Stage C, Proposition S1 (ii-a) and the SI order bounds: `lamG_isEquivalent`
  (`λ_G ~ m^{-2m} θ^{q_G}`), `lamG_tendsto_zero_iff` (`λ_G(s) → 0` iff `q_G > 0`),
  `lamG'_isBigO` (`λ_G' = O(θ^{q_G-1})`) and `lamG''_isBigO` (`λ_G'' = O(θ^{q_G-2})`).
* Stage D, the curvature dichotomy.  Writing `λ_G'' = θ^b A^{2m} θ^{-2} · E(s)` with
  `E → q_G (q_G - 1)` (`E_tendsto`), the paper's claim "`λ_G''` is bounded at `s = 1` iff
  `q_G ≥ 2`" is **false at `q_G = 1`**: there `E(s) = O(θ)` (`E_isBigO_of_q_eq_one`) cancels the
  singular prefactor.  The corrected statement is `lamG_curvature_bounded_iff`: for `q_G > 0`,
  `λ_G''` is bounded near `s = 1` iff `q_G ≥ 2` or `q_G = 1`.  The one-directional pieces are
  `lamG''_bounded_of_two_le`, `lamG''_bounded_of_q_eq_one` and `lamG''_unbounded_of_lt_two`
  (the paper's original claim restricted to where it is true).

Proof techniques: difference quotients of `Real.rpow` at `1` and `0`
(`hasDerivAt_iff_tendsto_slope`, `HasDerivAt.isBigO_sub`), a mean-value bound
(`Convex.norm_image_sub_le_of_norm_hasDerivWithin_le`) for the second-order expansion of `A`,
and the `IsEquivalent` / `IsBigO` calculus of `Mathlib.Analysis.Asymptotics`.  The extension
criteria are proved by contradiction from the elementary lower bound `x^p ≥ 1` on `(0, 1]` for
`p ≤ 0`.
-/

namespace FlowCell.VGM

open Real Set Filter Topology Asymptotics

variable {a b m s : ℝ}

/-! ### Elementary one-sided limits -/

/-- `(0, 1)` is a neighbourhood of `1` within `(-∞, 1)`. -/
theorem Ioo_mem_nhdsLT_one : Ioo (0:ℝ) 1 ∈ 𝓝[<] 1 := Ioo_mem_nhdsLT zero_lt_one

/-- `(0, 1)` is a neighbourhood of `0` within `(0, ∞)`. -/
theorem Ioo_mem_nhdsGT_zero : Ioo (0:ℝ) 1 ∈ 𝓝[>] 0 := Ioo_mem_nhdsGT zero_lt_one

/-- `θ = 1 - s → 0⁺` as `s → 1⁻`. -/
theorem tendsto_theta : Tendsto (fun s : ℝ => 1 - s) (𝓝[<] 1) (𝓝[>] 0) := by
  rw [tendsto_nhdsWithin_iff]
  refine ⟨?_, ?_⟩
  · exact ((by fun_prop : Continuous (fun s : ℝ => 1 - s)).tendsto' 1 0 (by simp)).mono_left
      nhdsWithin_le_nhds
  · filter_upwards [Ioo_mem_nhdsLT_one] with s hs
    exact sub_pos.mpr hs.2

/-- `θ = 1 - s → 0` as `s → 1⁻`. -/
theorem tendsto_theta_nhds : Tendsto (fun s : ℝ => 1 - s) (𝓝[<] 1) (𝓝 0) :=
  tendsto_theta.mono_right nhdsWithin_le_nhds

/-- `s^p → 1` as `s → 1⁻`, for every real exponent `p` (continuity of `rpow` away from
`0`). -/
theorem tendsto_rpow_one (p : ℝ) : Tendsto (fun s : ℝ => s ^ p) (𝓝[<] 1) (𝓝 1) := by
  have h := (Real.continuousAt_rpow_const 1 p (Or.inl one_ne_zero)).tendsto
  rw [Real.one_rpow] at h
  exact h.mono_left nhdsWithin_le_nhds

/-- `s^p - 1 = O(1 - s)` as `s → 1⁻` (Lipschitz bound at `s = 1`, from the derivative). -/
theorem rpow_sub_one_isBigO (p : ℝ) :
    (fun s : ℝ => s ^ p - 1) =O[𝓝[<] 1] fun s => 1 - s := by
  have h : HasDerivAt (fun x : ℝ => x ^ p) (p * (1:ℝ) ^ (p - 1)) 1 :=
    Real.hasDerivAt_rpow_const (Or.inl one_ne_zero)
  have h2 := h.isBigO_sub.mono (nhdsWithin_le_nhds (s := Iio 1))
  rw [Real.one_rpow] at h2
  exact (isBigO_neg_right.mpr h2).congr_right (fun x => neg_sub x 1)

/-- `s^{1/m} → 0⁺` as `s → 0⁺`. -/
theorem tendsto_u_zero (hm : 0 < m) :
    Tendsto (fun s : ℝ => s ^ (1/m)) (𝓝[>] 0) (𝓝[>] 0) := by
  rw [tendsto_nhdsWithin_iff]
  refine ⟨?_, ?_⟩
  · have h := (Real.continuousAt_rpow_const 0 (1/m) (Or.inr (by positivity))).tendsto
    rw [Real.zero_rpow (by positivity)] at h
    exact h.mono_left nhdsWithin_le_nhds
  · filter_upwards [self_mem_nhdsWithin] with s hs
    exact Real.rpow_pos_of_pos hs _

/-- A function of the form `P · g` with `P` convergent is `O(g)`. -/
theorem isBigO_mul_of_tendsto {P g : ℝ → ℝ} {l : Filter ℝ} {L : ℝ}
    (hP : Tendsto P l (𝓝 L)) : (fun s => P s * g s) =O[l] g :=
  ((hP.isBigO_one ℝ).mul (isBigO_refl g l)).congr_right (fun s => one_mul (g s))

/-! ### Stage A: wet-end expansions of `A(s) = 1 - s^{1/m}` -/

/-- `A(s)/θ → 1/m` as `s → 1⁻`: the difference quotient of `s ↦ s^{1/m}` at `s = 1`
(SI `sec:si-endpoint-asymptotics`, leading order of `A(s) = θ/m + O(θ²)`). -/
theorem A_div_theta_tendsto :
    Tendsto (fun s => A m s / (1 - s)) (𝓝[<] 1) (𝓝 (1/m)) := by
  have h : HasDerivAt (fun x : ℝ => x ^ (1/m)) (1/m * (1:ℝ) ^ (1/m - 1)) 1 :=
    Real.hasDerivAt_rpow_const (Or.inl one_ne_zero)
  rw [Real.one_rpow, mul_one] at h
  have h2 := (hasDerivAt_iff_tendsto_slope.mp h).mono_left
    (nhdsWithin_mono _ (fun x (hx : x ∈ Iio 1) => ne_of_lt hx))
  refine h2.congr' ?_
  filter_upwards [Ioo_mem_nhdsLT_one] with s hs
  have hθ : (1 - s) ≠ 0 := (sub_pos.mpr hs.2).ne'
  have hθ' : (s - 1) ≠ 0 := by intro h; apply hθ; linarith
  simp only [slope, vsub_eq_sub, smul_eq_mul, Real.one_rpow, A]
  field_simp
  ring

/-- `θ/A(s) → m` as `s → 1⁻` (SI `sec:si-endpoint-asymptotics`). -/
theorem theta_div_A_tendsto (hm : 0 < m) :
    Tendsto (fun s => (1 - s) / A m s) (𝓝[<] 1) (𝓝 m) := by
  have h := A_div_theta_tendsto.inv₀ (by positivity)
  rw [one_div, inv_inv] at h
  refine h.congr' ?_
  filter_upwards with s
  simp [inv_div]

/-- Second-order wet-end expansion of `A`: `A(s) - θ/m = O(θ²)` as `s → 1⁻`
(SI `sec:si-endpoint-asymptotics`, `A(s) = θ/m + O(θ²)`).  Proof: two mean-value bounds on
`[1/2, 1]`, first for `x ↦ x^{1/m-1}` (derivative `(1/m - 1) x^{1/m-2}`, bounded by
`4|1/m - 1|`), then for `x ↦ x^{1/m} - x/m` (derivative `(x^{1/m-1} - 1)/m = O(1 - x)`). -/
theorem A_sub_theta_div_m_isBigO (hm : 0 < m) :
    (fun s => A m s - (1 - s) / m) =O[𝓝[<] 1] fun s => (1 - s) ^ 2 := by
  set C₁ : ℝ := |1/m - 1| * 4 with hC₁
  have hC₁0 : 0 ≤ C₁ := by positivity
  -- Step 1: Lipschitz bound for `x ↦ x^{1/m-1}` at `x = 1` on `[1/2, 1]`.
  have hψ : ∀ x ∈ Icc (1/2 : ℝ) 1, |x ^ (1/m - 1) - 1| ≤ C₁ * (1 - x) := by
    intro x hx
    have key := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      (f := fun y : ℝ => y ^ (1/m - 1)) (f' := fun y => (1/m - 1) * y ^ (1/m - 1 - 1))
      (s := Icc (1/2 : ℝ) 1) (C := C₁) ?_ ?_ (convex_Icc _ _) (x := 1) (y := x)
      ⟨by norm_num, le_rfl⟩ hx
    · rw [Real.norm_eq_abs, Real.norm_eq_abs, Real.one_rpow,
        abs_of_nonpos (sub_nonpos.mpr hx.2), neg_sub] at key
      exact key
    · intro y hy
      have hy0 : y ≠ 0 := by linarith [hy.1]
      exact (Real.hasDerivAt_rpow_const (Or.inl hy0)).hasDerivWithinAt
    · intro y hy
      have hy0 : 0 < y := by linarith [hy.1]
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (Real.rpow_nonneg hy0.le _), hC₁]
      have h4 : y ^ (1/m - 1 - 1) ≤ 4 := by
        calc y ^ (1/m - 1 - 1) ≤ y ^ (-2 : ℝ) :=
              Real.rpow_le_rpow_of_exponent_ge hy0 hy.2 (by linarith [one_div_pos.mpr hm])
          _ = (y ^ 2)⁻¹ := by rw [Real.rpow_neg hy0.le, Real.rpow_two]
          _ ≤ 4 := by
              rw [inv_le_comm₀ (by positivity) (by norm_num)]
              nlinarith [hy.1]
      exact mul_le_mul_of_nonneg_left h4 (abs_nonneg _)
  -- Step 2: mean-value bound for `x ↦ x^{1/m} - x/m` on `[s, 1]`.
  refine IsBigO.of_bound (C₁ / m) ?_
  filter_upwards [Ioo_mem_nhdsLT (by norm_num : (1/2 : ℝ) < 1)] with s hs
  have hs0 : 0 < s := by linarith [hs.1]
  have hθ : 0 < 1 - s := sub_pos.mpr hs.2
  have key := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (f := fun y : ℝ => y ^ (1/m) - 1/m * y) (f' := fun y => 1/m * y ^ (1/m - 1) - 1/m)
    (s := Icc s 1) (C := C₁ / m * (1 - s)) ?_ ?_ (convex_Icc _ _) (x := 1) (y := s)
    ⟨hs.2.le, le_rfl⟩ ⟨le_rfl, hs.2.le⟩
  · rw [Real.norm_eq_abs, Real.norm_eq_abs, Real.one_rpow,
      abs_of_nonpos (by linarith : s - 1 ≤ 0), neg_sub] at key
    rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (by positivity : (0:ℝ) ≤ (1 - s) ^ 2)]
    have e : A m s - (1 - s) / m = -((s ^ (1/m) - 1/m * s) - (1 - 1/m * 1)) := by
      unfold A; ring
    rw [e, abs_neg]
    calc |s ^ (1/m) - 1/m * s - (1 - 1/m * 1)| ≤ C₁ / m * (1 - s) * (1 - s) := key
      _ = C₁ / m * (1 - s) ^ 2 := by ring
  · intro y hy
    have hy0 : y ≠ 0 := by linarith [hy.1]
    have h := (Real.hasDerivAt_rpow_const (p := 1/m) (Or.inl hy0)).sub
      ((hasDerivAt_id' y).const_mul (1/m))
    exact (h.congr_deriv (by ring)).hasDerivWithinAt
  · intro y hy
    have hy1 : y ∈ Icc (1/2 : ℝ) 1 := ⟨by linarith [hy.1, hs.1], hy.2⟩
    have hyψ := hψ y hy1
    have hys : 1 - y ≤ 1 - s := by linarith [hy.1]
    rw [Real.norm_eq_abs]
    calc |1/m * y ^ (1/m - 1) - 1/m| = 1/m * |y ^ (1/m - 1) - 1| := by
          rw [← mul_sub_one, abs_mul, abs_of_pos (by positivity)]
      _ ≤ 1/m * (C₁ * (1 - y)) := by gcongr
      _ = C₁ / m * (1 - y) := by ring
      _ ≤ C₁ / m * (1 - s) := by gcongr

/-- `θ/A(s) - m = O(θ)` as `s → 1⁻`: the second-order expansion of `A` transported to the
reciprocal ratio (used for the `q_G = 1` cancellation in Stage D). -/
theorem theta_div_A_sub_isBigO (hm : 0 < m) :
    (fun s => (1 - s) / A m s - m) =O[𝓝[<] 1] fun s => 1 - s := by
  obtain ⟨C, hC0, hC⟩ := isBigO_iff'.mp (A_sub_theta_div_m_isBigO hm)
  have hbd : ∀ᶠ s in 𝓝[<] 1, (1 - s) / A m s ≤ m + 1 :=
    (theta_div_A_tendsto hm).eventually (eventually_le_nhds (by linarith))
  refine IsBigO.of_bound (m * C * (m + 1)) ?_
  filter_upwards [hC, hbd, Ioo_mem_nhdsLT_one] with s hC hbd hs
  have hA : 0 < A m s := A_pos hm hs
  have hθ : 0 < 1 - s := sub_pos.mpr hs.2
  rw [Real.norm_eq_abs, Real.norm_eq_abs,
    abs_of_nonneg (by positivity : (0:ℝ) ≤ (1 - s) ^ 2)] at hC
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos hθ]
  have e : (1 - s) / A m s - m = -(m / A m s) * (A m s - (1 - s) / m) := by
    field_simp
    ring
  rw [e, abs_mul, abs_neg, abs_of_pos (by positivity)]
  calc m / A m s * |A m s - (1 - s) / m| ≤ m / A m s * (C * (1 - s) ^ 2) := by gcongr
    _ = m * C * ((1 - s) / A m s) * (1 - s) := by ring
    _ ≤ m * C * (m + 1) * (1 - s) := by gcongr

/-! ### Stage B: dry-end asymptotics of `λ_L` (Proposition S1 (i)) -/

/-- The Mualem bracket satisfies `1 - (1 - s^{1/m})^m ~ m s^{1/m}` as `s → 0⁺` (SI, proof of
`prop:admissible-exponents` (i): `1 - (1 - s^{1/m})^m = m s^{1/m} + O(s^{2/m})`).  Proof: the
derivative of `u ↦ 1 - (1 - u)^m` at `u = 0` is `m`, composed with `u = s^{1/m} → 0⁺`. -/
theorem F_div_isEquivalent (hm : 0 < m) :
    (fun s : ℝ => 1 - (1 - s ^ (1/m)) ^ m) ~[𝓝[>] 0] fun s => m * s ^ (1/m) := by
  have hg : HasDerivAt (fun u : ℝ => 1 - (1 - u) ^ m) m 0 := by
    have h1 : HasDerivAt (fun u : ℝ => 1 - u) (-1) 0 := (hasDerivAt_id' (0:ℝ)).const_sub 1
    have h2 := (h1.rpow_const (p := m) (Or.inl (by norm_num))).const_sub 1
    refine h2.congr_deriv ?_
    simp
  have hslope := hasDerivAt_iff_tendsto_slope.mp hg
  have hu : Tendsto (fun s : ℝ => s ^ (1/m)) (𝓝[>] 0) (𝓝[≠] 0) :=
    (tendsto_u_zero hm).mono_right (nhdsWithin_mono _ (fun x (hx : x ∈ Ioi 0) => ne_of_gt hx))
  have h := (hslope.comp hu).const_mul (1/m)
  rw [one_div_mul_cancel hm.ne'] at h
  refine (isEquivalent_iff_tendsto_one ?_).mpr ?_
  · filter_upwards [self_mem_nhdsWithin] with s hs
    exact (mul_pos hm (Real.rpow_pos_of_pos hs _)).ne'
  · refine h.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with s hs
    have hu0 : 0 < s ^ (1/m) := Real.rpow_pos_of_pos hs _
    simp only [Pi.div_apply, Function.comp, slope, vsub_eq_sub, smul_eq_mul, sub_zero,
      Real.one_rpow, sub_self]
    field_simp

/-- Proposition S1 (i), first sentence: `λ_L(s) ~ m² s^{a + 2/m}` as `s → 0⁺`, i.e.
`λ_L(s) = m² s^{a+2/m}(1 + o(1))`. -/
theorem lamL_isEquivalent (hm : 0 < m) :
    lamL a m ~[𝓝[>] 0] fun s => m ^ 2 * s ^ (a + 2/m) := by
  have h1 : (fun s : ℝ => s ^ a) ~[𝓝[>] 0] fun s => s ^ a := IsEquivalent.refl
  have h2 := h1.mul ((F_div_isEquivalent hm).pow 2)
  refine (h2.congr_left ?_).congr_right ?_
  · exact Eventually.of_forall (fun s => rfl)
  · filter_upwards [self_mem_nhdsWithin] with s hs
    simp only [Pi.mul_apply, Pi.pow_apply]
    rw [Real.rpow_add hs, rpow_two_div hs]
    ring

/-- Proposition S1 (i), extension criterion: `λ_L(s) → 0` as `s → 0⁺` (so that `λ_L` extends
continuously to `s = 0` with `λ_L(0) = 0`) if and only if `a > -2/m`.  For `a + 2/m ≤ 0` the
comparison function `m² s^{a+2/m}` stays `≥ m² > 0` on `(0, 1)`. -/
theorem lamL_tendsto_zero_iff (hm : 0 < m) :
    Tendsto (lamL a m) (𝓝[>] 0) (𝓝 0) ↔ -2/m < a := by
  have hneg : -2/m = -(2/m) := by ring
  rw [(lamL_isEquivalent hm).tendsto_nhds_iff, hneg]
  constructor
  · intro h
    by_contra hle
    have hq : a + 2/m ≤ 0 := by linarith [not_lt.mp hle]
    have hlow : ∀ᶠ s in 𝓝[>] 0, m ^ 2 ≤ m ^ 2 * s ^ (a + 2/m) := by
      filter_upwards [Ioo_mem_nhdsGT_zero] with s hs
      have h1 := Real.one_le_rpow_of_pos_of_le_one_of_nonpos hs.1 hs.2.le hq
      nlinarith [sq_nonneg m]
    have := ge_of_tendsto h hlow
    nlinarith [sq_pos_of_pos hm]
  · intro ha
    have hq : 0 < a + 2/m := by linarith
    have h2 : Tendsto (fun x : ℝ => x ^ (a + 2/m)) (𝓝 0) (𝓝 0) := by
      have := (Real.continuousAt_rpow_const 0 (a + 2/m) (Or.inr hq.le)).tendsto
      rwa [Real.zero_rpow hq.ne'] at this
    have := (h2.mono_left (nhdsWithin_le_nhds (s := Ioi 0))).const_mul (m ^ 2)
    rwa [mul_zero] at this

/-! ### Stage C: wet-end asymptotics of `λ_G` and the SI order bounds -/

/-- Factorization `θ^p A^q = (A/θ)^q θ^{p+q}` on `(0, 1)`. -/
theorem theta_rpow_mul_A_rpow (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) (p q : ℝ) :
    (1 - s) ^ p * A m s ^ q = (A m s / (1 - s)) ^ q * (1 - s) ^ (p + q) := by
  have hθ : 0 < 1 - s := sub_pos.mpr hs.2
  have hA : 0 < A m s := A_pos hm hs
  have hθq : 0 < (1 - s) ^ q := Real.rpow_pos_of_pos hθ q
  rw [Real.div_rpow hA.le hθ.le, Real.rpow_add hθ]
  field_simp

/-- `(A/θ)^{2m} → m^{-2m}` as `s → 1⁻`. -/
theorem A_div_theta_rpow_tendsto (hm : 0 < m) :
    Tendsto (fun s => (A m s / (1 - s)) ^ (2*m)) (𝓝[<] 1) (𝓝 (m ^ (-(2*m)))) := by
  have h := ((Real.continuousAt_rpow_const (1/m) (2*m) (Or.inl (by positivity))).tendsto).comp
    (A_div_theta_tendsto (m := m))
  rw [one_div, Real.inv_rpow hm.le, ← Real.rpow_neg hm.le] at h
  exact h

/-- `(A/θ)^{2m} θ^p ~ m^{-2m} θ^p` as `s → 1⁻`, for every real `p`. -/
theorem A_div_theta_rpow_mul_isEquivalent (hm : 0 < m) (p : ℝ) :
    (fun s => (A m s / (1 - s)) ^ (2*m) * (1 - s) ^ p) ~[𝓝[<] 1]
      fun s => m ^ (-(2*m)) * (1 - s) ^ p := by
  have h1 : (fun s => (A m s / (1 - s)) ^ (2*m)) ~[𝓝[<] 1] Function.const ℝ (m ^ (-(2*m))) :=
    (isEquivalent_const_iff_tendsto (by positivity)).mpr (A_div_theta_rpow_tendsto hm)
  exact h1.mul (IsEquivalent.refl (u := fun s => (1 - s) ^ p))

/-- Proposition S1 (ii-a) / SI `sec:si-endpoint-asymptotics`: `λ_G(s) ~ m^{-2m} θ^{q_G}` as
`s → 1⁻`, i.e. `λ_G = m^{-2m} θ^{b+2m}(1 + o(1))`. -/
theorem lamG_isEquivalent (hm : 0 < m) :
    lamG b m ~[𝓝[<] 1] fun s => m ^ (-(2*m)) * (1 - s) ^ (b + 2*m) := by
  refine (A_div_theta_rpow_mul_isEquivalent hm (b + 2*m)).congr_left ?_
  filter_upwards [Ioo_mem_nhdsLT_one] with s hs
  rw [← theta_rpow_mul_A_rpow hm hs]
  rfl

/-- Proposition S1 (ii), extension criterion: `λ_G(s) → 0` as `s → 1⁻` (so that `λ_G`
extends continuously to `s = 1` with `λ_G(1) = 0`) if and only if `q_G = b + 2m > 0`.  The `⇐`
direction is `lamG_tendsto_one`; for `q_G ≤ 0` the comparison function `m^{-2m} θ^{q_G}` stays
`≥ m^{-2m} > 0` on `(0, 1)`. -/
theorem lamG_tendsto_zero_iff (hm : 0 < m) (hm1 : m < 1) :
    Tendsto (lamG b m) (𝓝[<] 1) (𝓝 0) ↔ 0 < b + 2*m := by
  refine ⟨fun h => ?_, lamG_tendsto_one hm hm1⟩
  rw [(lamG_isEquivalent hm).tendsto_nhds_iff] at h
  by_contra hq
  have hq' : b + 2*m ≤ 0 := not_lt.mp hq
  have hpos : 0 < m ^ (-(2*m)) := Real.rpow_pos_of_pos hm _
  have hlow : ∀ᶠ s in 𝓝[<] 1, m ^ (-(2*m)) ≤ m ^ (-(2*m)) * (1 - s) ^ (b + 2*m) := by
    filter_upwards [Ioo_mem_nhdsLT_one] with s hs
    have hθ : 0 < 1 - s := sub_pos.mpr hs.2
    have h1 := Real.one_le_rpow_of_pos_of_le_one_of_nonpos hθ (by linarith [hs.1]) hq'
    nlinarith
  have := ge_of_tendsto h hlow
  linarith

/-- SI order bound `λ_G' = O(θ^{q_G - 1})` as `s → 1⁻` (Proposition S1 (ii), `k = 1`).  From
the closed form, `λ_G' = -(A/θ)^{2m-1} [b (A/θ) + 2 s^{1/m-1}] · θ^{q_G-1}` with a convergent
prefactor. -/
theorem lamG'_isBigO (hm : 0 < m) :
    lamG' b m =O[𝓝[<] 1] fun s => (1 - s) ^ (b + 2*m - 1) := by
  have hPlim : Tendsto (fun s => -((A m s / (1 - s)) ^ (2*m - 1)
      * (b * (A m s / (1 - s)) + 2 * s ^ (1/m - 1)))) (𝓝[<] 1)
      (𝓝 (-((1/m) ^ (2*m - 1) * (b * (1/m) + 2 * 1)))) := by
    have h1 : Tendsto (fun s => A m s / (1 - s)) (𝓝[<] 1) (𝓝 (1/m)) := A_div_theta_tendsto
    have h2 := ((Real.continuousAt_rpow_const (1/m) (2*m - 1)
      (Or.inl (by positivity))).tendsto).comp h1
    exact (h2.mul ((h1.const_mul b).add ((tendsto_rpow_one (1/m - 1)).const_mul 2))).neg
  refine (isBigO_mul_of_tendsto hPlim).congr' ?_ EventuallyEq.rfl
  filter_upwards [Ioo_mem_nhdsLT_one] with s hs
  have hθ : 0 < 1 - s := sub_pos.mpr hs.2
  have hA : 0 < A m s := A_pos hm hs
  simp only [lamG']
  rw [Real.div_rpow hA.le hθ.le, show b + 2*m - 1 = (b - 1) + (2*m - 1) + 1 by ring,
    Real.rpow_add hθ, Real.rpow_add hθ, Real.rpow_one]
  have hθ1 : 0 < (1 - s) ^ (2*m - 1) := Real.rpow_pos_of_pos hθ _
  unfold A
  field_simp

/-! ### The curvature bracket `E` -/

/-- The rescaled curvature bracket `E(s) := θ² · [bracket of λ_G'']`, so that
`λ_G'' = θ^b A^{2m} θ^{-2} E(s)` (`lamG''_eq`).  In terms of `r := θ/A`,
`E = (b + 2 s^{1/m-1} r)² - b - 2(1/m - 1) s^{1/m-2} θ r - (2/m) s^{2/m-2} r²` (`E_eq`), which
tends to `q_G (q_G - 1)` as `s → 1⁻` (`E_tendsto`). -/
noncomputable def E (b m : ℝ) (s : ℝ) : ℝ :=
  (1 - s) ^ 2 * ((b / (1 - s) + 2 * s ^ (1/m - 1) / A m s) ^ 2 - b / (1 - s) ^ 2
    - 2 * (1/m - 1) * s ^ (1/m - 2) / A m s - 2 / m * s ^ (2/m - 2) / (A m s) ^ 2)

/-- `λ_G'' = θ^b A^{2m} θ^{-2} · E(s)` on `(0, 1)`. -/
theorem lamG''_eq (hs : s ∈ Ioo (0:ℝ) 1) :
    lamG'' b m s = (1 - s) ^ b * (A m s) ^ (2*m) / (1 - s) ^ 2 * E b m s := by
  have hθ : 0 < 1 - s := sub_pos.mpr hs.2
  unfold lamG'' E A
  field_simp

/-- `E` in terms of the ratio `r = θ/A` (valid on `(0, 1)`). -/
theorem E_eq (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    E b m s = (b + 2 * s ^ (1/m - 1) * ((1 - s) / A m s)) ^ 2 - b
      - 2 * (1/m - 1) * s ^ (1/m - 2) * (1 - s) * ((1 - s) / A m s)
      - 2 / m * s ^ (2/m - 2) * ((1 - s) / A m s) ^ 2 := by
  have hθ : 0 < 1 - s := sub_pos.mpr hs.2
  have hA : 0 < A m s := A_pos hm hs
  unfold E
  field_simp

/-- `E(s) → q_G (q_G - 1)` as `s → 1⁻` (using `θ/A → m`, `s^{1/m-1} → 1`,
`s^{1/m-2} → 1`, `s^{2/m-2} → 1`). -/
theorem E_tendsto (hm : 0 < m) :
    Tendsto (E b m) (𝓝[<] 1) (𝓝 ((b + 2*m) * (b + 2*m - 1))) := by
  have hr := theta_div_A_tendsto hm
  have hp1 := tendsto_rpow_one (1/m - 1)
  have hp2 := tendsto_rpow_one (1/m - 2)
  have hp3 := tendsto_rpow_one (2/m - 2)
  have hθ := tendsto_theta_nhds
  have h : Tendsto (fun s => (b + 2 * s ^ (1/m - 1) * ((1 - s) / A m s)) ^ 2 - b
      - 2 * (1/m - 1) * s ^ (1/m - 2) * (1 - s) * ((1 - s) / A m s)
      - 2 / m * s ^ (2/m - 2) * ((1 - s) / A m s) ^ 2) (𝓝[<] 1)
      (𝓝 ((b + 2 * 1 * m) ^ 2 - b - 2 * (1/m - 1) * 1 * 0 * m - 2 / m * 1 * m ^ 2)) := by
    refine ((((((hp1.const_mul 2).mul hr).const_add b).pow 2).sub_const b).sub ?_).sub ?_
    · exact ((hp2.const_mul _).mul hθ).mul hr
    · exact (hp3.const_mul _).mul (hr.pow 2)
  have e : (b + 2 * 1 * m) ^ 2 - b - 2 * (1/m - 1) * 1 * 0 * m - 2 / m * 1 * m ^ 2
      = (b + 2*m) * (b + 2*m - 1) := by
    field_simp
    ring
  rw [e] at h
  refine h.congr' ?_
  filter_upwards [Ioo_mem_nhdsLT_one] with s hs
  exact (E_eq hm hs).symm

/-- The prefactor written as `(A/θ)^{2m} θ^{q_G - 2}` on `(0, 1)`. -/
theorem prefactor_eq (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    (1 - s) ^ b * (A m s) ^ (2*m) / (1 - s) ^ 2
      = (A m s / (1 - s)) ^ (2*m) * (1 - s) ^ (b + 2*m - 2) := by
  have hθ : 0 < 1 - s := sub_pos.mpr hs.2
  rw [theta_rpow_mul_A_rpow hm hs, show b + 2*m - 2 = (b + 2*m) + (-2) by ring,
    Real.rpow_add hθ (b + 2*m) (-2), Real.rpow_neg hθ.le 2, Real.rpow_two]
  ring

/-- The singular prefactor of `λ_G''`: `θ^b A^{2m} θ^{-2} ~ m^{-2m} θ^{q_G - 2}` as
`s → 1⁻`. -/
theorem prefactor_isEquivalent (hm : 0 < m) :
    (fun s => (1 - s) ^ b * (A m s) ^ (2*m) / (1 - s) ^ 2) ~[𝓝[<] 1]
      fun s => m ^ (-(2*m)) * (1 - s) ^ (b + 2*m - 2) := by
  refine (A_div_theta_rpow_mul_isEquivalent hm (b + 2*m - 2)).congr_left ?_
  filter_upwards [Ioo_mem_nhdsLT_one] with s hs
  exact (prefactor_eq hm hs).symm

/-- SI order bound `λ_G'' = O(θ^{q_G - 2})` as `s → 1⁻` (Proposition S1 (ii), `k = 2`):
`λ_G'' = (A/θ)^{2m} E(s) · θ^{q_G-2}` with a convergent prefactor. -/
theorem lamG''_isBigO (hm : 0 < m) :
    lamG'' b m =O[𝓝[<] 1] fun s => (1 - s) ^ (b + 2*m - 2) := by
  have hPlim : Tendsto (fun s => (A m s / (1 - s)) ^ (2*m) * E b m s) (𝓝[<] 1)
      (𝓝 (m ^ (-(2*m)) * ((b + 2*m) * (b + 2*m - 1)))) :=
    (A_div_theta_rpow_tendsto hm).mul (E_tendsto hm)
  refine (isBigO_mul_of_tendsto hPlim).congr' ?_ EventuallyEq.rfl
  filter_upwards [Ioo_mem_nhdsLT_one] with s hs
  rw [lamG''_eq hs, prefactor_eq hm hs]
  ring

/-! ### Stage D: the curvature dichotomy at the wet end -/

/-- At `q_G = 1` the bracket vanishes to first order: `E(s) = O(θ)` as `s → 1⁻`.  With
`r = θ/A`, `p₁ = s^{1/m-1}`, `p₂ = s^{1/m-2}`, `p₃ = s^{2/m-2}`,
`E = [(b + 2p₁r)² - (b + 2m)²] - 2(1/m - 1) p₂ r · θ
     - (2/m)[p₃ (r - m)(r + m) + m²(p₃ - 1)]`
plus the constant `(b + 2m)² - b - 2m = 0`, and each bracket is `O(θ)` by
`theta_div_A_sub_isBigO` (`r - m = O(θ)`) and `rpow_sub_one_isBigO` (`p_i - 1 = O(θ)`). -/
theorem E_isBigO_of_q_eq_one (hm : 0 < m) (hb : b + 2*m = 1) :
    E b m =O[𝓝[<] 1] fun s => 1 - s := by
  have hr : (fun s => (1 - s) / A m s - m) =O[𝓝[<] 1] fun s => 1 - s :=
    theta_div_A_sub_isBigO hm
  have hp1 : (fun s : ℝ => s ^ (1/m - 1) - 1) =O[𝓝[<] 1] fun s => 1 - s :=
    rpow_sub_one_isBigO _
  have hp3 : (fun s : ℝ => s ^ (2/m - 2) - 1) =O[𝓝[<] 1] fun s => 1 - s :=
    rpow_sub_one_isBigO _
  have hrt := theta_div_A_tendsto hm
  have hp1t := tendsto_rpow_one (1/m - 1)
  have hp2t := tendsto_rpow_one (1/m - 2)
  have hp3t := tendsto_rpow_one (2/m - 2)
  have hp1b : (fun s : ℝ => s ^ (1/m - 1)) =O[𝓝[<] 1] fun _ => (1:ℝ) := hp1t.isBigO_one ℝ
  have hp3b : (fun s : ℝ => s ^ (2/m - 2)) =O[𝓝[<] 1] fun _ => (1:ℝ) := hp3t.isBigO_one ℝ
  have hrpm : (fun s => (1 - s) / A m s + m) =O[𝓝[<] 1] fun _ => (1:ℝ) :=
    (hrt.add_const m).isBigO_one ℝ
  have hS : (fun s : ℝ => 2*b + 2 * s ^ (1/m - 1) * ((1 - s) / A m s) + 2*m) =O[𝓝[<] 1]
      fun _ => (1:ℝ) :=
    ((((hp1t.const_mul 2).mul hrt).const_add (2*b)).add_const (2*m)).isBigO_one ℝ
  have hQ : (fun s : ℝ => 2 * (1/m - 1) * s ^ (1/m - 2) * ((1 - s) / A m s)) =O[𝓝[<] 1]
      fun _ => (1:ℝ) :=
    ((hp2t.const_mul (2 * (1/m - 1))).mul hrt).isBigO_one ℝ
  -- the three `O(θ)` pieces
  have hT1 : (fun s : ℝ => 2 * (s ^ (1/m - 1) * ((1 - s) / A m s - m) + m * (s ^ (1/m - 1) - 1))
      * (2*b + 2 * s ^ (1/m - 1) * ((1 - s) / A m s) + 2*m)) =O[𝓝[<] 1] fun s => 1 - s := by
    have h1 : (fun s : ℝ => s ^ (1/m - 1) * ((1 - s) / A m s - m)) =O[𝓝[<] 1] fun s => 1 - s :=
      (hp1b.mul hr).congr_right (fun s => one_mul _)
    have h2 := (h1.add (hp1.const_mul_left m)).const_mul_left 2
    exact (h2.mul hS).congr_right (fun s => mul_one _)
  have hT2 : (fun s : ℝ => 2 * (1/m - 1) * s ^ (1/m - 2) * ((1 - s) / A m s) * (1 - s))
      =O[𝓝[<] 1] fun s => 1 - s :=
    (hQ.mul (isBigO_refl (fun s : ℝ => 1 - s) _)).congr_right (fun s => one_mul _)
  have hT3 : (fun s : ℝ => 2 / m * (s ^ (2/m - 2)
      * (((1 - s) / A m s - m) * ((1 - s) / A m s + m))
      + m ^ 2 * (s ^ (2/m - 2) - 1))) =O[𝓝[<] 1] fun s => 1 - s := by
    have h1 : (fun s : ℝ => ((1 - s) / A m s - m) * ((1 - s) / A m s + m)) =O[𝓝[<] 1]
        fun s => 1 - s :=
      (hr.mul hrpm).congr_right (fun s => mul_one _)
    have h2 : (fun s : ℝ => s ^ (2/m - 2) * (((1 - s) / A m s - m) * ((1 - s) / A m s + m)))
        =O[𝓝[<] 1] fun s => 1 - s :=
      (hp3b.mul h1).congr_right (fun s => one_mul _)
    exact (h2.add (hp3.const_mul_left (m ^ 2))).const_mul_left (2 / m)
  refine ((hT1.sub hT2).sub hT3).congr' ?_ EventuallyEq.rfl
  filter_upwards [Ioo_mem_nhdsLT_one] with s hs
  have h2m : 2 / m * m ^ 2 = 2 * m := by
    field_simp
  have hK : (b + 2*m) ^ 2 - b - 2 / m * m ^ 2 = 0 := by
    rw [h2m]
    linear_combination (b + 2*m) * hb
  rw [E_eq hm hs]
  linear_combination -hK

/-- Curvature bounded for `q_G ≥ 2` (the half of the paper's claim that is correct):
`|λ_G''| ≤ C θ^{q_G-2} ≤ C` near `s = 1`. -/
theorem lamG''_bounded_of_two_le (hm : 0 < m) (hq : 2 ≤ b + 2*m) :
    ∃ C, ∀ᶠ s in 𝓝[<] 1, |lamG'' b m s| ≤ C := by
  obtain ⟨C, hC0, hC⟩ := isBigO_iff'.mp (lamG''_isBigO (b := b) hm)
  refine ⟨C, ?_⟩
  filter_upwards [hC, Ioo_mem_nhdsLT_one] with s hC hs
  have hθ : 0 < 1 - s := sub_pos.mpr hs.2
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos (Real.rpow_pos_of_pos hθ _)] at hC
  have h1 : (1 - s) ^ (b + 2*m - 2) ≤ 1 :=
    Real.rpow_le_one hθ.le (by linarith [hs.1]) (by linarith)
  calc |lamG'' b m s| ≤ C * (1 - s) ^ (b + 2*m - 2) := hC
    _ ≤ C * 1 := by gcongr
    _ = C := mul_one C

/-- Curvature bounded for `q_G = 1` (the manuscript choice `b_G = 1 - 2m`), contrary to the
paper's "iff `q_G ≥ 2`": the prefactor `θ^b A^{2m} θ^{-2} ~ m^{-2m} θ^{-1}` is singular, but
the bracket `E(s) = O(θ)` cancels it, so `λ_G'' = O(1)` near `s = 1`. -/
theorem lamG''_bounded_of_q_eq_one (hm : 0 < m) (hb : b + 2*m = 1) :
    ∃ C, ∀ᶠ s in 𝓝[<] 1, |lamG'' b m s| ≤ C := by
  have hpre : (fun s => (1 - s) ^ b * (A m s) ^ (2*m) / (1 - s) ^ 2) =O[𝓝[<] 1]
      fun s => (1 - s) ^ (b + 2*m - 2) :=
    (prefactor_isEquivalent hm).isBigO.trans
      ((isBigO_refl (fun s : ℝ => (1 - s) ^ (b + 2*m - 2)) _).const_mul_left (m ^ (-(2*m))))
  have h := hpre.mul (E_isBigO_of_q_eq_one hm hb)
  have h' : lamG'' b m =O[𝓝[<] 1] fun _ => (1:ℝ) := by
    refine h.congr' ?_ ?_
    · filter_upwards [Ioo_mem_nhdsLT_one] with s hs
      exact (lamG''_eq hs).symm
    · filter_upwards [Ioo_mem_nhdsLT_one] with s hs
      have hθ : 0 < 1 - s := sub_pos.mpr hs.2
      rw [show b + 2*m - 2 = -1 by linarith, Real.rpow_neg_one, inv_mul_cancel₀ hθ.ne']
  obtain ⟨C, hC⟩ := h'.bound
  refine ⟨C, ?_⟩
  filter_upwards [hC] with s hC
  simpa [Real.norm_eq_abs] using hC

/-- `θ^{q_G - 2} → +∞` as `s → 1⁻` when `q_G < 2`. -/
theorem theta_rpow_tendsto_atTop (hq : b + 2*m < 2) :
    Tendsto (fun s : ℝ => (1 - s) ^ (b + 2*m - 2)) (𝓝[<] 1) atTop := by
  have h1 : Tendsto (fun s : ℝ => (1 - s)⁻¹) (𝓝[<] 1) atTop :=
    tendsto_inv_nhdsGT_zero.comp tendsto_theta
  have h2 := (tendsto_rpow_atTop (by linarith : 0 < 2 - (b + 2*m))).comp h1
  refine h2.congr' ?_
  filter_upwards [Ioo_mem_nhdsLT_one] with s hs
  have hθ : 0 < 1 - s := sub_pos.mpr hs.2
  simp only [Function.comp]
  rw [Real.inv_rpow hθ.le, ← Real.rpow_neg hθ.le]
  congr 1
  ring

/-- The paper's claim restricted to where it is true: for `0 < q_G < 2` with `q_G ≠ 1`, the
curvature `λ_G''` is unbounded near `s = 1` (indeed `|λ_G''| → +∞`), since
`E → q_G (q_G - 1) ≠ 0` while the prefactor `(A/θ)^{2m} θ^{q_G - 2} → +∞`. -/
theorem lamG''_unbounded_of_lt_two (hm : 0 < m) (hq0 : 0 < b + 2*m) (hq1 : b + 2*m ≠ 1)
    (hq2 : b + 2*m < 2) : ¬ ∃ C, ∀ᶠ s in 𝓝[<] 1, |lamG'' b m s| ≤ C := by
  rintro ⟨C, hC⟩
  have hE : Tendsto (fun s => |E b m s|) (𝓝[<] 1) (𝓝 |(b + 2*m) * (b + 2*m - 1)|) :=
    (E_tendsto hm).abs
  have hEpos : 0 < |(b + 2*m) * (b + 2*m - 1)| :=
    abs_pos.mpr (mul_ne_zero hq0.ne' (sub_ne_zero.mpr hq1))
  have hpre : Tendsto (fun s => (A m s / (1 - s)) ^ (2*m) * (1 - s) ^ (b + 2*m - 2)) (𝓝[<] 1)
      atTop :=
    (A_div_theta_rpow_tendsto hm).pos_mul_atTop (by positivity) (theta_rpow_tendsto_atTop hq2)
  have hprod := hpre.atTop_mul_pos hEpos hE
  have hfin : Tendsto (fun s => |lamG'' b m s|) (𝓝[<] 1) atTop := by
    refine hprod.congr' ?_
    filter_upwards [Ioo_mem_nhdsLT_one] with s hs
    have hθ : 0 < 1 - s := sub_pos.mpr hs.2
    have hA : 0 < A m s := A_pos hm hs
    rw [lamG''_eq hs, prefactor_eq hm hs, abs_mul,
      abs_of_nonneg (mul_nonneg (Real.rpow_nonneg (div_nonneg hA.le hθ.le) _)
        (Real.rpow_nonneg hθ.le _))]
  obtain ⟨s, h1, h2⟩ := ((hfin.eventually_gt_atTop C).and hC).exists
  linarith

/-- **Corrected Proposition S1 (ii), last sentence.**  For `q_G = b + 2m > 0` (so that `λ_G`
extends continuously to `s = 1`), `λ_G''` is bounded near `s = 1` if and only if `q_G ≥ 2` or
`q_G = 1`.  The SI states "if and only if `q_G ≥ 2`", which is false at `q_G = 1`, the
manuscript's own choice `b_G = 1 - 2m` (see `lamG''_bounded_of_q_eq_one`); on the complement
`q_G ∈ (0, 1) ∪ (1, 2)` the claim is correct (`lamG''_unbounded_of_lt_two`). -/
theorem lamG_curvature_bounded_iff (hm : 0 < m) (hb : -2*m < b) :
    (∃ C, ∀ᶠ s in 𝓝[<] 1, |lamG'' b m s| ≤ C) ↔ (2 ≤ b + 2*m ∨ b + 2*m = 1) := by
  constructor
  · intro h
    by_contra hcon
    push Not at hcon
    exact lamG''_unbounded_of_lt_two hm (by linarith) hcon.2 hcon.1 h
  · rintro (hq | hq)
    · exact lamG''_bounded_of_two_le hm hq
    · exact lamG''_bounded_of_q_eq_one hm hq

end FlowCell.VGM
