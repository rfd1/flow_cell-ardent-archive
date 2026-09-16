import FlowCell.VGM.Raw

/-!
# Monotonicity of the raw van Genuchten–Mualem closures

This file formalizes the monotonicity parts of SI Proposition S1 `prop:admissible-exponents`
(`latex/supplementary_information.tex`, `sec:si-admissibility`) for the raw VGM closures of
`FlowCell.VGM.Raw`:

* **(i), second half.** For `a > -2/m` the liquid mobility
  `λ_L(s) = s^a [1 - (1 - s^{1/m})^m]^2` is strictly increasing on `(0, 1]`
  (`lamL_strictMonoOn_Ioc`), and on `[0, 1]` when `a > 0` (`lamL_strictMonoOn`).  The proof
  follows the SI: the log-derivative is
  `(1/s) [a + 2 s^{1/m} (1 - s^{1/m})^{m-1} / (1 - (1 - s^{1/m})^m)]`
  (`lamL'_eq_logDeriv`), and with `z = 1 - s^{1/m}` the concavity of `z ↦ z^m` gives
  `1 - z^m ≤ m (1 - z) z^{m-1}` (`one_sub_rpow_le`), so the bracket is bounded below by
  `a + 2/m > 0` (`lamL_logDeriv_bracket_ge`, `lamL'_pos`).

* **(iii).** The gas mobility `λ_G(s) = (1 - s)^b (1 - s^{1/m})^{2m}` is nonincreasing on all of
  `[0, 1]` if and only if `b ≥ 0` (`lamG_antitoneOn_iff`).  For `b ≥ 0` both terms of the
  log-derivative `-b/(1 - s) - 2 s^{1/m - 1}/(1 - s^{1/m})` (`lamG'_eq_logDeriv`) are
  nonpositive, the second strictly negative, so `λ_G` is in fact strictly decreasing
  (`lamG'_neg_of_nonneg`, `lamG_strictAntiOn_of_nonneg`).  For `b < 0` the second term vanishes
  as `s → 0⁺` (since `m < 1`) while the first tends to `-b > 0`, so `λ_G' > 0` on a dry-end
  neighborhood (`lamG'_pos_near_zero`) and `λ_G` exceeds its normalization `λ_G(0) = 1` there
  (`exists_lamG_gt_one`).

The concavity inequality is derived from Mathlib's Bernoulli inequality
`rpow_one_add_le_one_add_mul_self` (`(1 + t)^p ≤ 1 + p t` for `t ≥ -1`, `0 ≤ p ≤ 1`) with
`t = 1/z - 1` and `p = m`.
-/

namespace FlowCell.VGM

open Real Set Filter Topology

variable {a b m s z : ℝ}

/-! ### The concavity inequality behind Proposition S1 (i) -/

/-- Concavity of `z ↦ z^m` on `(0, 1)` for `0 < m < 1`, in the form used by the SI proof of
`prop:admissible-exponents` (i): `1 - z^m ≤ m (1 - z) z^{m-1}`.  Proof: Bernoulli's inequality
`(1 + t)^m ≤ 1 + m t` with `t = 1/z - 1 ≥ 0` gives `(1/z)^m ≤ 1 + m (1/z - 1)`; multiply by
`z^m > 0` and use `(1/z)^m z^m = 1`, `z^m (1/z - 1) = z^{m-1} (1 - z)`. -/
theorem one_sub_rpow_le (hm : 0 < m) (hm1 : m < 1) (hz : z ∈ Ioo (0:ℝ) 1) :
    1 - z ^ m ≤ m * (1 - z) * z ^ (m - 1) := by
  obtain ⟨hz0, hz1⟩ := hz
  have hzm : 0 < z ^ m := Real.rpow_pos_of_pos hz0 _
  have hzi : 0 < z⁻¹ := inv_pos.mpr hz0
  have ht : (-1 : ℝ) ≤ z⁻¹ - 1 := by linarith
  have hb := rpow_one_add_le_one_add_mul_self ht hm.le hm1.le
  rw [show (1:ℝ) + (z⁻¹ - 1) = z⁻¹ by ring, Real.inv_rpow hz0.le] at hb
  have key : 1 ≤ z ^ m * (1 + m * (z⁻¹ - 1)) := by
    calc (1:ℝ) = z ^ m * (z ^ m)⁻¹ := (mul_inv_cancel₀ hzm.ne').symm
      _ ≤ z ^ m * (1 + m * (z⁻¹ - 1)) := mul_le_mul_of_nonneg_left hb hzm.le
  have : m * (1 - z) * z ^ (m - 1) = z ^ m * (1 + m * (z⁻¹ - 1)) - z ^ m := by
    rw [Real.rpow_sub_one hz0.ne']
    field_simp
    ring
  rw [this]; linarith

/-! ### Liquid mobility: strict monotonicity (Proposition S1 (i)) -/

/-- The bracket of the log-derivative of `λ_L` (SI, proof of `prop:admissible-exponents` (i))
is bounded below by `a + 2/m` on `(0, 1)`: with `z = 1 - s^{1/m}` (so `1 - z = s^{1/m}`),
`one_sub_rpow_le` gives `2 s^{1/m} z^{m-1} / (1 - z^m) ≥ 2/m`. -/
theorem lamL_logDeriv_bracket_ge (hm : 0 < m) (hm1 : m < 1) (hs : s ∈ Ioo (0:ℝ) 1) :
    a + 2/m ≤ a + 2 * s ^ (1/m) * (1 - s ^ (1/m)) ^ (m - 1) / (1 - (1 - s ^ (1/m)) ^ m) := by
  have hz : 1 - s ^ (1/m) ∈ Ioo (0:ℝ) 1 := ⟨A_pos hm hs, A_lt_one hs⟩
  have hden : 0 < 1 - (1 - s ^ (1/m)) ^ m := den_pos hm hs
  have hkey := one_sub_rpow_le hm hm1 hz
  rw [show (1:ℝ) - (1 - s ^ (1/m)) = s ^ (1/m) by ring] at hkey
  have h2m : 0 < 2/m := by positivity
  have : 2/m ≤ 2 * s ^ (1/m) * (1 - s ^ (1/m)) ^ (m - 1) / (1 - (1 - s ^ (1/m)) ^ m) := by
    rw [le_div_iff₀ hden]
    calc 2/m * (1 - (1 - s ^ (1/m)) ^ m)
        ≤ 2/m * (m * s ^ (1/m) * (1 - s ^ (1/m)) ^ (m - 1)) :=
          mul_le_mul_of_nonneg_left hkey h2m.le
      _ = 2 * s ^ (1/m) * (1 - s ^ (1/m)) ^ (m - 1) := by field_simp
  linarith

/-- `λ_L' > 0` on `(0, 1)` whenever `a > -2/m` (SI `prop:admissible-exponents` (i)): by
`lamL'_eq_logDeriv`, `λ_L' = λ_L · (1/s) · [bracket]` with `λ_L > 0`, `1/s > 0` and
`bracket ≥ a + 2/m > 0`. -/
theorem lamL'_pos (hm : 0 < m) (hm1 : m < 1) (ha : -2/m < a) (hs : s ∈ Ioo (0:ℝ) 1) :
    0 < lamL' a m s := by
  rw [lamL'_eq_logDeriv hm hs]
  have h1 := lamL_pos (a := a) hm hs
  have h2 : 0 < 1/s := by have := hs.1; positivity
  have h3 : 0 < a + 2/m := by
    have : -2/m = -(2/m) := by ring
    linarith
  have h4 := lamL_logDeriv_bracket_ge (a := a) hm hm1 hs
  exact mul_pos (mul_pos h1 h2) (lt_of_lt_of_le h3 h4)

/-- `λ_L` is continuous on `(0, 1]` for every exponent `a` (away from `s = 0` every factor of
the closed form is continuous; the factor `s^a` is the only one that can be singular at `0`). -/
theorem lamL_continuousOn_Ioc (hm : 0 < m) : ContinuousOn (lamL a m) (Ioc 0 1) := by
  unfold lamL
  have h1 : ContinuousOn (fun s : ℝ => s ^ a) (Ioc 0 1) :=
    continuousOn_id.rpow_const (fun x hx => Or.inl hx.1.ne')
  have h2 : Continuous (fun s : ℝ => (1 - (1 - s ^ (1/m)) ^ m) ^ 2) := by
    have := Real.continuous_rpow_const (q := 1/m) (by positivity)
    exact (continuous_const.sub
      ((continuous_const.sub this).rpow_const (fun _ => Or.inr hm.le))).pow 2
  exact h1.mul h2.continuousOn

/-- SI `prop:admissible-exponents` (i), monotonicity: for `a > -2/m`, `λ_L` is strictly
increasing on `(0, 1]` (the paper states `(0, 1)`; the normalization endpoint `λ_L(1) = 1` is
included here since `λ_L` is continuous at `1`). -/
theorem lamL_strictMonoOn_Ioc (hm : 0 < m) (hm1 : m < 1) (ha : -2/m < a) :
    StrictMonoOn (lamL a m) (Ioc 0 1) := by
  refine strictMonoOn_of_deriv_pos (convex_Ioc 0 1) (lamL_continuousOn_Ioc hm) ?_
  intro x hx
  rw [interior_Ioc] at hx
  rw [(lamL_hasDerivAt hm hx).deriv]
  exact lamL'_pos hm hm1 ha hx

/-- For `a > 0` (in particular the Mualem value `a = 1/2`), `λ_L` is strictly increasing on the
whole closed interval `[0, 1]`, from `λ_L(0) = 0` to `λ_L(1) = 1` (SI
`prop:admissible-exponents` (i); `a > 0` implies `a > -2/m`). -/
theorem lamL_strictMonoOn (hm : 0 < m) (hm1 : m < 1) (ha : 0 < a) :
    StrictMonoOn (lamL a m) (Icc 0 1) := by
  refine strictMonoOn_of_deriv_pos (convex_Icc 0 1) (lamL_continuousOn hm ha) ?_
  intro x hx
  rw [interior_Icc] at hx
  rw [(lamL_hasDerivAt hm hx).deriv]
  have ha' : -2/m < a := by
    have : 0 < 2/m := by positivity
    have : -2/m = -(2/m) := by ring
    linarith
  exact lamL'_pos hm hm1 ha' hx

/-! ### Gas mobility: monotonicity for `b ≥ 0` (Proposition S1 (iii), first half) -/

/-- `λ_G' < 0` on `(0, 1)` for `b ≥ 0` (SI `prop:admissible-exponents` (iii)): in the
log-derivative `-b/(1 - s) - 2 s^{1/m - 1}/(1 - s^{1/m})` both terms are nonpositive and the
second is strictly negative, while `λ_G > 0`.  (No upper bound on `m` is needed here.) -/
theorem lamG'_neg_of_nonneg (hm : 0 < m) (hb : 0 ≤ b) (hs : s ∈ Ioo (0:ℝ) 1) :
    lamG' b m s < 0 := by
  rw [lamG'_eq_logDeriv hm hs]
  have hG := lamG_pos (b := b) hm hs
  have hθ : 0 < 1 - s := sub_pos.mpr hs.2
  have hA : 0 < 1 - s ^ (1/m) := A_pos hm hs
  have hp : 0 < s ^ (1/m - 1) := Real.rpow_pos_of_pos hs.1 _
  have h1 : 0 ≤ b / (1 - s) := div_nonneg hb hθ.le
  have h2 : 0 < 2 * s ^ (1/m - 1) / (1 - s ^ (1/m)) := by positivity
  exact mul_neg_of_pos_of_neg hG (by linarith)

/-- SI `prop:admissible-exponents` (iii), "if" direction, strengthened: for `b ≥ 0`, `λ_G` is
strictly decreasing on all of `[0, 1]` (continuity on the closed interval from
`lamG_continuousOn`, since `b + 2m > 0`). -/
theorem lamG_strictAntiOn_of_nonneg (hm : 0 < m) (hm1 : m < 1) (hb : 0 ≤ b) :
    StrictAntiOn (lamG b m) (Icc 0 1) := by
  have hq : 0 < b + 2*m := by linarith
  refine strictAntiOn_of_deriv_neg (convex_Icc 0 1) (lamG_continuousOn hm hm1 hq) ?_
  intro x hx
  rw [interior_Icc] at hx
  rw [(lamG_hasDerivAt hm hx).deriv]
  exact lamG'_neg_of_nonneg hm hb hx

/-! ### Gas mobility: dry-end overshoot for `b < 0` (Proposition S1 (iii), second half) -/

/-- For `b < 0`, `λ_G' > 0` on a dry-end neighborhood `(0, ε)` (SI `prop:admissible-exponents`
(iii)): the log-derivative factor `g(s) = -b/(1 - s) - 2 s^{1/m - 1}/(1 - s^{1/m})` is
continuous at `s = 0` with `g(0) = -b > 0`, because `s^{1/m - 1} → 0` as `s → 0⁺` (the exponent
`1/m - 1` is positive since `m < 1`), so `g > 0` near `0`, and `λ_G' = λ_G · g` with
`λ_G > 0`. -/
theorem lamG'_pos_near_zero (hm : 0 < m) (hm1 : m < 1) (hb : b < 0) :
    ∃ ε > 0, ∀ s ∈ Ioo (0:ℝ) ε, 0 < lamG' b m s := by
  set g : ℝ → ℝ := fun s => -(b / (1 - s)) - 2 * s ^ (1/m - 1) / (1 - s ^ (1/m)) with hg
  have hexp : 0 < 1/m - 1 := by
    have := one_lt_one_div hm hm1
    linarith
  have hcont : ContinuousAt g 0 := by
    have h1 : ContinuousAt (fun s : ℝ => s ^ (1/m - 1)) 0 :=
      Real.continuousAt_rpow_const 0 _ (Or.inr hexp.le)
    have h2 : ContinuousAt (fun s : ℝ => s ^ (1/m)) 0 :=
      Real.continuousAt_rpow_const 0 _ (Or.inr (by positivity))
    have h3 : ContinuousAt (fun s : ℝ => 1 - s ^ (1/m)) 0 := continuousAt_const.sub h2
    have h4 : (1:ℝ) - (0:ℝ) ^ (1/m) ≠ 0 := by
      rw [Real.zero_rpow (by positivity)]; norm_num
    have h5 : ContinuousAt (fun s : ℝ => 1 - s) 0 := continuousAt_const.sub continuousAt_id
    have h6 : (1:ℝ) - 0 ≠ 0 := by norm_num
    exact ((continuousAt_const.div h5 h6).neg).sub ((h1.const_mul 2).div h3 h4)
  have hg0 : g 0 = -b := by
    simp only [hg]
    rw [Real.zero_rpow hexp.ne']
    simp
  have hpos : 0 < g 0 := by rw [hg0]; linarith
  have hev : ∀ᶠ s in 𝓝 0, 0 < g s := hcont.tendsto.eventually_const_lt hpos
  have hev' : ∀ᶠ s in 𝓝[>] 0, 0 < g s ∧ s ∈ Ioo (0:ℝ) 1 :=
    (hev.filter_mono nhdsWithin_le_nhds).and (Ioo_mem_nhdsGT zero_lt_one)
  have hmem : {s : ℝ | 0 < g s ∧ s ∈ Ioo (0:ℝ) 1} ∈ 𝓝[>] 0 := hev'
  obtain ⟨ε, hε, hsub⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp hmem
  refine ⟨ε, hε, fun s hs => ?_⟩
  obtain ⟨hgs, hs1⟩ := hsub hs
  rw [lamG'_eq_logDeriv hm hs1]
  exact mul_pos (lamG_pos hm hs1) hgs

/-- SI `prop:admissible-exponents` (iii), second half: for `b < 0`, `λ_G` exceeds its
normalization `λ_G(0) = 1` on a dry-end neighborhood `(0, ε)`.  On `[0, ε)` (with `ε ≤ 1`) the
derivative is positive (`lamG'_pos_near_zero`) and `λ_G` is continuous (`lamG_continuousOn_Ico`),
so `λ_G` is strictly increasing there and `λ_G(s) > λ_G(0) = 1`. -/
theorem exists_lamG_gt_one (hm : 0 < m) (hm1 : m < 1) (hb : b < 0) :
    ∃ ε > 0, ∀ s ∈ Ioo (0:ℝ) ε, 1 < lamG b m s := by
  obtain ⟨ε, hε, hpos⟩ := lamG'_pos_near_zero hm hm1 hb
  refine ⟨min ε 1, lt_min hε one_pos, fun s hs => ?_⟩
  have hs0 : 0 < s := hs.1
  have hmono : StrictMonoOn (lamG b m) (Ico 0 (min ε 1)) := by
    refine strictMonoOn_of_deriv_pos (convex_Ico 0 _)
      ((lamG_continuousOn_Ico hm).mono ?_) ?_
    · intro x hx; exact ⟨hx.1, lt_of_lt_of_le hx.2 (min_le_right _ _)⟩
    · intro x hx
      rw [interior_Ico] at hx
      have hx1 : x ∈ Ioo (0:ℝ) 1 := ⟨hx.1, lt_of_lt_of_le hx.2 (min_le_right _ _)⟩
      rw [(lamG_hasDerivAt hm hx1).deriv]
      exact hpos x ⟨hx.1, lt_of_lt_of_le hx.2 (min_le_left _ _)⟩
  have := hmono ⟨le_refl 0, lt_min hε one_pos⟩ ⟨hs0.le, hs.2⟩ hs0
  rwa [lamG_zero hm] at this

/-! ### The characterization of Proposition S1 (iii) -/

/-- SI `prop:admissible-exponents` (iii): `λ_G` is nonincreasing on all of `[0, 1]` if and only
if `b ≥ 0`.  "If" is `lamG_strictAntiOn_of_nonneg`; "only if" is by contradiction with
`exists_lamG_gt_one`, since a nonincreasing `λ_G` satisfies `λ_G(s) ≤ λ_G(0) = 1` for all
`s ∈ [0, 1]`.  (The manuscript choice `b_G = 1 - 2m < 0` therefore sacrifices dry-end
monotonicity, which motivates the local `C^2` dry-end cap.) -/
theorem lamG_antitoneOn_iff (hm : 0 < m) (hm1 : m < 1) :
    AntitoneOn (lamG b m) (Icc 0 1) ↔ 0 ≤ b := by
  refine ⟨fun h => not_lt.mp fun hb => ?_, fun hb => ?_⟩
  · obtain ⟨ε, hε, hgt⟩ := exists_lamG_gt_one hm hm1 hb
    have hs0 : 0 < min ε 1 / 2 := by positivity
    have hsε : min ε 1 / 2 < ε := by
      have := min_le_left ε 1
      linarith
    have hs1 : min ε 1 / 2 ≤ 1 := by
      have := min_le_right ε 1
      linarith
    have h1 := hgt _ ⟨hs0, hsε⟩
    have h2 := h ⟨le_refl 0, zero_le_one⟩ ⟨hs0.le, hs1⟩ hs0.le
    rw [lamG_zero hm] at h2
    linarith
  · exact (lamG_strictAntiOn_of_nonneg hm hm1 hb).antitoneOn

end FlowCell.VGM
