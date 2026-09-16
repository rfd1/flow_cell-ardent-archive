import FlowCell.VGM.Raw

/-!
# Wet-end regularization of the van Genuchten–Mualem closures

This file formalizes the `C²` wet-end regularization of the liquid relative mobility `λ_L` and
of the capillary-diffusion factor `D := -λ_L p_c'` described in `submission/manuscript_tipm.tex`
(`sec:closures`, the paragraph "the closure is completed by a `C²` regularization on the wet
end") and in the SI (`latex/supplementary_information.tex`, `sec:si-continuation`), as
implemented in `src/flowcell_1d/van_genuchten_m.py` (`get_coeffs_lml`,
`get_coeffs_negativelmlpcp`).

With the junction `s_ℓ` (`sl` below; the computed model uses `s_ℓ = 0.995`) the regularized
closures keep the raw VGM expressions of `FlowCell.VGM.Raw` on `[0, s_ℓ]` and replace them on
`(s_ℓ, 1]` by polynomials:

* a quartic `ℓ` (`ell`) matching the value and the first two derivatives of `λ_L^VGM` at `s_ℓ`
  and satisfying `ℓ(1) = 1`, `ℓ''(1) = M_1`;
* a cubic `d` (`dcont`) matching the value and the first two derivatives of `D^VGM` at `s_ℓ` and
  satisfying `d''(1) = M_2`.

The Python code solves the corresponding `5×5` and `4×4` linear systems for monomial
coefficients. Here the same polynomials are written in the equivalent *shifted Hermite form*
`t := s - s_ℓ`, `δ := 1 - s_ℓ`,

* `ℓ(s) = v_0 + v_1 t + v_2 t²/2 + k_3 t³ + k_4 t⁴` with
  `k_4 = (M_1 - v_2)/(6δ²) - r/δ⁴`, `k_3 = (2r - (M_1 - v_2) δ²/6)/δ³`,
  `r := 1 - v_0 - v_1 δ - v_2 δ²/2`;
* `d(s) = w_0 + w_1 t + w_2 t²/2 + j_3 t³` with `j_3 = (M_2 - w_2)/(6δ)`,

where `(v_0, v_1, v_2)` and `(w_0, w_1, w_2)` are the junction values of `λ_L^VGM`, `D^VGM` and
their first two derivatives. The matching conditions at `s_ℓ` are then immediate and the two
endpoint conditions are one-line `field_simp; ring` identities (`ell_one`, `ell''_one`,
`dcont''_one`).

The main results are:

* the polynomial pieces have the closed-form derivatives `ell'`, `ell''`, `dcont'`, `dcont''`;
* two-sided gluing lemmas for `HasDerivAt` and `ContinuousAt` of a function defined by
  `if s ≤ c then f₁ s else f₂ s` (`hasDerivAt_piecewise_junction`,
  `continuousAt_piecewise_junction`, and the off-junction versions);
* the glued closures `lamLreg`, `Dreg` are `C²` on `(0, 1)` (`lamLreg_hasDerivAt`,
  `lamLreg'_hasDerivAt`, `lamLreg''_continuousOn`, and the same for `Dreg`), which is the
  manuscript claim "both extended closures are `C²` across the junction";
* `lamLreg 0 = 0`, `lamLreg 1 = 1`, `lamLreg` is continuous on `[0, 1]`, and it is strictly
  increasing on `[0, 1]` and positive on `(0, 1]` given the two numerically certified facts of
  the SI (positivity of `(λ_L^VGM)'` below `s_ℓ` and of `ℓ'` on `[s_ℓ, 1]`, stated as named
  hypotheses `hraw`, `hslope`); `Dreg` is positive on `(0, 1]` given positivity of `d` on
  `[s_ℓ, 1]` (hypothesis `hd`);
* one-sided (in fact two-sided) derivatives at `s = 1`, where the closures coincide with their
  polynomial pieces on the neighbourhood `(s_ℓ, ∞)`;
* the bundles `lamLreg_closure` and `Dreg_closure` collecting the properties needed to assemble
  a closure instance (manuscript `ass:closures`).
-/

namespace FlowCell.VGM

open Real Set Filter Topology

/-! ### Junction data -/

/-- `v_0 := λ_L^VGM(s_ℓ)`: value of the raw liquid mobility at the junction. -/
noncomputable def v0 (a m sl : ℝ) : ℝ := lamL a m sl

/-- `v_1 := (λ_L^VGM)'(s_ℓ)`: slope of the raw liquid mobility at the junction. -/
noncomputable def v1 (a m sl : ℝ) : ℝ := lamL' a m sl

/-- `v_2 := (λ_L^VGM)''(s_ℓ)`: curvature of the raw liquid mobility at the junction (SI
`sec:si-continuation`: `1.204 × 10³` for the baseline parameters). -/
noncomputable def v2 (a m sl : ℝ) : ℝ := lamL'' a m sl

/-- `w_0 := D^VGM(s_ℓ)`: value of the raw capillary-diffusion factor at the junction. -/
noncomputable def w0 (a m R sl : ℝ) : ℝ := D a m R sl

/-- `w_1 := (D^VGM)'(s_ℓ)`. -/
noncomputable def w1 (a m R sl : ℝ) : ℝ := D' a m R sl

/-- `w_2 := (D^VGM)''(s_ℓ)` (SI `sec:si-continuation`: `4.240 × 10⁴` for the baseline
parameters). -/
noncomputable def w2 (a m R sl : ℝ) : ℝ := D'' a m R sl

/-! ### Hermite coefficients -/

/-- Residual `r := 1 - v_0 - v_1 δ - v_2 δ²/2` of the Taylor part of `ℓ` at `s = 1`
(`δ = 1 - s_ℓ`). -/
noncomputable def rres (a m sl : ℝ) : ℝ :=
  1 - v0 a m sl - v1 a m sl * (1 - sl) - v2 a m sl * (1 - sl) ^ 2 / 2

/-- Curvature gap `M_1 - v_2` between the imposed endpoint curvature and the junction
curvature. -/
noncomputable def cgap (a m sl M1 : ℝ) : ℝ := M1 - v2 a m sl

/-- Quartic coefficient `k_4 = (M_1 - v_2)/(6δ²) - r/δ⁴` of `ℓ` in shifted Hermite form. -/
noncomputable def k4 (a m sl M1 : ℝ) : ℝ :=
  cgap a m sl M1 / (6 * (1 - sl) ^ 2) - rres a m sl / (1 - sl) ^ 4

/-- Cubic coefficient `k_3 = (2r - (M_1 - v_2) δ²/6)/δ³` of `ℓ` in shifted Hermite form. -/
noncomputable def k3 (a m sl M1 : ℝ) : ℝ :=
  (2 * rres a m sl - cgap a m sl M1 * (1 - sl) ^ 2 / 6) / (1 - sl) ^ 3

/-- Cubic coefficient `j_3 = (M_2 - w_2)/(6δ)` of `d` in shifted Hermite form. -/
noncomputable def j3 (a m R sl M2 : ℝ) : ℝ := (M2 - w2 a m R sl) / (6 * (1 - sl))

/-! ### Polynomial extensions -/

/-- The quartic wet-end extension `ℓ(s) = v_0 + v_1 t + v_2 t²/2 + k_3 t³ + k_4 t⁴`,
`t = s - s_ℓ`, of `λ_L^VGM` (manuscript `sec:closures`; SI `sec:si-continuation`; Python
`get_coeffs_lml`). -/
noncomputable def ell (a m sl M1 : ℝ) (s : ℝ) : ℝ :=
  v0 a m sl + v1 a m sl * (s - sl) + v2 a m sl * (s - sl) ^ 2 / 2
    + k3 a m sl M1 * (s - sl) ^ 3 + k4 a m sl M1 * (s - sl) ^ 4

/-- Closed-form `ℓ'`. -/
noncomputable def ell' (a m sl M1 : ℝ) (s : ℝ) : ℝ :=
  v1 a m sl + v2 a m sl * (s - sl) + 3 * k3 a m sl M1 * (s - sl) ^ 2
    + 4 * k4 a m sl M1 * (s - sl) ^ 3

/-- Closed-form `ℓ''`. -/
noncomputable def ell'' (a m sl M1 : ℝ) (s : ℝ) : ℝ :=
  v2 a m sl + 6 * k3 a m sl M1 * (s - sl) + 12 * k4 a m sl M1 * (s - sl) ^ 2

/-- The cubic wet-end extension `d(s) = w_0 + w_1 t + w_2 t²/2 + j_3 t³`, `t = s - s_ℓ`, of
`D^VGM` (manuscript `sec:closures`; SI `sec:si-continuation`; Python
`get_coeffs_negativelmlpcp`). -/
noncomputable def dcont (a m R sl M2 : ℝ) (s : ℝ) : ℝ :=
  w0 a m R sl + w1 a m R sl * (s - sl) + w2 a m R sl * (s - sl) ^ 2 / 2
    + j3 a m R sl M2 * (s - sl) ^ 3

/-- Closed-form `d'`. -/
noncomputable def dcont' (a m R sl M2 : ℝ) (s : ℝ) : ℝ :=
  w1 a m R sl + w2 a m R sl * (s - sl) + 3 * j3 a m R sl M2 * (s - sl) ^ 2

/-- Closed-form `d''`. -/
noncomputable def dcont'' (a m R sl M2 : ℝ) (s : ℝ) : ℝ :=
  w2 a m R sl + 6 * j3 a m R sl M2 * (s - sl)

/-! ### Glued closures -/

/-- The regularized liquid mobility of the computed model: raw VGM below `s_ℓ`, quartic
extension above (manuscript `sec:closures`; Python `lm_l`). -/
noncomputable def lamLreg (a m sl M1 : ℝ) (s : ℝ) : ℝ :=
  if s ≤ sl then lamL a m s else ell a m sl M1 s

/-- Closed-form derivative of `lamLreg` (glued from `lamL'` and `ell'`). -/
noncomputable def lamLreg' (a m sl M1 : ℝ) (s : ℝ) : ℝ :=
  if s ≤ sl then lamL' a m s else ell' a m sl M1 s

/-- Closed-form second derivative of `lamLreg` (glued from `lamL''` and `ell''`). -/
noncomputable def lamLreg'' (a m sl M1 : ℝ) (s : ℝ) : ℝ :=
  if s ≤ sl then lamL'' a m s else ell'' a m sl M1 s

/-- The regularized capillary-diffusion factor of the computed model: raw `D = -λ_L p_c'` below
`s_ℓ`, cubic extension above (manuscript `sec:closures`; Python `negative_lml_pcp`). -/
noncomputable def Dreg (a m R sl M2 : ℝ) (s : ℝ) : ℝ :=
  if s ≤ sl then D a m R s else dcont a m R sl M2 s

/-- Closed-form derivative of `Dreg` (glued from `D'` and `dcont'`). -/
noncomputable def Dreg' (a m R sl M2 : ℝ) (s : ℝ) : ℝ :=
  if s ≤ sl then D' a m R s else dcont' a m R sl M2 s

/-- Closed-form second derivative of `Dreg` (glued from `D''` and `dcont''`). -/
noncomputable def Dreg'' (a m R sl M2 : ℝ) (s : ℝ) : ℝ :=
  if s ≤ sl then D'' a m R s else dcont'' a m R sl M2 s

variable {a m R sl M1 M2 s : ℝ}

/-! ### Matching identities at the junction and at `s = 1` -/

/-- `ℓ(s_ℓ) = v_0 = λ_L^VGM(s_ℓ)` (value matching, Python `get_coeffs_lml` row 1). -/
theorem ell_sl : ell a m sl M1 sl = v0 a m sl := by simp [ell]

/-- `ℓ'(s_ℓ) = v_1 = (λ_L^VGM)'(s_ℓ)` (slope matching, Python `get_coeffs_lml` row 2). -/
theorem ell'_sl : ell' a m sl M1 sl = v1 a m sl := by simp [ell']

/-- `ℓ''(s_ℓ) = v_2 = (λ_L^VGM)''(s_ℓ)` (curvature matching, Python `get_coeffs_lml` row 3). -/
theorem ell''_sl : ell'' a m sl M1 sl = v2 a m sl := by simp [ell'']

/-- `ℓ(1) = 1` (normalization at full saturation, Python `get_coeffs_lml` row 5). -/
theorem ell_one (hδ : sl ≠ 1) : ell a m sl M1 1 = 1 := by
  have h : (1 - sl) ≠ 0 := sub_ne_zero.mpr hδ.symm
  unfold ell k3 k4 rres cgap
  field_simp
  ring

/-- `ℓ''(1) = M_1` (imposed endpoint curvature, Python `get_coeffs_lml` row 4). -/
theorem ell''_one (hδ : sl ≠ 1) : ell'' a m sl M1 1 = M1 := by
  have h : (1 - sl) ≠ 0 := sub_ne_zero.mpr hδ.symm
  unfold ell'' k3 k4 rres cgap
  field_simp
  ring

/-- `d(s_ℓ) = w_0 = D^VGM(s_ℓ)` (Python `get_coeffs_negativelmlpcp` row 1). -/
theorem dcont_sl : dcont a m R sl M2 sl = w0 a m R sl := by simp [dcont]

/-- `d'(s_ℓ) = w_1 = (D^VGM)'(s_ℓ)` (Python `get_coeffs_negativelmlpcp` row 2). -/
theorem dcont'_sl : dcont' a m R sl M2 sl = w1 a m R sl := by simp [dcont']

/-- `d''(s_ℓ) = w_2 = (D^VGM)''(s_ℓ)` (Python `get_coeffs_negativelmlpcp` row 3). -/
theorem dcont''_sl : dcont'' a m R sl M2 sl = w2 a m R sl := by simp [dcont'']

/-- `d''(1) = M_2` (imposed endpoint curvature, Python `get_coeffs_negativelmlpcp` row 4; the
row imposes the *second* derivative, as the class docstring says). -/
theorem dcont''_one (hδ : sl ≠ 1) : dcont'' a m R sl M2 1 = M2 := by
  have h : (1 - sl) ≠ 0 := sub_ne_zero.mpr hδ.symm
  unfold dcont'' j3
  field_simp
  ring

/-! ### Derivatives and continuity of the polynomial pieces -/

/-- `ℓ` is differentiable everywhere with derivative `ell'`. -/
theorem hasDerivAt_ell : HasDerivAt (ell a m sl M1) (ell' a m sl M1 s) s := by
  have ht : HasDerivAt (fun x : ℝ => x - sl) 1 s := (hasDerivAt_id s).sub_const sl
  have h := ((((hasDerivAt_const s (v0 a m sl)).add (ht.const_mul (v1 a m sl))).add
    (((ht.fun_pow 2).const_mul (v2 a m sl)).div_const 2)).add
    ((ht.fun_pow 3).const_mul (k3 a m sl M1))).add ((ht.fun_pow 4).const_mul (k4 a m sl M1))
  refine h.congr_deriv ?_
  simp only [ell', Nat.cast_ofNat, Nat.reduceSub, pow_one]
  ring

/-- `ℓ'` is differentiable everywhere with derivative `ell''`. -/
theorem hasDerivAt_ell' : HasDerivAt (ell' a m sl M1) (ell'' a m sl M1 s) s := by
  have ht : HasDerivAt (fun x : ℝ => x - sl) 1 s := (hasDerivAt_id s).sub_const sl
  have h := (((hasDerivAt_const s (v1 a m sl)).add (ht.const_mul (v2 a m sl))).add
    ((ht.fun_pow 2).const_mul (3 * k3 a m sl M1))).add
    ((ht.fun_pow 3).const_mul (4 * k4 a m sl M1))
  refine h.congr_deriv ?_
  simp only [ell'', Nat.cast_ofNat, Nat.reduceSub, pow_one]
  ring

/-- `d` is differentiable everywhere with derivative `dcont'`. -/
theorem hasDerivAt_dcont : HasDerivAt (dcont a m R sl M2) (dcont' a m R sl M2 s) s := by
  have ht : HasDerivAt (fun x : ℝ => x - sl) 1 s := (hasDerivAt_id s).sub_const sl
  have h := (((hasDerivAt_const s (w0 a m R sl)).add (ht.const_mul (w1 a m R sl))).add
    (((ht.fun_pow 2).const_mul (w2 a m R sl)).div_const 2)).add
    ((ht.fun_pow 3).const_mul (j3 a m R sl M2))
  refine h.congr_deriv ?_
  simp only [dcont', Nat.cast_ofNat, Nat.reduceSub, pow_one]
  ring

/-- `d'` is differentiable everywhere with derivative `dcont''`. -/
theorem hasDerivAt_dcont' : HasDerivAt (dcont' a m R sl M2) (dcont'' a m R sl M2 s) s := by
  have ht : HasDerivAt (fun x : ℝ => x - sl) 1 s := (hasDerivAt_id s).sub_const sl
  have h := ((hasDerivAt_const s (w1 a m R sl)).add (ht.const_mul (w2 a m R sl))).add
    ((ht.fun_pow 2).const_mul (3 * j3 a m R sl M2))
  refine h.congr_deriv ?_
  simp only [dcont'', Nat.cast_ofNat, Nat.reduceSub, pow_one]
  ring

/-- `ℓ` is continuous (a polynomial). -/
theorem ell_continuous : Continuous (ell a m sl M1) := by unfold ell; fun_prop

/-- `ℓ'` is continuous (a polynomial). -/
theorem ell'_continuous : Continuous (ell' a m sl M1) := by unfold ell'; fun_prop

/-- `ℓ''` is continuous (a polynomial). -/
theorem ell''_continuous : Continuous (ell'' a m sl M1) := by unfold ell''; fun_prop

/-- `d` is continuous (a polynomial). -/
theorem dcont_continuous : Continuous (dcont a m R sl M2) := by unfold dcont; fun_prop

/-- `d'` is continuous (a polynomial). -/
theorem dcont'_continuous : Continuous (dcont' a m R sl M2) := by unfold dcont'; fun_prop

/-- `d''` is continuous (a polynomial). -/
theorem dcont''_continuous : Continuous (dcont'' a m R sl M2) := by unfold dcont''; fun_prop

/-! ### Gluing lemmas for `if s ≤ c then f₁ s else f₂ s` -/

/-- Two-sided gluing of derivatives at the junction: if `f₁` and `f₂` are differentiable at `c`
with equal values and equal derivatives there, the function `if y ≤ c then f₁ y else f₂ y` is
differentiable at `c` (left derivative from `f₁` on `Iic c`, right derivative from `f₂` on
`Ici c`, then `Iic c ∪ Ici c = univ`). -/
theorem hasDerivAt_piecewise_junction {f₁ f₂ : ℝ → ℝ} {f₁' f₂' : ℝ} {c : ℝ}
    (h₁ : HasDerivAt f₁ f₁' c) (h₂ : HasDerivAt f₂ f₂' c) (hv : f₁ c = f₂ c) (hd : f₁' = f₂') :
    HasDerivAt (fun y => if y ≤ c then f₁ y else f₂ y) f₁' c := by
  have hl : HasDerivWithinAt (fun y => if y ≤ c then f₁ y else f₂ y) f₁' (Iic c) c := by
    refine h₁.hasDerivWithinAt.congr ?_ ?_
    · intro y hy
      have : y ≤ c := hy
      simp [this]
    · simp
  have hr : HasDerivWithinAt (fun y => if y ≤ c then f₁ y else f₂ y) f₁' (Ici c) c := by
    rw [hd]
    refine h₂.hasDerivWithinAt.congr ?_ ?_
    · intro y hy
      have hy' : c ≤ y := hy
      rcases eq_or_lt_of_le hy' with h | h
      · rw [← h]; simp [hv]
      · simp [not_le.mpr h]
    · simp [hv]
  have := hl.union hr
  rwa [Iic_union_Ici, hasDerivWithinAt_univ] at this

/-- Below the junction, `if y ≤ c then f₁ y else f₂ y` has the derivative of `f₁`. -/
theorem hasDerivAt_piecewise_of_lt {f₁ f₂ : ℝ → ℝ} {f₁' : ℝ} {c x : ℝ} (hx : x < c)
    (h₁ : HasDerivAt f₁ f₁' x) :
    HasDerivAt (fun y => if y ≤ c then f₁ y else f₂ y) f₁' x := by
  refine h₁.congr_of_eventuallyEq ?_
  filter_upwards [Iio_mem_nhds hx] with y hy
  have hy' : y < c := hy
  simp [hy'.le]

/-- Above the junction, `if y ≤ c then f₁ y else f₂ y` has the derivative of `f₂`. -/
theorem hasDerivAt_piecewise_of_gt {f₁ f₂ : ℝ → ℝ} {f₂' : ℝ} {c x : ℝ} (hx : c < x)
    (h₂ : HasDerivAt f₂ f₂' x) :
    HasDerivAt (fun y => if y ≤ c then f₁ y else f₂ y) f₂' x := by
  refine h₂.congr_of_eventuallyEq ?_
  filter_upwards [Ioi_mem_nhds hx] with y hy
  have hy' : c < y := hy
  simp [not_le.mpr hy']

/-- Two-sided gluing of continuity at the junction: if `f₁` and `f₂` are continuous at `c` with
equal values there, `if y ≤ c then f₁ y else f₂ y` is continuous at `c`. -/
theorem continuousAt_piecewise_junction {f₁ f₂ : ℝ → ℝ} {c : ℝ}
    (h₁ : ContinuousAt f₁ c) (h₂ : ContinuousAt f₂ c) (hv : f₁ c = f₂ c) :
    ContinuousAt (fun y => if y ≤ c then f₁ y else f₂ y) c := by
  rw [continuousAt_iff_continuous_left_right]
  constructor
  · refine h₁.continuousWithinAt.congr ?_ ?_
    · intro y hy
      have : y ≤ c := hy
      simp [this]
    · simp
  · refine h₂.continuousWithinAt.congr ?_ ?_
    · intro y hy
      have hy' : c ≤ y := hy
      rcases eq_or_lt_of_le hy' with h | h
      · rw [← h]; simp [hv]
      · simp [not_le.mpr h]
    · simp [hv]

/-- Below the junction, `if y ≤ c then f₁ y else f₂ y` is continuous where `f₁` is. -/
theorem continuousAt_piecewise_of_lt {f₁ f₂ : ℝ → ℝ} {c x : ℝ} (hx : x < c)
    (h₁ : ContinuousAt f₁ x) :
    ContinuousAt (fun y => if y ≤ c then f₁ y else f₂ y) x := by
  refine h₁.congr_of_eventuallyEq ?_
  filter_upwards [Iio_mem_nhds hx] with y hy
  have hy' : y < c := hy
  simp [hy'.le]

/-- Above the junction, `if y ≤ c then f₁ y else f₂ y` is continuous where `f₂` is. -/
theorem continuousAt_piecewise_of_gt {f₁ f₂ : ℝ → ℝ} {c x : ℝ} (hx : c < x)
    (h₂ : ContinuousAt f₂ x) :
    ContinuousAt (fun y => if y ≤ c then f₁ y else f₂ y) x := by
  refine h₂.congr_of_eventuallyEq ?_
  filter_upwards [Ioi_mem_nhds hx] with y hy
  have hy' : c < y := hy
  simp [not_le.mpr hy']

/-! ### Continuity of the raw second derivatives on `(0, 1)` -/

/-- `(λ_L^VGM)''` is continuous at every `s ∈ (0, 1)` (every real power in the closed form has a
positive base there). -/
theorem lamL''_continuousAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    ContinuousAt (lamL'' a m) s := by
  have hs0 := hs.1
  have hA : 0 < 1 - s ^ (1/m) := A_pos hm hs
  unfold lamL''
  fun_prop (disch := first | exact Or.inl hs0.ne' | exact Or.inl hA.ne')

/-- `(p_c^VGM)'''` is continuous at every `s ∈ (0, 1)` (positive bases, nonvanishing
denominator). -/
theorem pc'''_continuousAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    ContinuousAt (pc''' R m) s := by
  have hs0 := hs.1
  have hA : 0 < 1 - s ^ (1/m) := A_pos hm hs
  have hAm : 0 < (1 - s ^ (1/m)) ^ (m + 2) := Real.rpow_pos_of_pos hA _
  have hsp : 0 < s ^ (2 + 1/m) := Real.rpow_pos_of_pos hs0 _
  unfold pc'''
  fun_prop (disch := first | positivity | exact Or.inl hs0.ne' | exact Or.inl hA.ne')

/-- `(D^VGM)''` is continuous at every `s ∈ (0, 1)`: the factors `λ_L`, `λ_L'`, `p_c'`, `p_c''`
are continuous because they are differentiable there, `λ_L''` and `p_c'''` by their closed
forms. -/
theorem D''_continuousAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    ContinuousAt (D'' a m R) s := by
  have h0 := (lamL_hasDerivAt (a := a) hm hs).continuousAt
  have h1 := (lamL'_hasDerivAt (a := a) hm hs).continuousAt
  have h2 := lamL''_continuousAt (a := a) hm hs
  have p1 := (pc'_hasDerivAt (R := R) hm hs).continuousAt
  have p2 := (pc''_hasDerivAt (R := R) hm hs).continuousAt
  have p3 := pc'''_continuousAt (R := R) hm hs
  unfold D''
  exact ((((h1.mul p2).add (h2.mul p1)).add (h1.mul p2)).add (h0.mul p3)).neg

/-! ### `C²` gluing on `(0, 1)` -/

/-- Values of the glued liquid mobility below the junction. -/
theorem lamLreg_of_le (h : s ≤ sl) : lamLreg a m sl M1 s = lamL a m s := ite_eq_left h

/-- Values of the glued liquid mobility above the junction. -/
theorem lamLreg_of_gt (h : sl < s) : lamLreg a m sl M1 s = ell a m sl M1 s :=
  ite_eq_right (not_le.mpr h)

/-- Values of the glued diffusion factor below the junction. -/
theorem Dreg_of_le (h : s ≤ sl) : Dreg a m R sl M2 s = D a m R s := ite_eq_left h

/-- Values of the glued diffusion factor above the junction. -/
theorem Dreg_of_gt (h : sl < s) : Dreg a m R sl M2 s = dcont a m R sl M2 s :=
  ite_eq_right (not_le.mpr h)

/-- The regularized liquid mobility is differentiable on `(0, 1)` with derivative `lamLreg'`;
at the junction the raw and polynomial derivatives agree (`v_1`), which is the `C¹` half of the
manuscript claim "`C²` across the junction". -/
theorem lamLreg_hasDerivAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (lamLreg a m sl M1) (lamLreg' a m sl M1 s) s := by
  unfold lamLreg lamLreg'
  rcases lt_trichotomy s sl with h | h | h
  · rw [ite_eq_left h.le]
    exact hasDerivAt_piecewise_of_lt h (lamL_hasDerivAt hm hs)
  · rw [h] at hs ⊢
    rw [ite_eq_left le_rfl]
    exact hasDerivAt_piecewise_junction (lamL_hasDerivAt hm hs) hasDerivAt_ell ell_sl.symm
      ell'_sl.symm
  · rw [ite_eq_right (not_le.mpr h)]
    exact hasDerivAt_piecewise_of_gt h hasDerivAt_ell

/-- `lamLreg'` is differentiable on `(0, 1)` with derivative `lamLreg''`; at the junction the raw
and polynomial second derivatives agree (`v_2`). -/
theorem lamLreg'_hasDerivAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (lamLreg' a m sl M1) (lamLreg'' a m sl M1 s) s := by
  unfold lamLreg' lamLreg''
  rcases lt_trichotomy s sl with h | h | h
  · rw [ite_eq_left h.le]
    exact hasDerivAt_piecewise_of_lt h (lamL'_hasDerivAt hm hs)
  · rw [h] at hs ⊢
    rw [ite_eq_left le_rfl]
    exact hasDerivAt_piecewise_junction (lamL'_hasDerivAt hm hs) hasDerivAt_ell' ell'_sl.symm
      ell''_sl.symm
  · rw [ite_eq_right (not_le.mpr h)]
    exact hasDerivAt_piecewise_of_gt h hasDerivAt_ell'

/-- `lamLreg''` is continuous on `(0, 1)`: together with the two derivative lemmas this is
`λ_L ∈ C²(0, 1)` (manuscript `sec:closures`). -/
theorem lamLreg''_continuousOn (hm : 0 < m) :
    ContinuousOn (lamLreg'' a m sl M1) (Ioo 0 1) := by
  intro s hs
  apply ContinuousAt.continuousWithinAt
  unfold lamLreg''
  rcases lt_trichotomy s sl with h | h | h
  · exact continuousAt_piecewise_of_lt h (lamL''_continuousAt hm hs)
  · rw [h] at hs ⊢
    exact continuousAt_piecewise_junction (lamL''_continuousAt hm hs)
      ell''_continuous.continuousAt ell''_sl.symm
  · exact continuousAt_piecewise_of_gt h ell''_continuous.continuousAt

/-- The regularized diffusion factor is differentiable on `(0, 1)` with derivative `Dreg'`; at
the junction the raw and polynomial derivatives agree (`w_1`). -/
theorem Dreg_hasDerivAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (Dreg a m R sl M2) (Dreg' a m R sl M2 s) s := by
  unfold Dreg Dreg'
  rcases lt_trichotomy s sl with h | h | h
  · rw [ite_eq_left h.le]
    exact hasDerivAt_piecewise_of_lt h (D_hasDerivAt hm hs)
  · rw [h] at hs ⊢
    rw [ite_eq_left le_rfl]
    exact hasDerivAt_piecewise_junction (D_hasDerivAt hm hs) hasDerivAt_dcont dcont_sl.symm
      dcont'_sl.symm
  · rw [ite_eq_right (not_le.mpr h)]
    exact hasDerivAt_piecewise_of_gt h hasDerivAt_dcont

/-- `Dreg'` is differentiable on `(0, 1)` with derivative `Dreg''`; at the junction the raw and
polynomial second derivatives agree (`w_2`). -/
theorem Dreg'_hasDerivAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (Dreg' a m R sl M2) (Dreg'' a m R sl M2 s) s := by
  unfold Dreg' Dreg''
  rcases lt_trichotomy s sl with h | h | h
  · rw [ite_eq_left h.le]
    exact hasDerivAt_piecewise_of_lt h (D'_hasDerivAt hm hs)
  · rw [h] at hs ⊢
    rw [ite_eq_left le_rfl]
    exact hasDerivAt_piecewise_junction (D'_hasDerivAt hm hs) hasDerivAt_dcont' dcont'_sl.symm
      dcont''_sl.symm
  · rw [ite_eq_right (not_le.mpr h)]
    exact hasDerivAt_piecewise_of_gt h hasDerivAt_dcont'

/-- `Dreg''` is continuous on `(0, 1)`: together with the two derivative lemmas this is
`D ∈ C²(0, 1)` (manuscript `sec:closures`). -/
theorem Dreg''_continuousOn (hm : 0 < m) :
    ContinuousOn (Dreg'' a m R sl M2) (Ioo 0 1) := by
  intro s hs
  apply ContinuousAt.continuousWithinAt
  unfold Dreg''
  rcases lt_trichotomy s sl with h | h | h
  · exact continuousAt_piecewise_of_lt h (D''_continuousAt hm hs)
  · rw [h] at hs ⊢
    exact continuousAt_piecewise_junction (D''_continuousAt hm hs)
      dcont''_continuous.continuousAt dcont''_sl.symm
  · exact continuousAt_piecewise_of_gt h dcont''_continuous.continuousAt

/-! ### Above the junction and at `s = 1`

On `(s_ℓ, ∞)` the glued closures coincide with their polynomial pieces, so they are
differentiable there with no restriction to `(0, 1)`; in particular the derivatives at `s = 1`
(one-sided from the point of view of `[0, 1]`) are the two-sided derivatives of the
polynomials. -/

/-- Above the junction, `lamLreg` has the derivative `ℓ'` (for every real `s > s_ℓ`). -/
theorem lamLreg_hasDerivAt_of_gt (h : sl < s) :
    HasDerivAt (lamLreg a m sl M1) (ell' a m sl M1 s) s := by
  unfold lamLreg
  exact hasDerivAt_piecewise_of_gt h hasDerivAt_ell

/-- Above the junction, `lamLreg'` has the derivative `ℓ''` (for every real `s > s_ℓ`). -/
theorem lamLreg'_hasDerivAt_of_gt (h : sl < s) :
    HasDerivAt (lamLreg' a m sl M1) (ell'' a m sl M1 s) s := by
  unfold lamLreg'
  exact hasDerivAt_piecewise_of_gt h hasDerivAt_ell'

/-- Above the junction, `Dreg` has the derivative `d'` (for every real `s > s_ℓ`). -/
theorem Dreg_hasDerivAt_of_gt (h : sl < s) :
    HasDerivAt (Dreg a m R sl M2) (dcont' a m R sl M2 s) s := by
  unfold Dreg
  exact hasDerivAt_piecewise_of_gt h hasDerivAt_dcont

/-- Above the junction, `Dreg'` has the derivative `d''` (for every real `s > s_ℓ`). -/
theorem Dreg'_hasDerivAt_of_gt (h : sl < s) :
    HasDerivAt (Dreg' a m R sl M2) (dcont'' a m R sl M2 s) s := by
  unfold Dreg'
  exact hasDerivAt_piecewise_of_gt h hasDerivAt_dcont'

/-- Derivative of `lamLreg` at full saturation: `ℓ'(1)`. -/
theorem lamLreg_hasDerivAt_one (hsl1 : sl < 1) :
    HasDerivAt (lamLreg a m sl M1) (ell' a m sl M1 1) 1 :=
  lamLreg_hasDerivAt_of_gt hsl1

/-- Second derivative of `lamLreg` at full saturation: `ℓ''(1) = M_1` (see `ell''_one`). -/
theorem lamLreg'_hasDerivAt_one (hsl1 : sl < 1) :
    HasDerivAt (lamLreg' a m sl M1) (ell'' a m sl M1 1) 1 :=
  lamLreg'_hasDerivAt_of_gt hsl1

/-- Derivative of `Dreg` at full saturation: `d'(1)`. -/
theorem Dreg_hasDerivAt_one (hsl1 : sl < 1) :
    HasDerivAt (Dreg a m R sl M2) (dcont' a m R sl M2 1) 1 :=
  Dreg_hasDerivAt_of_gt hsl1

/-- Second derivative of `Dreg` at full saturation: `d''(1) = M_2` (see `dcont''_one`). -/
theorem Dreg'_hasDerivAt_one (hsl1 : sl < 1) :
    HasDerivAt (Dreg' a m R sl M2) (dcont'' a m R sl M2 1) 1 :=
  Dreg'_hasDerivAt_of_gt hsl1

/-! ### Endpoint values and continuity on the closed interval -/

/-- `λ_L(1) = 1` for the regularized closure (from `ell_one`; manuscript `sec:closures`). -/
theorem lamLreg_one (hsl1 : sl < 1) : lamLreg a m sl M1 1 = 1 := by
  rw [lamLreg_of_gt hsl1]
  exact ell_one hsl1.ne

/-- `λ_L(0) = 0` for the regularized closure (raw branch, `lamL_zero`). -/
theorem lamLreg_zero (hsl : 0 < sl) (ha : 0 < a) : lamLreg a m sl M1 0 = 0 := by
  rw [lamLreg_of_le hsl.le]
  exact lamL_zero ha

/-- The regularized liquid mobility is continuous on all of `ℝ` for `a ≥ 0`, `m > 0`: the raw
branch is continuous everywhere (`lamL_continuous`), the quartic is a polynomial, and they agree
at the junction. -/
theorem lamLreg_continuous (hm : 0 < m) (ha : 0 ≤ a) : Continuous (lamLreg a m sl M1) := by
  rw [continuous_iff_continuousAt]
  intro s
  unfold lamLreg
  rcases lt_trichotomy s sl with h | h | h
  · exact continuousAt_piecewise_of_lt h (lamL_continuous hm ha).continuousAt
  · rw [h]
    exact continuousAt_piecewise_junction (lamL_continuous hm ha).continuousAt
      ell_continuous.continuousAt ell_sl.symm
  · exact continuousAt_piecewise_of_gt h ell_continuous.continuousAt

/-- The regularized liquid mobility is continuous on `[0, 1]` (closure requirement of manuscript
`ass:closures`). -/
theorem lamLreg_continuousOn (hm : 0 < m) (ha : 0 < a) :
    ContinuousOn (lamLreg a m sl M1) (Icc 0 1) :=
  (lamLreg_continuous hm ha.le).continuousOn

/-- `lamLreg'` is continuous on `(0, 1]` (differentiable on `(0, 1)`, polynomial near `1`). -/
theorem lamLreg'_continuousOn_Ioc (hm : 0 < m) (hsl1 : sl < 1) :
    ContinuousOn (lamLreg' a m sl M1) (Ioc 0 1) := by
  intro s hs
  apply ContinuousAt.continuousWithinAt
  rcases eq_or_lt_of_le hs.2 with h | h
  · rw [h]; exact (lamLreg'_hasDerivAt_one hsl1).continuousAt
  · exact (lamLreg'_hasDerivAt hm ⟨hs.1, h⟩).continuousAt

/-- `Dreg` is continuous on `(0, 1]` (differentiable on `(0, 1)`, polynomial near `1`): the
manuscript's "`D` stays finite up to `s = 1`". -/
theorem Dreg_continuousOn_Ioc (hm : 0 < m) (hsl1 : sl < 1) :
    ContinuousOn (Dreg a m R sl M2) (Ioc 0 1) := by
  intro s hs
  apply ContinuousAt.continuousWithinAt
  rcases eq_or_lt_of_le hs.2 with h | h
  · rw [h]; exact (Dreg_hasDerivAt_one hsl1).continuousAt
  · exact (Dreg_hasDerivAt hm ⟨hs.1, h⟩).continuousAt

/-- `Dreg'` is continuous on `(0, 1]` (differentiable on `(0, 1)`, polynomial near `1`). -/
theorem Dreg'_continuousOn_Ioc (hm : 0 < m) (hsl1 : sl < 1) :
    ContinuousOn (Dreg' a m R sl M2) (Ioc 0 1) := by
  intro s hs
  apply ContinuousAt.continuousWithinAt
  rcases eq_or_lt_of_le hs.2 with h | h
  · rw [h]; exact (Dreg'_hasDerivAt_one hsl1).continuousAt
  · exact (Dreg'_hasDerivAt hm ⟨hs.1, h⟩).continuousAt

/-! ### Monotonicity and positivity

The SI (`sec:si-continuation`) certifies numerically that `(λ_L^VGM)' > 0` below `s_ℓ` and that
`ℓ' > 13` on `[s_ℓ, 1]` for the imposed curvatures, and that `d > 0` on `[s_ℓ, 1]`. These facts
enter as the named hypotheses `hraw`, `hslope`, `hd`; everything else is proved. -/

/-- The regularized liquid mobility is strictly increasing on `[0, 1]` (manuscript
`sec:closures`: "the resulting `λ_L ∈ C²(0,1)` is strictly increasing"), given positivity of
the raw slope below the junction and of the quartic slope on `[s_ℓ, 1]`. At the junction the
glued derivative is `v_1 = ℓ'(s_ℓ) > 0` by `hslope`. -/
theorem lamLreg_strictMonoOn (hm : 0 < m) (ha : 0 < a) (hsl1 : sl < 1)
    (hraw : ∀ s ∈ Ioo (0:ℝ) sl, 0 < lamL' a m s)
    (hslope : ∀ s ∈ Icc sl 1, 0 < ell' a m sl M1 s) :
    StrictMonoOn (lamLreg a m sl M1) (Icc 0 1) := by
  refine strictMonoOn_of_deriv_pos (convex_Icc 0 1) (lamLreg_continuousOn hm ha) ?_
  intro x hx
  rw [interior_Icc] at hx
  rw [(lamLreg_hasDerivAt hm hx).deriv]
  unfold lamLreg'
  split_ifs with h
  · rcases eq_or_lt_of_le h with h' | h'
    · rw [h']
      have := hslope sl ⟨le_rfl, hsl1.le⟩
      rw [ell'_sl] at this
      exact this
    · exact hraw x ⟨hx.1, h'⟩
  · exact hslope x ⟨(not_le.mp h).le, hx.2.le⟩

/-- The regularized liquid mobility is positive on `(0, 1]` (strict monotonicity from
`λ_L(0) = 0`). -/
theorem lamLreg_pos (hm : 0 < m) (ha : 0 < a) (hsl : 0 < sl) (hsl1 : sl < 1)
    (hraw : ∀ s ∈ Ioo (0:ℝ) sl, 0 < lamL' a m s)
    (hslope : ∀ s ∈ Icc sl 1, 0 < ell' a m sl M1 s) :
    ∀ s ∈ Ioc (0:ℝ) 1, 0 < lamLreg a m sl M1 s := by
  intro s hs
  have hmono := lamLreg_strictMonoOn hm ha hsl1 hraw hslope
  have := hmono ⟨le_rfl, zero_le_one⟩ ⟨hs.1.le, hs.2⟩ hs.1
  rwa [lamLreg_zero hsl ha] at this

/-- The regularized liquid mobility is at most `1` on `[0, 1]` (monotonicity and
`λ_L(1) = 1`). -/
theorem lamLreg_le_one (hm : 0 < m) (ha : 0 < a) (hsl1 : sl < 1)
    (hraw : ∀ s ∈ Ioo (0:ℝ) sl, 0 < lamL' a m s)
    (hslope : ∀ s ∈ Icc sl 1, 0 < ell' a m sl M1 s) :
    ∀ s ∈ Icc (0:ℝ) 1, lamLreg a m sl M1 s ≤ 1 := by
  intro s hs
  have hmono := lamLreg_strictMonoOn hm ha hsl1 hraw hslope
  have := hmono.monotoneOn hs ⟨zero_le_one, le_rfl⟩ hs.2
  rwa [lamLreg_one hsl1] at this

/-- The regularized diffusion factor is positive on `(0, 1]` (manuscript `sec:closures`: "`D`
stays finite and positive up to `s = 1`"): the raw branch by `D_pos`, the cubic branch by the
numerically certified hypothesis `hd`. -/
theorem Dreg_pos (hm : 0 < m) (hm1 : m < 1) (hR : 0 < R) (hsl1 : sl < 1)
    (hd : ∀ s ∈ Icc sl 1, 0 < dcont a m R sl M2 s) :
    ∀ s ∈ Ioc (0:ℝ) 1, 0 < Dreg a m R sl M2 s := by
  intro s hs
  unfold Dreg
  split_ifs with h
  · exact D_pos hm hm1 hR ⟨hs.1, lt_of_le_of_lt h hsl1⟩
  · exact hd s ⟨(not_le.mp h).le, hs.2⟩

/-! ### Bundles for the closure instance -/

/-- Everything the closure assumption (manuscript `ass:closures`) needs from the regularized
liquid mobility: continuity on `[0, 1]`, strict monotonicity, the normalizations
`λ_L(0) = 0`, `λ_L(1) = 1`, and `C²` regularity on `(0, 1)` with the closed-form derivatives
`lamLreg'`, `lamLreg''`. -/
theorem lamLreg_closure (hm : 0 < m) (ha : 0 < a) (hsl : 0 < sl) (hsl1 : sl < 1)
    (hraw : ∀ s ∈ Ioo (0:ℝ) sl, 0 < lamL' a m s)
    (hslope : ∀ s ∈ Icc sl 1, 0 < ell' a m sl M1 s) :
    ContinuousOn (lamLreg a m sl M1) (Icc 0 1) ∧
      StrictMonoOn (lamLreg a m sl M1) (Icc 0 1) ∧
      lamLreg a m sl M1 0 = 0 ∧ lamLreg a m sl M1 1 = 1 ∧
      (∀ s ∈ Ioo (0:ℝ) 1, HasDerivAt (lamLreg a m sl M1) (lamLreg' a m sl M1 s) s) ∧
      (∀ s ∈ Ioo (0:ℝ) 1, HasDerivAt (lamLreg' a m sl M1) (lamLreg'' a m sl M1 s) s) ∧
      ContinuousOn (lamLreg'' a m sl M1) (Ioo 0 1) :=
  ⟨lamLreg_continuousOn hm ha, lamLreg_strictMonoOn hm ha hsl1 hraw hslope,
    lamLreg_zero hsl ha, lamLreg_one hsl1, fun _ hs => lamLreg_hasDerivAt hm hs,
    fun _ hs => lamLreg'_hasDerivAt hm hs, lamLreg''_continuousOn hm⟩

/-- Everything the closure assumption (manuscript `ass:closures`) needs from the regularized
diffusion factor: positivity on `(0, 1]`, `C²` regularity on `(0, 1)` with the closed-form
derivatives `Dreg'`, `Dreg''`, and continuity of `Dreg`, `Dreg'` up to `s = 1`. -/
theorem Dreg_closure (hm : 0 < m) (hm1 : m < 1) (hR : 0 < R) (hsl1 : sl < 1)
    (hd : ∀ s ∈ Icc sl 1, 0 < dcont a m R sl M2 s) :
    (∀ s ∈ Ioc (0:ℝ) 1, 0 < Dreg a m R sl M2 s) ∧
      (∀ s ∈ Ioo (0:ℝ) 1, HasDerivAt (Dreg a m R sl M2) (Dreg' a m R sl M2 s) s) ∧
      (∀ s ∈ Ioo (0:ℝ) 1, HasDerivAt (Dreg' a m R sl M2) (Dreg'' a m R sl M2 s) s) ∧
      ContinuousOn (Dreg'' a m R sl M2) (Ioo 0 1) ∧
      ContinuousOn (Dreg a m R sl M2) (Ioc 0 1) ∧
      ContinuousOn (Dreg' a m R sl M2) (Ioc 0 1) :=
  ⟨Dreg_pos hm hm1 hR hsl1 hd, fun _ hs => Dreg_hasDerivAt hm hs,
    fun _ hs => Dreg'_hasDerivAt hm hs, Dreg''_continuousOn hm, Dreg_continuousOn_Ioc hm hsl1,
    Dreg'_continuousOn_Ioc hm hsl1⟩

end FlowCell.VGM
