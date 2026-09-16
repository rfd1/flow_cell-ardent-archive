import Mathlib

/-!
# Raw van Genuchten–Mualem closures

This file formalizes the raw (uncapped, unregularized) van Genuchten–Mualem (VGM) closures of
`submission/manuscript_tipm.tex`, eqs. (72a)–(72c) (`eqs:72`, `eq:72a`, `eq:72b`, `eq:72c`),
and their closed-form derivatives as implemented in
`src/flowcell_1d/van_genuchten_m.py` (the `*_below_cut` helpers).

With the scaled entry pressure `R := p_e / p_out`, the liquid exponent `a` (Mualem: `a = 1/2`),
the gas exponent `b` (manuscript: `b_G = 1 - 2m`) and the pore-size parameter `m ∈ (1/2, 1)`,
the closures are, for `s ∈ (0, 1)`,

* `λ_L(s) = s^a [1 - (1 - s^{1/m})^m]^2`                       (eq. 72a),
* `p_c(s) = R (s^{-1/m} - 1)^{1-m}`                             (eq. 72b),
* `λ_G(s) = (1 - s)^b (1 - s^{1/m})^{2m}`                       (eq. 72c),

together with the capillary-diffusion factor `D(s) := -λ_L(s) p_c'(s)` (manuscript, the
paragraph following eqs. 72) and the helper `A(s) := 1 - s^{1/m}` of the SI
(`sec:si-endpoint-asymptotics`).

The main results are:

* closed-form first and second derivatives (`lamL'`, `lamL''`, `pc'`, `pc''`, `pc'''`, `lamG'`,
  `lamG''`, `D'`, `D''`) mirroring the Python helpers, each certified by a `HasDerivAt` lemma
  on the open interval `(0, 1)`;
* the log-derivative forms of `λ_L'` and `λ_G'` used in the SI proof of
  `prop:admissible-exponents`;
* endpoint values, signs and continuity on the closed interval;
* the Bernoulli bounds `A(s) ≤ (1 - s)/m` and `λ_G(s) ≤ m^{-2m} (1 - s)^{b + 2m}` behind the
  wet-end asymptotics `λ_G = m^{-2m} θ^{q_G}(1 + O(θ))` of the SI, and the resulting continuity
  of `λ_G` at `s = 1` whenever `q_G := b + 2m > 0` (SI `prop:admissible-exponents` (ii)).

Real powers are `Real.rpow`, written `x ^ (y : ℝ)`.  Lean's `Real.rpow` gives junk values at
`0 ^ y` for `y < 0` (`0 ^ y = 0` for every `y ≠ 0`, `0 ^ 0 = 1`), which is why some endpoint
statements hold for more exponents than the paper claims; this is pointed out where relevant.
-/

namespace FlowCell.VGM

open Real Set Filter Topology

/-! ### Definitions -/

/-- The SI helper `A(s) := 1 - s^{1/m}` (`sec:si-endpoint-asymptotics`). -/
noncomputable def A (m : ℝ) (s : ℝ) : ℝ := 1 - s ^ (1/m)

/-- Raw VGM liquid relative mobility `λ_L^VGM(s) = s^a [1 - (1 - s^{1/m})^m]^2`
(manuscript eq. 72a with the Mualem exponent `a`; Python `lm_l_below_cut`). -/
noncomputable def lamL (a m : ℝ) (s : ℝ) : ℝ := s ^ a * (1 - (1 - s ^ (1/m)) ^ m) ^ 2

/-- Raw VGM capillary pressure `p_c^VGM(s) = R (s^{-1/m} - 1)^{1-m}` (manuscript eq. 72b, scaled
by `p_out` so that `R = p_e / p_out`; Python `p_c_below_cut`). -/
noncomputable def pc (R m : ℝ) (s : ℝ) : ℝ := R * (s ^ (-(1/m)) - 1) ^ (1 - m)

/-- Raw VGM gas relative mobility `λ_G^VGM(s) = (1 - s)^b (1 - s^{1/m})^{2m}`
(manuscript eq. 72c; Python `lm_g_below_cut`). -/
noncomputable def lamG (b m : ℝ) (s : ℝ) : ℝ := (1 - s) ^ b * (1 - s ^ (1/m)) ^ (2*m)

/-- Closed-form `(λ_L^VGM)'`; mirrors Python `lm_l_prime_below_cut`, with the factor
`(1 - s^{1/m})^m / (1 - s^{1/m})` written as `(1 - s^{1/m})^{m-1}`. -/
noncomputable def lamL' (a m : ℝ) (s : ℝ) : ℝ :=
  a * s ^ (a - 1) * (1 - (1 - s ^ (1/m)) ^ m) ^ 2
    + 2 * s ^ (a + 1/m - 1) * (1 - s ^ (1/m)) ^ (m - 1) * (1 - (1 - s ^ (1/m)) ^ m)

/-- Closed-form `(λ_L^VGM)''`; algebraically equivalent to Python `lm_l_primeprime_below_cut`
(obtained by differentiating `lamL'` term by term with `A = 1 - s^{1/m}`,
`A' = -(1/m) s^{1/m-1}`, `(1 - A^m)' = A^{m-1} s^{1/m-1}`). -/
noncomputable def lamL'' (a m : ℝ) (s : ℝ) : ℝ :=
  a * (a - 1) * s ^ (a - 2) * (1 - (1 - s ^ (1/m)) ^ m) ^ 2
    + 2 * (2*a + 1/m - 1) * s ^ (a + 1/m - 2) * (1 - s ^ (1/m)) ^ (m - 1)
        * (1 - (1 - s ^ (1/m)) ^ m)
    + 2 * (1/m - 1) * s ^ (a + 2/m - 2) * (1 - s ^ (1/m)) ^ (m - 2)
        * (1 - (1 - s ^ (1/m)) ^ m)
    + 2 * s ^ (a + 2/m - 2) * (1 - s ^ (1/m)) ^ (2*m - 2)

/-- Closed-form `(p_c^VGM)'(s) = -R (1/m - 1) / (s^{1/m} (1 - s^{1/m})^m)`; this is exactly the
form stated in `latex/kirchhoff_inverse_implementation_note.tex` and Python
`p_c_prime_below_cut`. -/
noncomputable def pc' (R m : ℝ) (s : ℝ) : ℝ :=
  -R * (1/m - 1) / (s ^ (1/m) * (1 - s ^ (1/m)) ^ m)

/-- Closed-form `(p_c^VGM)''`; mirrors Python `p_c_primeprime_below_cut`. -/
noncomputable def pc'' (R m : ℝ) (s : ℝ) : ℝ :=
  -R * (1 - m) * (s ^ (1/m) * (m + 1) - 1) / (m * m * s ^ (1 + 1/m) * (1 - s ^ (1/m)) ^ (m + 1))

/-- Closed-form `(p_c^VGM)'''`; algebraically equivalent to Python `p_c_prime3_below_cut`
(needed for `D''`). With `u = s^{1/m}` and `A = 1 - u`,
`p_c''' = -R (1 - m)(1 + m) (A^2 - m u A + m u^2) / (m^3 s^{2 + 1/m} A^{m+2})`. -/
noncomputable def pc''' (R m : ℝ) (s : ℝ) : ℝ :=
  -R * (1 - m) * (1 + m)
    * ((1 - s ^ (1/m)) ^ 2 - m * s ^ (1/m) * (1 - s ^ (1/m)) + m * s ^ (2/m))
    / (m ^ 3 * s ^ (2 + 1/m) * (1 - s ^ (1/m)) ^ (m + 2))

/-- Closed-form `(λ_G^VGM)'`; mirrors Python `lm_g_prime_below_cut`. -/
noncomputable def lamG' (b m : ℝ) (s : ℝ) : ℝ :=
  -((1 - s) ^ (b - 1) * (1 - s ^ (1/m)) ^ (2*m - 1)
    * (b * (1 - s ^ (1/m)) + 2 * s ^ (1/m - 1) * (1 - s)))

/-- Closed-form `(λ_G^VGM)''`; mirrors Python `lm_g_primeprime_below_cut`
(`λ_G'' = λ_G (g^2 + g')` with the log-derivative `g = -b/(1-s) - 2 s^{1/m-1}/(1 - s^{1/m})`). -/
noncomputable def lamG'' (b m : ℝ) (s : ℝ) : ℝ :=
  (1 - s) ^ b * (1 - s ^ (1/m)) ^ (2*m) *
    ((b / (1 - s) + 2 * s ^ (1/m - 1) / (1 - s ^ (1/m))) ^ 2
      - b / (1 - s) ^ 2 - 2 * (1/m - 1) * s ^ (1/m - 2) / (1 - s ^ (1/m))
      - 2 / m * s ^ (2/m - 2) / (1 - s ^ (1/m)) ^ 2)

/-- Capillary-diffusion factor `D(s) := -λ_L(s) p_c'(s)` (manuscript, after eqs. 72; Python
`negative_lml_pcp_below_cut`). -/
noncomputable def D (a m R : ℝ) (s : ℝ) : ℝ := -(lamL a m s * pc' R m s)

/-- Closed-form `D'`; mirrors Python `negative_lmlpcp_p_below_cut`. -/
noncomputable def D' (a m R : ℝ) (s : ℝ) : ℝ :=
  -(lamL' a m s * pc' R m s + lamL a m s * pc'' R m s)

/-- Closed-form `D''`; mirrors Python `negative_lmlpcp_pp_below_cut` (same four terms, same
order). -/
noncomputable def D'' (a m R : ℝ) (s : ℝ) : ℝ :=
  -(lamL' a m s * pc'' R m s + lamL'' a m s * pc' R m s + lamL' a m s * pc'' R m s
    + lamL a m s * pc''' R m s)

variable {a b m R s : ℝ}

/-! ### Basic facts about `s^{1/m}` and `A(s) = 1 - s^{1/m}` on the open interval -/

/-- `A(s) > 0` on `(0, 1)`. -/
theorem A_pos (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) : 0 < A m s := by
  have : s ^ (1/m) < 1 := Real.rpow_lt_one hs.1.le hs.2 (by positivity)
  unfold A; linarith

/-- `A(s) < 1` on `(0, 1)` (for every `m`). -/
theorem A_lt_one (hs : s ∈ Ioo (0:ℝ) 1) : A m s < 1 := by
  have : 0 < s ^ (1/m) := Real.rpow_pos_of_pos hs.1 _
  unfold A; linarith

/-- `A(s) ≥ 0` on `[0, 1]`. -/
theorem A_nonneg (hm : 0 < m) (hs : s ∈ Icc (0:ℝ) 1) : 0 ≤ A m s := by
  have : s ^ (1/m) ≤ 1 := Real.rpow_le_one hs.1 hs.2 (by positivity)
  unfold A; linarith

/-- The Mualem bracket `1 - A(s)^m` is positive on `(0, 1)`. -/
theorem den_pos (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) : 0 < 1 - (1 - s ^ (1/m)) ^ m := by
  have : (1 - s ^ (1/m)) ^ m < 1 :=
    Real.rpow_lt_one (A_pos hm hs).le (A_lt_one hs) hm
  linarith

/-- `s^{2/m} = (s^{1/m})^2` for `s > 0`. -/
theorem rpow_two_div (hs : 0 < s) : s ^ (2/m) = (s ^ (1/m)) ^ 2 := by
  rw [← Real.rpow_two, ← Real.rpow_mul hs.le]; congr 1; ring

/-- `A^{2m} = (A^m)^2` for `A > 0`. -/
theorem A_rpow_two_mul (hA : 0 < 1 - s ^ (1/m)) :
    (1 - s ^ (1/m)) ^ (2*m) = ((1 - s ^ (1/m)) ^ m) ^ 2 := by
  rw [← Real.rpow_two, ← Real.rpow_mul hA.le]; congr 1; ring

/-- `(s^{1/m})^m = s` for `s > 0`, `m ≠ 0`. -/
theorem u_rpow_m (hm : 0 < m) (hs : 0 < s) : (s ^ (1/m)) ^ m = s := by
  rw [← Real.rpow_mul hs.le, one_div_mul_cancel hm.ne', Real.rpow_one]

/-- The argument `s^{-1/m} - 1` of the capillary-pressure power is positive on `(0, 1)`. -/
theorem w_pos (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) : 0 < s ^ (-(1/m)) - 1 := by
  have hu : 0 < s ^ (1/m) := Real.rpow_pos_of_pos hs.1 _
  have hu1 : s ^ (1/m) < 1 := Real.rpow_lt_one hs.1.le hs.2 (by positivity)
  rw [Real.rpow_neg hs.1.le]
  have := (one_lt_inv₀ hu).mpr hu1
  linarith

/-- `s^{-1/m} - 1 = A(s) / s^{1/m}` for `s > 0`. -/
theorem w_eq (hs : 0 < s) : s ^ (-(1/m)) - 1 = (1 - s ^ (1/m)) / s ^ (1/m) := by
  have hu : 0 < s ^ (1/m) := Real.rpow_pos_of_pos hs _
  rw [Real.rpow_neg hs.le]; field_simp

/-! ### Liquid mobility: derivatives -/

/-- `λ_L^VGM` is differentiable on `(0, 1)` with derivative `lamL'` (Python
`lm_l_prime_below_cut`). -/
theorem lamL_hasDerivAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (lamL a m) (lamL' a m s) s := by
  obtain ⟨hs0, hs1⟩ := hs
  have hu : 0 < s ^ (1/m) := Real.rpow_pos_of_pos hs0 _
  have hA : 0 < 1 - s ^ (1/m) := A_pos hm ⟨hs0, hs1⟩
  have hAm : 0 < (1 - s ^ (1/m)) ^ m := Real.rpow_pos_of_pos hA _
  have h1 : HasDerivAt (fun x : ℝ => x ^ (1/m)) (1/m * s ^ (1/m - 1)) s :=
    Real.hasDerivAt_rpow_const (Or.inl hs0.ne')
  have h2 : HasDerivAt (fun x : ℝ => 1 - x ^ (1/m)) (-(1/m * s ^ (1/m - 1))) s := h1.const_sub 1
  have h3 : HasDerivAt (fun x : ℝ => (1 - x ^ (1/m)) ^ m)
      (-(1/m * s ^ (1/m - 1)) * m * (1 - s ^ (1/m)) ^ (m - 1)) s :=
    h2.rpow_const (Or.inl hA.ne')
  have h4 : HasDerivAt (fun x : ℝ => 1 - (1 - x ^ (1/m)) ^ m)
      (-(-(1/m * s ^ (1/m - 1)) * m * (1 - s ^ (1/m)) ^ (m - 1))) s := h3.const_sub 1
  have h5 := h4.fun_pow 2
  have h6 : HasDerivAt (fun x : ℝ => x ^ a) (a * s ^ (a - 1)) s :=
    Real.hasDerivAt_rpow_const (Or.inl hs0.ne')
  refine (h6.fun_mul h5).congr_deriv ?_
  simp only [lamL', Real.rpow_sub hs0, Real.rpow_add hs0, Real.rpow_one, Real.rpow_sub hA,
    Nat.cast_ofNat, Nat.reduceSub, pow_one]
  field_simp

/-- `lamL'` is differentiable on `(0, 1)` with derivative `lamL''` (Python
`lm_l_primeprime_below_cut`). -/
theorem lamL'_hasDerivAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (lamL' a m) (lamL'' a m s) s := by
  obtain ⟨hs0, hs1⟩ := hs
  have hu : 0 < s ^ (1/m) := Real.rpow_pos_of_pos hs0 _
  have hA : 0 < 1 - s ^ (1/m) := A_pos hm ⟨hs0, hs1⟩
  have hAm : 0 < (1 - s ^ (1/m)) ^ m := Real.rpow_pos_of_pos hA _
  have h1 : HasDerivAt (fun x : ℝ => x ^ (1/m)) (1/m * s ^ (1/m - 1)) s :=
    Real.hasDerivAt_rpow_const (Or.inl hs0.ne')
  have h2 : HasDerivAt (fun x : ℝ => 1 - x ^ (1/m)) (-(1/m * s ^ (1/m - 1))) s := h1.const_sub 1
  have h3 : HasDerivAt (fun x : ℝ => (1 - x ^ (1/m)) ^ m)
      (-(1/m * s ^ (1/m - 1)) * m * (1 - s ^ (1/m)) ^ (m - 1)) s :=
    h2.rpow_const (Or.inl hA.ne')
  have h4 : HasDerivAt (fun x : ℝ => 1 - (1 - x ^ (1/m)) ^ m)
      (-(-(1/m * s ^ (1/m - 1)) * m * (1 - s ^ (1/m)) ^ (m - 1))) s := h3.const_sub 1
  have h5 := h4.fun_pow 2
  have hsa1 : HasDerivAt (fun x : ℝ => x ^ (a - 1)) ((a - 1) * s ^ (a - 1 - 1)) s :=
    Real.hasDerivAt_rpow_const (Or.inl hs0.ne')
  have hsam : HasDerivAt (fun x : ℝ => x ^ (a + 1/m - 1))
      ((a + 1/m - 1) * s ^ (a + 1/m - 1 - 1)) s :=
    Real.hasDerivAt_rpow_const (Or.inl hs0.ne')
  have hAm1 : HasDerivAt (fun x : ℝ => (1 - x ^ (1/m)) ^ (m - 1))
      (-(1/m * s ^ (1/m - 1)) * (m - 1) * (1 - s ^ (1/m)) ^ (m - 1 - 1)) s :=
    h2.rpow_const (Or.inl hA.ne')
  have T1 := (hsa1.const_mul a).fun_mul h5
  have T2 := ((hsam.const_mul 2).fun_mul hAm1).fun_mul h4
  refine (T1.fun_add T2).congr_deriv ?_
  simp only [lamL'', Real.rpow_sub hs0, Real.rpow_add hs0, Real.rpow_one, Real.rpow_two,
    Real.rpow_sub hA, rpow_two_div hs0, A_rpow_two_mul hA, Nat.cast_ofNat, Nat.reduceSub, pow_one]
  field_simp
  ring

/-- Log-derivative form of `λ_L'` (SI, proof of `prop:admissible-exponents` (i)):
`λ_L' = λ_L · (1/s) · [a + 2 s^{1/m} (1 - s^{1/m})^{m-1} / (1 - (1 - s^{1/m})^m)]`. -/
theorem lamL'_eq_logDeriv (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    lamL' a m s = lamL a m s * (1/s) *
      (a + 2 * s ^ (1/m) * (1 - s ^ (1/m)) ^ (m - 1) / (1 - (1 - s ^ (1/m)) ^ m)) := by
  obtain ⟨hs0, hs1⟩ := hs
  have hu : 0 < s ^ (1/m) := Real.rpow_pos_of_pos hs0 _
  have hA : 0 < 1 - s ^ (1/m) := A_pos hm ⟨hs0, hs1⟩
  have hAm : 0 < (1 - s ^ (1/m)) ^ m := Real.rpow_pos_of_pos hA _
  have hden : 0 < 1 - (1 - s ^ (1/m)) ^ m := den_pos hm ⟨hs0, hs1⟩
  unfold lamL' lamL
  simp only [Real.rpow_sub hs0, Real.rpow_add hs0, Real.rpow_one, Real.rpow_sub hA]
  field_simp

/-! ### Capillary pressure: derivatives -/

/-- `p_c^VGM` is differentiable on `(0, 1)` with derivative
`pc' R m s = -R (1/m - 1) / (s^{1/m} (1 - s^{1/m})^m)` (Kirchhoff note; Python
`p_c_prime_below_cut`). -/
theorem pc_hasDerivAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (pc R m) (pc' R m s) s := by
  have hs0 := hs.1
  have hu : 0 < s ^ (1/m) := Real.rpow_pos_of_pos hs0 _
  have hA : 0 < 1 - s ^ (1/m) := A_pos hm hs
  have hAm : 0 < (1 - s ^ (1/m)) ^ m := Real.rpow_pos_of_pos hA _
  have hw : 0 < s ^ (-(1/m)) - 1 := w_pos hm hs
  have h1 : HasDerivAt (fun x : ℝ => x ^ (-(1/m))) (-(1/m) * s ^ (-(1/m) - 1)) s :=
    Real.hasDerivAt_rpow_const (Or.inl hs0.ne')
  have h2 := h1.sub_const 1
  have h3 := h2.rpow_const (p := 1 - m) (Or.inl hw.ne')
  refine (h3.const_mul R).congr_deriv ?_
  unfold pc'
  rw [show (1:ℝ) - m - 1 = -m by ring, w_eq hs0, Real.div_rpow hA.le hu.le, Real.rpow_neg hA.le,
    Real.rpow_neg hu.le, u_rpow_m hm hs0, Real.rpow_sub hs0, Real.rpow_one, Real.rpow_neg hs0.le]
  field_simp

/-- `pc'` is differentiable on `(0, 1)` with derivative `pc''` (Python
`p_c_primeprime_below_cut`). -/
theorem pc'_hasDerivAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (pc' R m) (pc'' R m s) s := by
  have hs0 := hs.1
  have hu : 0 < s ^ (1/m) := Real.rpow_pos_of_pos hs0 _
  have hA : 0 < 1 - s ^ (1/m) := A_pos hm hs
  have hAm : 0 < (1 - s ^ (1/m)) ^ m := Real.rpow_pos_of_pos hA _
  have h1 : HasDerivAt (fun x : ℝ => x ^ (1/m)) (1/m * s ^ (1/m - 1)) s :=
    Real.hasDerivAt_rpow_const (Or.inl hs0.ne')
  have h2 : HasDerivAt (fun x : ℝ => 1 - x ^ (1/m)) (-(1/m * s ^ (1/m - 1))) s := h1.const_sub 1
  have h3 : HasDerivAt (fun x : ℝ => (1 - x ^ (1/m)) ^ m)
      (-(1/m * s ^ (1/m - 1)) * m * (1 - s ^ (1/m)) ^ (m - 1)) s :=
    h2.rpow_const (Or.inl hA.ne')
  have hden := h1.fun_mul h3
  have h := (hasDerivAt_const (x := s) (c := -R * (1/m - 1))).fun_div hden (by positivity)
  refine h.congr_deriv ?_
  unfold pc''
  simp only [Real.rpow_sub hs0, Real.rpow_add hs0, Real.rpow_one, Real.rpow_sub hA,
    Real.rpow_add hA]
  field_simp
  ring

/-- `pc''` is differentiable on `(0, 1)` with derivative `pc'''` (Python
`p_c_prime3_below_cut`). -/
theorem pc''_hasDerivAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (pc'' R m) (pc''' R m s) s := by
  have hs0 := hs.1
  have hu : 0 < s ^ (1/m) := Real.rpow_pos_of_pos hs0 _
  have hA : 0 < 1 - s ^ (1/m) := A_pos hm hs
  have hAm : 0 < (1 - s ^ (1/m)) ^ m := Real.rpow_pos_of_pos hA _
  have h1 : HasDerivAt (fun x : ℝ => x ^ (1/m)) (1/m * s ^ (1/m - 1)) s :=
    Real.hasDerivAt_rpow_const (Or.inl hs0.ne')
  have h2 : HasDerivAt (fun x : ℝ => 1 - x ^ (1/m)) (-(1/m * s ^ (1/m - 1))) s := h1.const_sub 1
  have hnum := ((h1.mul_const (m + 1)).sub_const 1).const_mul (-R * (1 - m))
  have hs1 : HasDerivAt (fun x : ℝ => x ^ (1 + 1/m)) ((1 + 1/m) * s ^ (1 + 1/m - 1)) s :=
    Real.hasDerivAt_rpow_const (Or.inl hs0.ne')
  have hAm1 : HasDerivAt (fun x : ℝ => (1 - x ^ (1/m)) ^ (m + 1))
      (-(1/m * s ^ (1/m - 1)) * (m + 1) * (1 - s ^ (1/m)) ^ (m + 1 - 1)) s :=
    h2.rpow_const (Or.inl hA.ne')
  have hden := (hs1.const_mul (m * m)).fun_mul hAm1
  have h := hnum.fun_div hden (by positivity)
  refine h.congr_deriv ?_
  unfold pc'''
  simp only [Real.rpow_sub hs0, Real.rpow_add hs0, Real.rpow_one, Real.rpow_two, Real.rpow_sub hA,
    Real.rpow_add hA, rpow_two_div hs0]
  field_simp
  ring

/-! ### Gas mobility: derivatives -/

/-- `λ_G^VGM` is differentiable on `(0, 1)` with derivative `lamG'` (Python
`lm_g_prime_below_cut`). -/
theorem lamG_hasDerivAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (lamG b m) (lamG' b m s) s := by
  have hs0 := hs.1
  have hθ : 0 < 1 - s := sub_pos.mpr hs.2
  have hu : 0 < s ^ (1/m) := Real.rpow_pos_of_pos hs0 _
  have hA : 0 < 1 - s ^ (1/m) := A_pos hm hs
  have hAm : 0 < (1 - s ^ (1/m)) ^ m := Real.rpow_pos_of_pos hA _
  have h1 : HasDerivAt (fun x : ℝ => x ^ (1/m)) (1/m * s ^ (1/m - 1)) s :=
    Real.hasDerivAt_rpow_const (Or.inl hs0.ne')
  have h2 : HasDerivAt (fun x : ℝ => 1 - x ^ (1/m)) (-(1/m * s ^ (1/m - 1))) s := h1.const_sub 1
  have hθ' : HasDerivAt (fun x : ℝ => (1 - x) ^ b) (-1 * b * (1 - s) ^ (b - 1)) s :=
    ((hasDerivAt_id' (x := s)).const_sub 1).rpow_const (Or.inl hθ.ne')
  have hA2 : HasDerivAt (fun x : ℝ => (1 - x ^ (1/m)) ^ (2*m))
      (-(1/m * s ^ (1/m - 1)) * (2*m) * (1 - s ^ (1/m)) ^ (2*m - 1)) s :=
    h2.rpow_const (Or.inl hA.ne')
  refine (hθ'.fun_mul hA2).congr_deriv ?_
  unfold lamG'
  simp only [Real.rpow_sub hs0, Real.rpow_one, Real.rpow_sub hA, Real.rpow_sub hθ,
    A_rpow_two_mul hA]
  field_simp
  ring

/-- Log-derivative form of `λ_G'` (SI, proof of `prop:admissible-exponents` (iii)):
`λ_G' = λ_G · [-b/(1 - s) - 2 s^{1/m - 1} / (1 - s^{1/m})]`. -/
theorem lamG'_eq_logDeriv (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    lamG' b m s = lamG b m s * (-(b / (1 - s)) - 2 * s ^ (1/m - 1) / (1 - s ^ (1/m))) := by
  have hs0 := hs.1
  have hθ : 0 < 1 - s := sub_pos.mpr hs.2
  have hu : 0 < s ^ (1/m) := Real.rpow_pos_of_pos hs0 _
  have hA : 0 < 1 - s ^ (1/m) := A_pos hm hs
  have hAm : 0 < (1 - s ^ (1/m)) ^ m := Real.rpow_pos_of_pos hA _
  unfold lamG' lamG
  simp only [Real.rpow_sub hs0, Real.rpow_one, Real.rpow_sub hA, Real.rpow_sub hθ,
    A_rpow_two_mul hA]
  field_simp
  ring

/-- `lamG'` is differentiable on `(0, 1)` with derivative `lamG''` (Python
`lm_g_primeprime_below_cut`). -/
theorem lamG'_hasDerivAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (lamG' b m) (lamG'' b m s) s := by
  have hs0 := hs.1
  have hθ : 0 < 1 - s := sub_pos.mpr hs.2
  have hu : 0 < s ^ (1/m) := Real.rpow_pos_of_pos hs0 _
  have hA : 0 < 1 - s ^ (1/m) := A_pos hm hs
  have hAm : 0 < (1 - s ^ (1/m)) ^ m := Real.rpow_pos_of_pos hA _
  have h1 : HasDerivAt (fun x : ℝ => x ^ (1/m)) (1/m * s ^ (1/m - 1)) s :=
    Real.hasDerivAt_rpow_const (Or.inl hs0.ne')
  have h2 : HasDerivAt (fun x : ℝ => 1 - x ^ (1/m)) (-(1/m * s ^ (1/m - 1))) s := h1.const_sub 1
  have hθ1 : HasDerivAt (fun x : ℝ => (1 - x) ^ (b - 1))
      (-1 * (b - 1) * (1 - s) ^ (b - 1 - 1)) s :=
    ((hasDerivAt_id' (x := s)).const_sub 1).rpow_const (Or.inl hθ.ne')
  have hA2 : HasDerivAt (fun x : ℝ => (1 - x ^ (1/m)) ^ (2*m - 1))
      (-(1/m * s ^ (1/m - 1)) * (2*m - 1) * (1 - s ^ (1/m)) ^ (2*m - 1 - 1)) s :=
    h2.rpow_const (Or.inl hA.ne')
  have hs1m : HasDerivAt (fun x : ℝ => x ^ (1/m - 1)) ((1/m - 1) * s ^ (1/m - 1 - 1)) s :=
    Real.hasDerivAt_rpow_const (Or.inl hs0.ne')
  have hbr := (h2.const_mul b).fun_add
    ((hs1m.const_mul 2).fun_mul ((hasDerivAt_id' (x := s)).const_sub 1))
  refine (((hθ1.fun_mul hA2).fun_mul hbr).fun_neg).congr_deriv ?_
  unfold lamG''
  simp only [Real.rpow_sub hs0, Real.rpow_one, Real.rpow_two, Real.rpow_sub hA, Real.rpow_sub hθ,
    A_rpow_two_mul hA, rpow_two_div hs0]
  field_simp
  ring

/-! ### Capillary-diffusion factor: derivatives -/

/-- `D = -λ_L p_c'` is differentiable on `(0, 1)` with derivative `D'` (Python
`negative_lmlpcp_p_below_cut`). -/
theorem D_hasDerivAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (D a m R) (D' a m R s) s :=
  ((lamL_hasDerivAt (a := a) hm hs).fun_mul (pc'_hasDerivAt (R := R) hm hs)).fun_neg

/-- `D'` is differentiable on `(0, 1)` with derivative `D''` (Python
`negative_lmlpcp_pp_below_cut`). -/
theorem D'_hasDerivAt (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (D' a m R) (D'' a m R s) s := by
  have h := (((lamL'_hasDerivAt (a := a) hm hs).fun_mul (pc'_hasDerivAt (R := R) hm hs)).fun_add
    ((lamL_hasDerivAt (a := a) hm hs).fun_mul (pc''_hasDerivAt (R := R) hm hs))).fun_neg
  refine h.congr_deriv ?_
  unfold D''; ring

/-! ### Endpoint values -/

/-- `λ_L(1) = 1` (normalization at full saturation), for every `a` and every `m ≠ 0`. -/
theorem lamL_one (hm : 0 < m) : lamL a m 1 = 1 := by
  simp [lamL, Real.zero_rpow hm.ne']

/-- `λ_L(0) = 0` for `a > 0`. -/
theorem lamL_zero (ha : 0 < a) : lamL a m 0 = 0 := by
  simp [lamL, Real.zero_rpow ha.ne']

/-- `λ_G(0) = 1` (normalization at the dry end). -/
theorem lamG_zero (hm : 0 < m) : lamG b m 0 = 1 := by
  have : (m⁻¹ : ℝ) ≠ 0 := inv_ne_zero hm.ne'
  simp [lamG, Real.zero_rpow this]

/-- `λ_G(1) = 0`. This holds for every `b`: the second factor `(1 - 1^{1/m})^{2m} = 0^{2m}`
vanishes because `2m ≠ 0`, so the value of the first factor `0^b` is irrelevant. Note that for
`b < 0` the first factor is Lean's junk value `0 ^ b = 0` (`Real.zero_rpow`), whereas the real
function `(1 - s)^b` blows up as `s → 1⁻`; the paper's statement `λ_G(1) = 0` is the continuous
extension, which needs `b + 2m > 0` (see `lamG_tendsto_one`). -/
theorem lamG_one (hm : 0 < m) : lamG b m 1 = 0 := by
  have : (2*m : ℝ) ≠ 0 := by positivity
  simp [lamG, Real.zero_rpow this]

/-- `p_c(1) = 0` (zero capillary pressure at full saturation), since `0^{1-m} = 0` for `m ≠ 1`. -/
theorem pc_one (hm1 : m < 1) : pc R m 1 = 0 := by
  have : (1 - m : ℝ) ≠ 0 := by linarith
  simp [pc, Real.zero_rpow this]

/-! ### Signs -/

/-- `λ_L > 0` on `(0, 1)` (for every `a`, since `s^a > 0` for `s > 0`). -/
theorem lamL_pos (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) : 0 < lamL a m s :=
  mul_pos (Real.rpow_pos_of_pos hs.1 _) (pow_pos (den_pos hm hs) 2)

/-- `λ_L > 0` on `(0, 1]`. -/
theorem lamL_pos_Ioc (hm : 0 < m) (hs : s ∈ Ioc (0:ℝ) 1) : 0 < lamL a m s := by
  rcases eq_or_lt_of_le hs.2 with h | h
  · rw [h, lamL_one hm]; exact one_pos
  · exact lamL_pos hm ⟨hs.1, h⟩

/-- `λ_G > 0` on `(0, 1)` (for every `b`). -/
theorem lamG_pos (hm : 0 < m) (hs : s ∈ Ioo (0:ℝ) 1) : 0 < lamG b m s :=
  mul_pos (Real.rpow_pos_of_pos (sub_pos.mpr hs.2) _) (Real.rpow_pos_of_pos (A_pos hm hs) _)

/-- `λ_G ≥ 0` on `[0, 1)` (for every `b`). -/
theorem lamG_nonneg (hm : 0 < m) (hs : s ∈ Ico (0:ℝ) 1) : 0 ≤ lamG b m s :=
  mul_nonneg (Real.rpow_nonneg (sub_pos.mpr hs.2).le _)
    (Real.rpow_nonneg (A_nonneg hm ⟨hs.1, hs.2.le⟩) _)

/-- `p_c' < 0` on `(0, 1)` for `R > 0` and `0 < m < 1`. -/
theorem pc'_neg (hm : 0 < m) (hm1 : m < 1) (hR : 0 < R) (hs : s ∈ Ioo (0:ℝ) 1) :
    pc' R m s < 0 := by
  have hu : 0 < s ^ (1/m) := Real.rpow_pos_of_pos hs.1 _
  have hAm : 0 < (1 - s ^ (1/m)) ^ m := Real.rpow_pos_of_pos (A_pos hm hs) _
  have h1 : 1 < 1/m := one_lt_one_div hm hm1
  unfold pc'
  apply div_neg_of_neg_of_pos _ (mul_pos hu hAm)
  nlinarith

/-- `p_c > 0` on `(0, 1)` for `R > 0`. -/
theorem pc_pos (hm : 0 < m) (hR : 0 < R) (hs : s ∈ Ioo (0:ℝ) 1) : 0 < pc R m s :=
  mul_pos hR (Real.rpow_pos_of_pos (w_pos hm hs) _)

/-- `D = -λ_L p_c' > 0` on `(0, 1)` for `R > 0` (for every `a`). -/
theorem D_pos (hm : 0 < m) (hm1 : m < 1) (hR : 0 < R) (hs : s ∈ Ioo (0:ℝ) 1) :
    0 < D a m R s := by
  unfold D
  exact neg_pos.mpr (mul_neg_of_pos_of_neg (lamL_pos hm hs) (pc'_neg hm hm1 hR hs))

/-! ### Continuity on the closed interval -/

/-- `λ_L` is continuous on all of `ℝ` for `a ≥ 0`, `m > 0` (every real power involved has a
nonnegative exponent). -/
theorem lamL_continuous (hm : 0 < m) (ha : 0 ≤ a) : Continuous (lamL a m) := by
  unfold lamL
  have h1 : Continuous (fun s : ℝ => s ^ (1/m)) := Real.continuous_rpow_const (by positivity)
  have h2 : Continuous (fun s : ℝ => (1 - s ^ (1/m)) ^ m) :=
    (continuous_const.sub h1).rpow_const (fun _ => Or.inr hm.le)
  exact (Real.continuous_rpow_const ha).mul ((continuous_const.sub h2).pow 2)

/-- `λ_L` is continuous on `[0, 1]` for `a > 0` (with `λ_L(0) = 0`, `λ_L(1) = 1`). -/
theorem lamL_continuousOn (hm : 0 < m) (ha : 0 < a) : ContinuousOn (lamL a m) (Icc 0 1) :=
  (lamL_continuous hm ha.le).continuousOn

/-- `λ_G` is continuous on `[0, 1)` for every `b` (the factor `(1 - s)^b` is only singular at
`s = 1`). -/
theorem lamG_continuousOn_Ico (hm : 0 < m) : ContinuousOn (lamG b m) (Ico 0 1) := by
  unfold lamG
  have h1 : ContinuousOn (fun s : ℝ => (1 - s) ^ b) (Ico 0 1) :=
    ContinuousOn.rpow_const (by fun_prop) (fun x hx => Or.inl (sub_pos.mpr hx.2).ne')
  have h2 : ContinuousOn (fun s : ℝ => (1 - s ^ (1/m)) ^ (2*m)) (Ico 0 1) :=
    ((continuous_const.sub (Real.continuous_rpow_const (by positivity : (0:ℝ) ≤ 1/m))).rpow_const
      (fun _ => Or.inr (by positivity))).continuousOn
  exact h1.mul h2

/-- `p_c` is continuous on `(0, 1]` (with `p_c(1) = 0`, using `1 - m ≥ 0`). -/
theorem pc_continuousOn (hm1 : m < 1) : ContinuousOn (pc R m) (Ioc 0 1) := by
  unfold pc
  have h1 : ContinuousOn (fun s : ℝ => s ^ (-(1/m))) (Ioc 0 1) :=
    continuousOn_id.rpow_const (fun x hx => Or.inl hx.1.ne')
  have h2 : ContinuousOn (fun s : ℝ => (s ^ (-(1/m)) - 1) ^ (1 - m)) (Ioc 0 1) :=
    (h1.sub continuousOn_const).rpow_const (fun _ _ => Or.inr (by linarith))
  exact continuousOn_const.mul h2

/-! ### Bernoulli bounds and the wet-end limit of `λ_G` -/

/-- Bernoulli bound `A(s) = 1 - s^{1/m} ≤ (1 - s)/m` on `[0, 1]` for `0 < m ≤ 1`: apply
`(1 + x)^p ≥ 1 + p x` with `x = s - 1 ≥ -1`, `p = 1/m ≥ 1`. This is the inequality behind the
SI expansion `A(s) = θ/m + O(θ²)`. -/
theorem A_le (hm : 0 < m) (hm1 : m < 1) (hs : s ∈ Icc (0:ℝ) 1) : A m s ≤ (1 - s) / m := by
  have hp : 1 ≤ 1/m := one_le_one_div hm hm1.le
  have hb := one_add_mul_self_le_rpow_one_add (s := s - 1) (by linarith [hs.1]) hp
  rw [show (1:ℝ) + (s - 1) = s by ring] at hb
  unfold A
  have : (1 - s) / m = -(1/m * (s - 1)) := by ring
  rw [this]; linarith

/-- `λ_G(s) ≤ m^{-2m} (1 - s)^{b + 2m}` on `[0, 1)`, for every `b` (SI wet-end bound
`λ_G = m^{-2m} θ^{q_G}(1 + O(θ))`, upper half). -/
theorem lamG_le (hm : 0 < m) (hm1 : m < 1) (hs : s ∈ Ico (0:ℝ) 1) :
    lamG b m s ≤ m ^ (-(2*m)) * (1 - s) ^ (b + 2*m) := by
  have hA0 : 0 ≤ 1 - s ^ (1/m) := A_nonneg hm ⟨hs.1, hs.2.le⟩
  have hAle : 1 - s ^ (1/m) ≤ (1 - s) / m := A_le hm hm1 ⟨hs.1, hs.2.le⟩
  have hθ : 0 < 1 - s := sub_pos.mpr hs.2
  have h1 : (1 - s ^ (1/m)) ^ (2*m) ≤ ((1 - s) / m) ^ (2*m) :=
    Real.rpow_le_rpow hA0 hAle (by positivity)
  rw [Real.div_rpow hθ.le hm.le] at h1
  unfold lamG
  calc (1 - s) ^ b * (1 - s ^ (1/m)) ^ (2*m)
      ≤ (1 - s) ^ b * ((1 - s) ^ (2*m) / m ^ (2*m)) :=
        mul_le_mul_of_nonneg_left h1 (Real.rpow_nonneg hθ.le _)
    _ = m ^ (-(2*m)) * (1 - s) ^ (b + 2*m) := by
        rw [Real.rpow_add hθ, Real.rpow_neg hm.le]; ring

/-- Wet-end limit: if `q_G := b + 2m > 0` then `λ_G(s) → 0` as `s → 1⁻` (squeeze between `0`
and `m^{-2m} (1 - s)^{q_G}`; SI `prop:admissible-exponents` (ii)). -/
theorem lamG_tendsto_one (hm : 0 < m) (hm1 : m < 1) (hq : 0 < b + 2*m) :
    Tendsto (lamG b m) (𝓝[<] 1) (𝓝 0) := by
  have hup : Tendsto (fun s : ℝ => m ^ (-(2*m)) * (1 - s) ^ (b + 2*m)) (𝓝[<] 1) (𝓝 0) := by
    have h1 : Tendsto (fun s : ℝ => 1 - s) (𝓝[<] 1) (𝓝 0) :=
      ((by fun_prop : Continuous (fun s : ℝ => 1 - s)).tendsto' 1 0 (by simp)).mono_left
        nhdsWithin_le_nhds
    have h2 : Tendsto (fun x : ℝ => x ^ (b + 2*m)) (𝓝 0) (𝓝 0) := by
      have := (Real.continuousAt_rpow_const 0 (b + 2*m) (Or.inr hq.le)).tendsto
      rwa [Real.zero_rpow hq.ne'] at this
    have := (h2.comp h1).const_mul (m ^ (-(2*m)))
    rw [mul_zero] at this
    exact this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hup ?_ ?_
  · filter_upwards [Ioo_mem_nhdsLT (zero_lt_one' ℝ)] with s hs
    exact lamG_nonneg hm ⟨hs.1.le, hs.2⟩
  · filter_upwards [Ioo_mem_nhdsLT (zero_lt_one' ℝ)] with s hs
    exact lamG_le hm hm1 ⟨hs.1.le, hs.2⟩

/-- `λ_G` extends continuously to `[0, 1]` (with `λ_G(1) = 0`) whenever `q_G = b + 2m > 0`
(SI `prop:admissible-exponents` (ii); the manuscript choice `b_G = 1 - 2m` gives `q_G = 1`). -/
theorem lamG_continuousOn (hm : 0 < m) (hm1 : m < 1) (hq : 0 < b + 2*m) :
    ContinuousOn (lamG b m) (Icc 0 1) := by
  intro x hx
  rcases eq_or_lt_of_le hx.2 with h1 | h1
  · subst h1
    have hleft : ContinuousWithinAt (lamG b m) (Iio 1) 1 := by
      unfold ContinuousWithinAt
      rw [lamG_one hm]
      exact lamG_tendsto_one hm hm1 hq
    exact (continuousWithinAt_Iio_iff_Iic.mp hleft).mono Icc_subset_Iic_self
  · have hIco : Ico (0:ℝ) 1 ∈ 𝓝[Icc 0 1] x := by
      refine mem_nhdsWithin.mpr ⟨Iio 1, isOpen_Iio, h1, ?_⟩
      rintro y ⟨hy1, hy2⟩
      exact ⟨hy2.1, hy1⟩
    exact (lamG_continuousOn_Ico hm x ⟨hx.1, h1⟩).mono_of_mem_nhdsWithin hIco

end FlowCell.VGM
