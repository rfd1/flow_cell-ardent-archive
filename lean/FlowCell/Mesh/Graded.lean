import Mathlib

/-!
# The graded mesh of the manuscript (`submission/manuscript_tipm.tex`, eqs. 65–67)

The manuscript builds a graded one-dimensional mesh of `2N` segments on `[0, 1]` whose
lengths grow geometrically, `ℓ_i = ℓ_1 γ^(i-1)` for `i = 1, …, 2N` (eq:65a), with the first
`N` segments filling `[0, φ]` (eq:65b) and all `2N` segments filling `[0, 1]` (eq:65c), for
some ratio `γ > 1` and `0 < φ < 1/2`. Summing the geometric series gives the two expressions
`ℓ_1 = φ (γ - 1) / (γ^N - 1)` (eq:66a) and `ℓ_1 = (γ - 1) / (γ^{2N} - 1)` (eq:66b); together
they form a quadratic in `γ^N` whose admissible root gives `γ = ((1 - φ)/φ)^{1/N}` (eq:67),
and the manuscript asserts that for `0 < φ < 1/2` and positive `N` the ratio `γ > 1` is
uniquely determined.

This file proves each of those steps, the uniqueness claim, and the converse consistency
statement that the mesh constructed from eq:67 and eq:66a really satisfies eq:65b and eq:65c
with positive lengths.

Indexing convention: the paper's `ℓ_i = ℓ_1 γ^(i-1)`, `i = 1, …, n`, is written here as the
`0`-indexed sum `∑ i ∈ Finset.range n, ℓ₁ * γ ^ i`.
-/

noncomputable section

namespace FlowCell.Mesh

/-- Closed form of the geometric length sum: for `γ ≠ 1`,
`∑_{i=0}^{n-1} ℓ₁ γ^i = ℓ₁ (γ^n - 1)/(γ - 1)`. This is the "simplifying the geometric
series" step between eq:65 and eq:66 of the manuscript. -/
theorem sum_geom_lengths (ℓ₁ γ : ℝ) (hγ : γ ≠ 1) (n : ℕ) :
    ∑ i ∈ Finset.range n, ℓ₁ * γ ^ i = ℓ₁ * (γ ^ n - 1) / (γ - 1) := by
  rw [← Finset.mul_sum, geom_sum_eq hγ, mul_div_assoc]

/-- eq:66a of the manuscript: if the first `N` graded lengths sum to `φ` (eq:65b) with ratio
`γ > 1`, then `ℓ₁ = φ (γ - 1)/(γ^N - 1)`. -/
theorem ell1_first_half {ℓ₁ γ φ : ℝ} {N : ℕ} (hγ : 1 < γ) (hN : 0 < N)
    (h : ∑ i ∈ Finset.range N, ℓ₁ * γ ^ i = φ) :
    ℓ₁ = φ * (γ - 1) / (γ ^ N - 1) := by
  have hγ1 : γ - 1 ≠ 0 := sub_ne_zero.mpr hγ.ne'
  have hpow : γ ^ N - 1 ≠ 0 := sub_ne_zero.mpr (one_lt_pow₀ hγ hN.ne').ne'
  rw [sum_geom_lengths ℓ₁ γ hγ.ne' N] at h
  rw [← h, div_mul_cancel₀ _ hγ1, mul_div_cancel_right₀ _ hpow]

/-- eq:66b of the manuscript: if all `2N` graded lengths sum to `1` (eq:65c) with ratio
`γ > 1`, then `ℓ₁ = (γ - 1)/(γ^{2N} - 1)`. -/
theorem ell1_total {ℓ₁ γ : ℝ} {N : ℕ} (hγ : 1 < γ) (hN : 0 < N)
    (h : ∑ i ∈ Finset.range (2 * N), ℓ₁ * γ ^ i = 1) :
    ℓ₁ = (γ - 1) / (γ ^ (2 * N) - 1) := by
  have hγ1 : γ - 1 ≠ 0 := sub_ne_zero.mpr hγ.ne'
  have hpow : γ ^ (2 * N) - 1 ≠ 0 := sub_ne_zero.mpr (one_lt_pow₀ hγ (by omega)).ne'
  rw [sum_geom_lengths ℓ₁ γ hγ.ne' (2 * N), div_eq_one_iff_eq hγ1] at h
  rw [eq_div_iff hpow, h]

/-- The "quadratic in `γ^N`" step of the manuscript between eqs. 66 and 67: equating eq:66a
and eq:66b and using `γ^{2N} - 1 = (γ^N - 1)(γ^N + 1)` gives `φ (γ^N + 1) = 1`, i.e.
`γ^N = (1 - φ)/φ`. -/
theorem gamma_pow_eq {ℓ₁ γ φ : ℝ} {N : ℕ} (hγ : 1 < γ) (hN : 0 < N) (hφ : 0 < φ)
    (h1 : ∑ i ∈ Finset.range N, ℓ₁ * γ ^ i = φ)
    (h2 : ∑ i ∈ Finset.range (2 * N), ℓ₁ * γ ^ i = 1) :
    γ ^ N = (1 - φ) / φ := by
  have hγ1 : γ - 1 ≠ 0 := sub_ne_zero.mpr hγ.ne'
  have hN1 : 1 < γ ^ N := one_lt_pow₀ hγ hN.ne'
  have hpow : γ ^ N - 1 ≠ 0 := sub_ne_zero.mpr hN1.ne'
  have hpow2 : (γ ^ N) ^ 2 - 1 ≠ 0 := sub_ne_zero.mpr (one_lt_pow₀ hN1 two_ne_zero).ne'
  have e1 := ell1_first_half hγ hN h1
  have e2 := ell1_total hγ hN h2
  rw [pow_mul'] at e2
  have key : φ * (γ - 1) * ((γ ^ N) ^ 2 - 1) = (γ - 1) * (γ ^ N - 1) :=
    (div_eq_div_iff hpow hpow2).mp (e1.symm.trans e2)
  have hprod : (γ - 1) * (γ ^ N - 1) * (φ * (γ ^ N + 1) - 1) = 0 := by
    linear_combination key
  rcases mul_eq_zero.mp hprod with h | h
  · rcases mul_eq_zero.mp h with h | h
    · exact absurd h hγ1
    · exact absurd h hpow
  · rw [eq_div_iff hφ.ne']
    linear_combination h

/-- eq:67 of the manuscript: the grading ratio is `γ = ((1 - φ)/φ)^{1/N}`, given the two
length constraints eq:65b and eq:65c. -/
theorem gamma_eq {ℓ₁ γ φ : ℝ} {N : ℕ} (hγ : 1 < γ) (hN : 0 < N) (hφ : 0 < φ)
    (h1 : ∑ i ∈ Finset.range N, ℓ₁ * γ ^ i = φ)
    (h2 : ∑ i ∈ Finset.range (2 * N), ℓ₁ * γ ^ i = 1) :
    γ = ((1 - φ) / φ) ^ (1 / (N : ℝ)) := by
  rw [← gamma_pow_eq hγ hN hφ h1 h2, one_div, Real.pow_rpow_inv_natCast (by linarith) hN.ne']

/-- The ratio of eq:67 exceeds `1` exactly when `φ < 1/2`; this is the manuscript's reason for
assuming `0 < φ < 1/2`. -/
theorem one_lt_gamma_iff {φ : ℝ} {N : ℕ} (hφ : 0 < φ) (hφ1 : φ < 1) (hN : 0 < N) :
    1 < ((1 - φ) / φ) ^ (1 / (N : ℝ)) ↔ φ < 1 / 2 := by
  have hx : 0 < (1 - φ) / φ := div_pos (by linarith) hφ
  have hNr : (0 : ℝ) < N := Nat.cast_pos.mpr hN
  have hy : 0 < 1 / (N : ℝ) := one_div_pos.mpr hNr
  rw [Real.one_lt_rpow_iff_of_pos hx, one_lt_div hφ]
  constructor
  · rintro (⟨h, -⟩ | ⟨-, h⟩)
    · linarith
    · exact absurd h (not_lt.mpr hy.le)
  · intro h
    exact Or.inl ⟨by linarith, hy⟩

/-- The manuscript's uniqueness claim after eq:67: for `0 < φ < 1/2` and positive `N` there is
exactly one ratio `γ > 1` with `γ^N = (1 - φ)/φ`. -/
theorem exists_unique_gamma {φ : ℝ} {N : ℕ} (hφ : 0 < φ) (hφ1 : φ < 1 / 2) (hN : 0 < N) :
    ∃! γ : ℝ, 1 < γ ∧ γ ^ N = (1 - φ) / φ := by
  have hx : 0 ≤ (1 - φ) / φ := (div_pos (by linarith) hφ).le
  refine ⟨((1 - φ) / φ) ^ (1 / (N : ℝ)), ⟨?_, ?_⟩, ?_⟩
  · exact (one_lt_gamma_iff hφ (by linarith) hN).mpr hφ1
  · rw [one_div]
    exact Real.rpow_inv_natCast_pow hx hN.ne'
  · rintro γ' ⟨hγ', hpow⟩
    rw [one_div]
    have h2 : (((1 - φ) / φ) ^ ((N : ℝ)⁻¹)) ^ N = (1 - φ) / φ :=
      Real.rpow_inv_natCast_pow hx hN.ne'
    exact (pow_left_inj₀ (by linarith) (Real.rpow_nonneg hx _) hN.ne').mp (hpow.trans h2.symm)

/-- The grading ratio of eq:67, `γ = ((1 - φ)/φ)^{1/N}`, as a function of `φ` and `N`. -/
def gradingRatio (φ : ℝ) (N : ℕ) : ℝ := ((1 - φ) / φ) ^ (1 / (N : ℝ))

/-- The first segment length of eq:66a, `ℓ₁ = φ (γ - 1)/(γ^N - 1)`, evaluated at the ratio
`γ = gradingRatio φ N` of eq:67. -/
def firstLength (φ : ℝ) (N : ℕ) : ℝ :=
  φ * (gradingRatio φ N - 1) / (gradingRatio φ N ^ N - 1)

/-- For `0 < φ < 1/2` and positive `N`, the ratio of eq:67 satisfies `γ > 1`. -/
theorem one_lt_gradingRatio {φ : ℝ} {N : ℕ} (hφ : 0 < φ) (hφ1 : φ < 1 / 2) (hN : 0 < N) :
    1 < gradingRatio φ N :=
  (one_lt_gamma_iff hφ (by linarith) hN).mpr hφ1

/-- The ratio of eq:67 satisfies the quadratic-step identity `γ^N = (1 - φ)/φ`. -/
theorem gradingRatio_pow {φ : ℝ} {N : ℕ} (hφ : 0 < φ) (hφ1 : φ < 1) (hN : 0 < N) :
    gradingRatio φ N ^ N = (1 - φ) / φ := by
  unfold gradingRatio
  rw [one_div]
  exact Real.rpow_inv_natCast_pow (div_pos (by linarith) hφ).le hN.ne'

/-- Consistency of the manuscript's construction (eq:67 for `γ`, eq:66a for `ℓ₁`, eq:65a for
the remaining lengths): with `0 < φ < 1/2` and positive `N`, the first `N` lengths sum to `φ`
(eq:65b), all `2N` lengths sum to `1` (eq:65c), and every length `ℓ₁ γ^i` is positive. -/
theorem mesh_wellDefined {φ : ℝ} {N : ℕ} (hφ : 0 < φ) (hφ1 : φ < 1 / 2) (hN : 0 < N) :
    (∑ i ∈ Finset.range N, firstLength φ N * gradingRatio φ N ^ i = φ) ∧
    (∑ i ∈ Finset.range (2 * N), firstLength φ N * gradingRatio φ N ^ i = 1) ∧
    ∀ i : ℕ, 0 < firstLength φ N * gradingRatio φ N ^ i := by
  set γ := gradingRatio φ N with hγdef
  have hγ : 1 < γ := one_lt_gradingRatio hφ hφ1 hN
  have hγN : γ ^ N = (1 - φ) / φ := gradingRatio_pow hφ (by linarith) hN
  have hγ1 : γ - 1 ≠ 0 := sub_ne_zero.mpr hγ.ne'
  have hN1 : 1 < γ ^ N := one_lt_pow₀ hγ hN.ne'
  have hpow : γ ^ N - 1 ≠ 0 := sub_ne_zero.mpr hN1.ne'
  have hℓ : firstLength φ N = φ * (γ - 1) / (γ ^ N - 1) := rfl
  have ha : γ ^ N * φ = 1 - φ := (eq_div_iff hφ.ne').mp hγN
  refine ⟨?_, ?_, ?_⟩
  · rw [sum_geom_lengths _ _ hγ.ne', hℓ, div_mul_cancel₀ _ hpow, mul_div_cancel_right₀ _ hγ1]
  · rw [sum_geom_lengths _ _ hγ.ne', hℓ, div_eq_one_iff_eq hγ1, pow_mul', div_mul_eq_mul_div,
      div_eq_iff hpow]
    linear_combination (γ - 1) * (γ ^ N - 1) * ha
  · intro i
    rw [hℓ]
    exact mul_pos (div_pos (mul_pos hφ (sub_pos.mpr hγ)) (sub_pos.mpr hN1))
      (pow_pos (by linarith) i)

end FlowCell.Mesh

end
