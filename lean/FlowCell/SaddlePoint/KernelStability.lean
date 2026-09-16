import FlowCell.SaddlePoint.MixedSpaces
import FlowCell.SaddlePoint.Abstract

/-!
# Kernel stability of the frozen Kirchhoff block (SI Lemma S3)

This file proves Lemma S3 of the supplementary information
(`lem:discrete-kernel-stability`, `latex/supplementary_information.tex`): on the constraint
kernels `K_b` and `K_c` of the coupling forms `b` (`eq:42`) and `b_c` (`eq:bc-form`), the
frozen Kirchhoff block `a_{0,h}` (`eq:discrete-a0`) has trivial left kernel, hence a positive
inf-sup constant (`eq:kernel-stability-main` of `submission/manuscript_tipm.tex`).

The argument follows the SI proof verbatim:

1. `mem_kerB_bForm_iff` / `mem_kerC_bcForm_iff` unfold membership in the kernels into the
   gas and water constraints tested against single functions `N ∈ S_h^d`.
2. `inner_D_eq_zero_imp`: a member of `𝒳_{d-1}` that is `L²`-orthogonal to every derivative
   `N'` vanishes (choose `N' = P`).
3. `a0Form_kernel_condition`: the three SI steps (test with `q̂^P`, then with the Riesz-lifted
   `q̂^W`, then with the constant function and with `N' = Π`).
4. `a0Form_kernel_infsup`: the inf-sup constant, from the abstract `kernel_infsup`.
-/

namespace FlowCell.SaddlePoint

open scoped InnerProductSpace

variable {L S : Type*} [NormedAddCommGroup L] [InnerProductSpace ℝ L]
  [NormedAddCommGroup S] [InnerProductSpace ℝ S] [FiniteDimensional ℝ S]
  (M : MixedFESpaces L S) (Wt : FrozenWeights M) (c : ℝ)

/-! ### The constraint kernels in components -/

/-- Membership in `K_b` (SI `lem:discrete-kernel-stability`, definition of `K_b`) unfolded:
`q ∈ K_b` iff the gas constraint `-(V_P, N) + (P, N') = 0` and the water constraint
`-(V_Π, N) + (Π, N') - Θ N(1) = 0` hold for every `N ∈ S_h^d`. -/
theorem mem_kerB_bForm_iff (q : Qh M) :
    q ∈ kerB (bForm M) ↔
      (∀ N : S, -⟪(q.VP : L), M.ι N⟫_ℝ + ⟪(q.P : L), M.D N⟫_ℝ = 0) ∧
      (∀ N : S, -⟪(q.VPi : L), M.ι N⟫_ℝ + ⟪(q.Pi : L), M.D N⟫_ℝ - q.Θ * M.tr1 N = 0) := by
  rw [mem_kerB]
  constructor
  · intro h
    refine ⟨fun N => ?_, fun N => ?_⟩
    · simpa using h (Wh.mk N 0)
    · simpa using h (Wh.mk 0 N)
  · rintro ⟨h1, h2⟩ w
    rw [bForm_apply]
    have := h1 w.NN
    have := h2 w.NW
    linarith

/-- Membership in `K_c` (SI `lem:discrete-kernel-stability`, definition of `K_c`) unfolded:
`q' ∈ K_c` iff the `c`-weighted gas constraint `-(V_P, N) + (P, N') + c Θ N(1) = 0` and the
water constraint `-(V_Π, N) + (Π, N') - Θ N(1) = 0` hold for every `N ∈ S_h^d`.  Since
`b_c(w, q') = b(q', w) + c Θ' N^N(1)` (`eq:bc-form`), the `c`-weighted trace term is carried
by the gas test function `N^N`. -/
theorem mem_kerC_bcForm_iff (q' : Qh M) :
    q' ∈ kerC (bcForm M c) ↔
      (∀ N : S, -⟪(q'.VP : L), M.ι N⟫_ℝ + ⟪(q'.P : L), M.D N⟫_ℝ + c * q'.Θ * M.tr1 N = 0) ∧
      (∀ N : S, -⟪(q'.VPi : L), M.ι N⟫_ℝ + ⟪(q'.Pi : L), M.D N⟫_ℝ - q'.Θ * M.tr1 N = 0) := by
  rw [mem_kerC]
  constructor
  · intro h
    refine ⟨fun N => ?_, fun N => ?_⟩
    · simpa using h (Wh.mk N 0)
    · simpa using h (Wh.mk 0 N)
  · rintro ⟨h1, h2⟩ w
    rw [bcForm_apply]
    have := h1 w.NN
    have := h2 w.NW
    linarith

/-! ### Surjectivity of the derivative -/

/-- SI, proof of `lem:discrete-kernel-stability`: "every element of `𝒳_{d-1}` is the derivative
of some function in `S_h^d`", so a `P ∈ 𝒳_{d-1}` with `(P, N') = 0` for all `N` vanishes
(choose `N' = P`). -/
theorem inner_D_eq_zero_imp (P : M.Xdm1) (h : ∀ N : S, ⟪(P : L), M.D N⟫_ℝ = 0) : P = 0 := by
  obtain ⟨N, hN⟩ := M.exists_D_eq P
  have hPP := h N
  rw [hN] at hPP
  exact Submodule.coe_eq_zero.mp (inner_self_eq_zero.mp hPP)

/-- A square norm bounded above by zero vanishes (used to extract `V = 0` from coercivity). -/
theorem eq_zero_of_norm_sq_nonpos {E : Type*} [NormedAddCommGroup E] {V : E}
    (h : ‖V‖ ^ 2 ≤ 0) : V = 0 := by
  have h0 : ‖V‖ ^ 2 = 0 := le_antisymm h (sq_nonneg _)
  exact norm_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp h0)

/-! ### Lemma S3: trivial left kernel of `a_{0,h}` on `K_b × K_c` -/

/-- **SI Lemma S3 (`lem:discrete-kernel-stability`), kernel condition.** For every `c ∈ ℝ`, if
`q ∈ K_b` satisfies `a_{0,h}(q, q̂) = 0` for all `q̂ ∈ K_c`, then `q = 0`; i.e. the left kernel
of `a_{0,h}` on `K_b × K_c` is trivial.

The proof follows the SI: (1) test with `q̂^P = (P, 0, V_P, 0, 0) ∈ K_c` to get
`0 = r(P, P) + w_G(V_P, V_P) ≥ c_G ‖V_P‖²`, hence `V_P = 0`, and then `P = 0` from the gas
constraint with `N' = P`; (2) lift `N ↦ c Θ N(1)` to `G_Θ ∈ S_h^d` by the `L²` Riesz lift and
test with `q̂^W = (0, Π, G_Θ, V_Π, Θ) ∈ K_c` to get `0 = w_W(V_Π, V_Π) ≥ c_W ‖V_Π‖²`, hence
`V_Π = 0`; (3) the water constraint tested with the constant function gives `Θ = 0`, and with
`N' = Π` gives `Π = 0`. -/
theorem a0Form_kernel_condition :
    ∀ q ∈ kerB (bForm M), (∀ q' ∈ kerC (bcForm M c), a0Form M Wt q q' = 0) → q = 0 := by
  intro q hq ha
  obtain ⟨hgas, hwater⟩ := (mem_kerB_bForm_iff M q).mp hq
  -- Step 1: the test element `q̂^P = (P, 0, V_P, 0, 0)` lies in `K_c`.
  have hqP_mem : Qh.mk q.P 0 q.VP 0 0 ∈ kerC (bcForm M c) := by
    rw [mem_kerC_bcForm_iff]
    refine ⟨fun N => ?_, fun N => ?_⟩
    · simpa using hgas N
    · simp
  -- `0 = a_{0,h}(q, q̂^P) = r(P, P) + w_G(V_P, V_P)`.
  have h1 : Wt.r q.P q.P + Wt.wG q.VP q.VP = 0 := by
    simpa using ha _ hqP_mem
  -- Coercivity of the frozen gas weight gives `V_P = 0`.
  have hVP : q.VP = 0 := by
    refine eq_zero_of_norm_sq_nonpos ?_
    have h2 := Wt.wG_coercive q.VP
    have h3 := Wt.r_nonneg q.P
    have h4 : Wt.cG * ‖q.VP‖ ^ 2 ≤ Wt.cG * 0 := by rw [mul_zero]; linarith
    exact le_of_mul_le_mul_left h4 Wt.cG_pos
  -- The gas constraint now reads `(P, N') = 0` for all `N`; choosing `N' = P` gives `P = 0`.
  have hP : q.P = 0 := by
    refine inner_D_eq_zero_imp M q.P fun N => ?_
    have h := hgas N
    rw [hVP] at h
    simpa using h
  -- Step 2: the `L²` Riesz lift `G_Θ ∈ S_h^d` of the functional `N ↦ c Θ N(1)`.
  obtain ⟨G, hG⟩ := M.exists_L2_riesz ((c * q.Θ) • M.tr1)
  -- The test element `q̂^W = (0, Π, G_Θ, V_Π, Θ)` lies in `K_c`: the lift cancels the
  -- asymmetric trace term, and the water constraint is the one satisfied by `q`.
  have hqW_mem : Qh.mk 0 q.Pi (M.ιsub G) q.VPi q.Θ ∈ kerC (bcForm M c) := by
    rw [mem_kerC_bcForm_iff]
    refine ⟨fun N => ?_, fun N => ?_⟩
    · have hGN := hG N
      simp only [LinearMap.smul_apply, smul_eq_mul] at hGN
      simp only [Qh.VP_mk, Qh.P_mk, Qh.Θ_mk, MixedFESpaces.coe_ιsub, Submodule.coe_zero,
        inner_zero_left, add_zero, hGN]
      ring
    · simpa using hwater N
  -- Since `V_P = 0` and `P = 0`, `0 = a_{0,h}(q, q̂^W) = w_W(V_Π, V_Π)`.
  have h2 : Wt.wW q.VPi q.VPi = 0 := by
    have h := ha _ hqW_mem
    simp only [a0Form_apply, Qh.P_mk, Qh.VP_mk, Qh.VPi_mk, hVP, hP, map_zero,
      LinearMap.zero_apply, zero_add] at h
    exact h
  -- Coercivity of the frozen water weight gives `V_Π = 0`.
  have hVPi : q.VPi = 0 := by
    refine eq_zero_of_norm_sq_nonpos ?_
    have h3 := Wt.wW_coercive q.VPi
    have h4 : Wt.cW * ‖q.VPi‖ ^ 2 ≤ Wt.cW * 0 := by rw [mul_zero]; linarith
    exact le_of_mul_le_mul_left h4 Wt.cW_pos
  -- Step 3: the water constraint `(Π, N') - Θ N(1) = 0`, tested with the constant `1`,
  -- gives `Θ = 0`.
  have hΘ : q.Θ = 0 := by
    have h := hwater M.one
    rw [hVPi, M.D_one, M.tr1_one] at h
    simpa using h
  -- Then choosing `N' = Π` gives `Π = 0`.
  have hPi : q.Pi = 0 := by
    refine inner_D_eq_zero_imp M q.Pi fun N => ?_
    have h := hwater N
    rw [hVPi, hΘ] at h
    simpa using h
  exact Qh.ext (hP.trans Qh.P_zero.symm) (hPi.trans Qh.Pi_zero.symm) (hVP.trans Qh.VP_zero.symm)
    (hVPi.trans Qh.VPi_zero.symm) (hΘ.trans Qh.Θ_zero.symm)

/-! ### The kernel inf-sup constant `eq:kernel-stability-main` -/

/-- **SI Lemma S3 (`lem:discrete-kernel-stability`), conclusion**, in the `∀∃` form of
`eq:kernel-stability-main`: for every `c ∈ ℝ` there is `α_{c,h} > 0` such that every nonzero
`q ∈ K_b` admits a nonzero `q̂ ∈ K_c` with `α_{c,h} ‖q‖ ‖q̂‖ ≤ |a_{0,h}(q, q̂)|`.  This is the
abstract `kernel_infsup` (compactness of the unit sphere) applied to the trivial-left-kernel
statement `a0Form_kernel_condition`. -/
theorem a0Form_kernel_infsup :
    ∃ α > 0, ∀ q ∈ kerB (bForm M), q ≠ 0 →
      ∃ q' ∈ kerC (bcForm M c), q' ≠ 0 ∧ α * ‖q‖ * ‖q'‖ ≤ |a0Form M Wt q q'| :=
  kernel_infsup (a0Form M Wt) (bForm M) (bcForm M c) (a0Form_kernel_condition M Wt c)

end FlowCell.SaddlePoint
