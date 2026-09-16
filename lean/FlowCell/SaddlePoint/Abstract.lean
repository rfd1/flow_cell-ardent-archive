import Mathlib

/-!
# Abstract finite-dimensional generalized saddle-point theorem

This file proves, in finite dimensions, the "generalized saddle-point theorem" (Nicolaides 1982;
Boffi, Brezzi, Fortin 2013) that `submission/manuscript_tipm.tex` invokes to obtain
Theorem 1 (`thm:discrete-frozen-linearization`): unique solvability of the frozen linear
saddle-point problem `eqs:discrete-linearized` together with the stability bound
`eq:discrete-linearized-stability`. It also proves the three bridge facts used in the
supplementary proof of Lemma S3 (`lem:discrete-kernel-stability`, SI lines 1129-1139):

* the dimension count `dim K_b = dim K_c = dim Q - dim W` (`finrank_kerB`, `finrank_kerC`);
* a bilinear form with trivial left kernel has a positive inf-sup constant, obtained by
  compactness of the unit sphere (`exists_infSup_const_of_left_kernel_trivial`,
  `kernel_infsup` for the kernels `K_b × K_c`, i.e. `eq:kernel-stability-main`);
* the `∀∃` inf-sup form implies the displayed `inf sup` estimate (`infSup_ge_of_forall_exists`).

## Setting

`Q` and `W` are finite-dimensional real normed spaces (the discrete state and multiplier spaces
`Q_h`, `W_h`), and the bilinear forms are curried linear maps:
`a : Q →ₗ[ℝ] Q →ₗ[ℝ] ℝ` (the frozen form `a_{0,h}`), `b : Q →ₗ[ℝ] W →ₗ[ℝ] ℝ` (the constraint
form `b`) and `bc : W →ₗ[ℝ] Q →ₗ[ℝ] ℝ` (the adjoint constraint form `b_c`, `b_{ρ̄}` in the
main text). Every linear map between finite-dimensional spaces is continuous, so continuity
of the forms (Supplementary Section S3) is automatic here and does not appear as a hypothesis.

## Design note

Solvability (`saddle_point_solvable`) needs only the inf-sup condition for `b_c`
(`hbc`, injectivity of the transposed constraint map) and the kernel condition `hker`
(trivial left kernel of `a` on `K_b × K_c`); the inf-sup condition for `b` enters only the
dimension count `finrank_kerB`.
-/

namespace FlowCell.SaddlePoint

open Module

section Kernels

variable {Q W : Type*} [AddCommGroup Q] [Module ℝ Q] [AddCommGroup W] [Module ℝ W]

/-- The constraint kernel `K_b = {q : b(q, w) = 0 ∀ w}` of the manuscript
(`thm:discrete-frozen-linearization`, SI `lem:discrete-kernel-stability`), as the kernel of
the curried constraint map `q ↦ b(q, ·)`. -/
def kerB (b : Q →ₗ[ℝ] W →ₗ[ℝ] ℝ) : Submodule ℝ Q := LinearMap.ker b

/-- The adjoint constraint kernel `K_c = {q' : b_c(w, q') = 0 ∀ w}` of the manuscript
(`thm:discrete-frozen-linearization`, SI `lem:discrete-kernel-stability`), as the kernel of
the curried map `q' ↦ b_c(·, q')`. -/
def kerC (bc : W →ₗ[ℝ] Q →ₗ[ℝ] ℝ) : Submodule ℝ Q := LinearMap.ker bc.flip

@[simp]
theorem mem_kerB {b : Q →ₗ[ℝ] W →ₗ[ℝ] ℝ} {q : Q} : q ∈ kerB b ↔ ∀ w, b q w = 0 := by
  simp [kerB, LinearMap.ext_iff]

@[simp]
theorem mem_kerC {bc : W →ₗ[ℝ] Q →ₗ[ℝ] ℝ} {q : Q} : q ∈ kerC bc ↔ ∀ w, bc w q = 0 := by
  simp [kerC, LinearMap.ext_iff]

theorem kerB_eq_ker (b : Q →ₗ[ℝ] W →ₗ[ℝ] ℝ) : kerB b = LinearMap.ker b := rfl

theorem kerC_eq_kerB_flip (bc : W →ₗ[ℝ] Q →ₗ[ℝ] ℝ) : kerC bc = kerB bc.flip := rfl

end Kernels

variable {Q W : Type*} [NormedAddCommGroup Q] [NormedSpace ℝ Q] [FiniteDimensional ℝ Q]
  [NormedAddCommGroup W] [NormedSpace ℝ W] [FiniteDimensional ℝ W]

/-! ### The block operator and the generalized saddle-point theorem -/

/-- The frozen saddle-point operator `T (q, w) = (a(q, ·) + b_c(w, ·), b(q, ·))` of
`eqs:discrete-linearized`, as a linear map from `Q × W` into the product of the topological
duals `Q' × W'`. -/
noncomputable def blockMap (a : Q →ₗ[ℝ] Q →ₗ[ℝ] ℝ) (b : Q →ₗ[ℝ] W →ₗ[ℝ] ℝ)
    (bc : W →ₗ[ℝ] Q →ₗ[ℝ] ℝ) : Q × W →ₗ[ℝ] (Q →L[ℝ] ℝ) × (W →L[ℝ] ℝ) :=
  LinearMap.prod
    ((LinearMap.toContinuousLinearMap : (Q →ₗ[ℝ] ℝ) ≃ₗ[ℝ] (Q →L[ℝ] ℝ)).toLinearMap ∘ₗ
      (a ∘ₗ LinearMap.fst ℝ Q W + bc ∘ₗ LinearMap.snd ℝ Q W))
    ((LinearMap.toContinuousLinearMap : (W →ₗ[ℝ] ℝ) ≃ₗ[ℝ] (W →L[ℝ] ℝ)).toLinearMap ∘ₗ
      (b ∘ₗ LinearMap.fst ℝ Q W))

variable (a : Q →ₗ[ℝ] Q →ₗ[ℝ] ℝ) (b : Q →ₗ[ℝ] W →ₗ[ℝ] ℝ) (bc : W →ₗ[ℝ] Q →ₗ[ℝ] ℝ)

@[simp]
theorem blockMap_apply_fst (p : Q × W) (q' : Q) :
    (blockMap a b bc p).1 q' = a p.1 q' + bc p.2 q' := rfl

@[simp]
theorem blockMap_apply_snd (p : Q × W) (w' : W) :
    (blockMap a b bc p).2 w' = b p.1 w' := rfl

/-- `T p = (L, R)` is exactly the frozen linear problem `eqs:discrete-linearized` with data
`(L, R)`. -/
theorem blockMap_eq_iff (p : Q × W) (L : Q →L[ℝ] ℝ) (R : W →L[ℝ] ℝ) :
    blockMap a b bc p = (L, R) ↔
      (∀ q', a p.1 q' + bc p.2 q' = L q') ∧ ∀ w', b p.1 w' = R w' := by
  rw [Prod.ext_iff]
  simp only [ContinuousLinearMap.ext_iff, blockMap_apply_fst, blockMap_apply_snd]

variable {a b bc}

/-- Injectivity of the block operator: the inf-sup condition for `b_c` (in the form
"`b_c(w, ·) = 0` forces `w = 0`") and the kernel condition (trivial left kernel of `a` on
`K_b × K_c`, `eq:kernel-stability-main`) leave only the trivial solution of the homogeneous
problem. -/
theorem blockMap_injective (hbc : ∀ w, (∀ q, bc w q = 0) → w = 0)
    (hker : ∀ q ∈ kerB b, (∀ q' ∈ kerC bc, a q q' = 0) → q = 0) :
    Function.Injective (blockMap a b bc) := by
  rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
  intro p hp
  have h := (blockMap_eq_iff a b bc p 0 0).1 (by rw [hp, Prod.mk_zero_zero])
  have hq : p.1 ∈ kerB b := mem_kerB.2 (by simpa using h.2)
  have hq0 : p.1 = 0 := by
    refine hker p.1 hq fun q' hq' => ?_
    have h1 := h.1 q'
    rw [mem_kerC.1 hq' p.2] at h1
    simpa using h1
  have hw0 : p.2 = 0 := by
    refine hbc p.2 fun q => ?_
    have h1 := h.1 q
    rw [hq0] at h1
    simpa using h1
  exact Prod.ext hq0 hw0

/-- Dimension count for the block operator: `dim (Q' × W') = dim (Q × W)`. -/
theorem finrank_dual_prod :
    finrank ℝ ((Q →L[ℝ] ℝ) × (W →L[ℝ] ℝ)) = finrank ℝ (Q × W) := by
  rw [Module.finrank_prod, Module.finrank_prod,
    ← (LinearMap.toContinuousLinearMap : Module.Dual ℝ Q ≃ₗ[ℝ] (Q →L[ℝ] ℝ)).finrank_eq,
    ← (LinearMap.toContinuousLinearMap : Module.Dual ℝ W ≃ₗ[ℝ] (W →L[ℝ] ℝ)).finrank_eq,
    Subspace.dual_finrank_eq, Subspace.dual_finrank_eq]

/-- The block operator is bijective (injective plus equal dimensions). -/
theorem blockMap_bijective (hbc : ∀ w, (∀ q, bc w q = 0) → w = 0)
    (hker : ∀ q ∈ kerB b, (∀ q' ∈ kerC bc, a q q' = 0) → q = 0) :
    Function.Bijective (blockMap a b bc) :=
  ⟨blockMap_injective hbc hker,
    (LinearMap.injective_iff_surjective_of_finrank_eq_finrank finrank_dual_prod.symm).1
      (blockMap_injective hbc hker)⟩

/-- The block operator as a continuous linear equivalence `Q × W ≃L[ℝ] Q' × W'`. -/
noncomputable def blockEquiv (hbc : ∀ w, (∀ q, bc w q = 0) → w = 0)
    (hker : ∀ q ∈ kerB b, (∀ q' ∈ kerC bc, a q q' = 0) → q = 0) :
    (Q × W) ≃L[ℝ] (Q →L[ℝ] ℝ) × (W →L[ℝ] ℝ) :=
  (LinearEquiv.ofBijective (blockMap a b bc) (blockMap_bijective hbc hker)).toContinuousLinearEquiv

theorem blockEquiv_apply (hbc : ∀ w, (∀ q, bc w q = 0) → w = 0)
    (hker : ∀ q ∈ kerB b, (∀ q' ∈ kerC bc, a q q' = 0) → q = 0) (p : Q × W) :
    blockEquiv hbc hker p = blockMap a b bc p := rfl

/-- **Finite-dimensional generalized saddle-point theorem** (Nicolaides 1982; Boffi, Brezzi,
Fortin 2013), the abstract result behind Theorem 1 (`thm:discrete-frozen-linearization`).

Under the inf-sup condition for `b_c` (`hbc`: `b_c(w, ·) = 0` only for `w = 0`) and the kernel
condition (`hker`: the left kernel of `a` on `K_b × K_c` is trivial, the content of
`eq:kernel-stability-main`), the frozen linear problem `eqs:discrete-linearized`

  `a(q, q') + b_c(w, q') = L(q')  ∀ q'`,  `b(q, w') = R(w')  ∀ w'`

has exactly one solution `(q, w)` for every right-hand side `(L, R) ∈ Q' × W'`, and the
solution obeys the stability bound `eq:discrete-linearized-stability`
`‖q‖ + ‖w‖ ≤ C (‖L‖ + ‖R‖)` with a constant `C` independent of `(L, R)`. -/
theorem saddle_point_solvable (a : Q →ₗ[ℝ] Q →ₗ[ℝ] ℝ) (b : Q →ₗ[ℝ] W →ₗ[ℝ] ℝ)
    (bc : W →ₗ[ℝ] Q →ₗ[ℝ] ℝ)
    (hbc : ∀ w, (∀ q, bc w q = 0) → w = 0)
    (hker : ∀ q ∈ kerB b, (∀ q' ∈ kerC bc, a q q' = 0) → q = 0) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (L : Q →L[ℝ] ℝ) (R : W →L[ℝ] ℝ),
      (∃! p : Q × W, (∀ q', a p.1 q' + bc p.2 q' = L q') ∧ ∀ w', b p.1 w' = R w') ∧
      ∀ p : Q × W, (∀ q', a p.1 q' + bc p.2 q' = L q') → (∀ w', b p.1 w' = R w') →
        ‖p.1‖ + ‖p.2‖ ≤ C * (‖L‖ + ‖R‖) := by
  let e := blockEquiv hbc hker
  let einv : ((Q →L[ℝ] ℝ) × (W →L[ℝ] ℝ)) →L[ℝ] Q × W := e.symm
  refine ⟨2 * ‖einv‖, by positivity, fun L R => ?_⟩
  have key : ∀ p : Q × W, e p = (L, R) ↔
      (∀ q', a p.1 q' + bc p.2 q' = L q') ∧ ∀ w', b p.1 w' = R w' :=
    fun p => blockMap_eq_iff a b bc p L R
  refine ⟨(existsUnique_congr key).1 (e.bijective.existsUnique (L, R)), fun p h1 h2 => ?_⟩
  have hp : p = einv (L, R) := by
    show p = e.symm (L, R)
    exact (ContinuousLinearEquiv.eq_symm_apply e).2 ((key p).2 ⟨h1, h2⟩)
  have hLR : ‖((L, R) : (Q →L[ℝ] ℝ) × (W →L[ℝ] ℝ))‖ ≤ ‖L‖ + ‖R‖ := by
    rw [Prod.norm_def]
    exact max_le (le_add_of_nonneg_right (norm_nonneg _)) (le_add_of_nonneg_left (norm_nonneg _))
  calc ‖p.1‖ + ‖p.2‖ ≤ ‖p‖ + ‖p‖ := add_le_add (norm_fst_le p) (norm_snd_le p)
    _ = 2 * ‖p‖ := by ring
    _ ≤ 2 * (‖einv‖ * ‖((L, R) : (Q →L[ℝ] ℝ) × (W →L[ℝ] ℝ))‖) := by
        gcongr
        rw [hp]
        exact einv.le_opNorm (L, R)
    _ ≤ 2 * (‖einv‖ * (‖L‖ + ‖R‖)) := by gcongr
    _ = 2 * ‖einv‖ * (‖L‖ + ‖R‖) := by ring

/-! ### Bridge lemma (b): compactness gives a positive inf-sup constant -/

/-- **Compactness of the unit sphere gives a positive inf-sup constant** (SI lines 1137-1139,
proof of `lem:discrete-kernel-stability`). If the bilinear form `B` on `V × V'` has trivial
left kernel, there is `α > 0` such that every `v` admits a nonzero `v'` with
`α ‖v‖ ‖v'‖ ≤ |B(v, v')|`; in particular
`inf_{v ≠ 0} sup_{v' ≠ 0} |B(v, v')| / (‖v‖ ‖v'‖) ≥ α`.

The proof combines two compactness facts: the injective linear map `v ↦ B(v, ·) ∈ V'*` on a
finite-dimensional space is bounded below (`LinearMap.exists_antilipschitzWith`, proved in
Mathlib via compactness), and the operator norm of `B(v, ·)` is attained on the unit sphere of
`V'` (`isCompact_sphere`, extreme value theorem). -/
theorem exists_infSup_const_of_left_kernel_trivial {V V' : Type*}
    [NormedAddCommGroup V] [NormedSpace ℝ V] [FiniteDimensional ℝ V]
    [NormedAddCommGroup V'] [NormedSpace ℝ V'] [FiniteDimensional ℝ V'] [Nontrivial V']
    (B : V →ₗ[ℝ] V' →ₗ[ℝ] ℝ) (hB : ∀ v, (∀ v', B v v' = 0) → v = 0) :
    ∃ α > 0, ∀ v, ∃ v', v' ≠ 0 ∧ α * ‖v‖ * ‖v'‖ ≤ |B v v'| := by
  -- `B` as a linear map into the topological dual of `V'`
  let B' : V →ₗ[ℝ] (V' →L[ℝ] ℝ) :=
    (LinearMap.toContinuousLinearMap : (V' →ₗ[ℝ] ℝ) ≃ₗ[ℝ] (V' →L[ℝ] ℝ)).toLinearMap ∘ₗ B
  have hB'apply : ∀ v v', B' v v' = B v v' := fun v v' => rfl
  have hker : LinearMap.ker B' = ⊥ := by
    rw [LinearMap.ker_eq_bot']
    intro v hv
    refine hB v fun v' => ?_
    rw [← hB'apply, hv]
    rfl
  obtain ⟨K, hK, hanti⟩ := B'.exists_antilipschitzWith hker
  have hKpos : (0 : ℝ) < K := by exact_mod_cast hK
  refine ⟨(K : ℝ)⁻¹, inv_pos.2 hKpos, fun v => ?_⟩
  -- `B'` is bounded below: `‖v‖ ≤ K ‖B' v‖`
  have hbelow : ‖v‖ ≤ K * ‖B' v‖ := by
    have h := hanti.le_mul_dist v 0
    simpa [dist_zero_right] using h
  -- the operator norm of `B' v` is attained on the unit sphere of `V'`
  obtain ⟨v₀, hv₀, hmax⟩ := (isCompact_sphere (0 : V') 1).exists_isMaxOn
    (NormedSpace.sphere_nonempty.mpr zero_le_one)
    (f := fun v' => |B v v'|) (continuous_abs.comp (B' v).continuous).continuousOn
  rw [mem_sphere_zero_iff_norm] at hv₀
  have hnorm : ‖B' v‖ ≤ |B v v₀| := by
    refine ContinuousLinearMap.opNorm_le_of_unit_norm (abs_nonneg _) fun x hx => ?_
    have := hmax (mem_sphere_zero_iff_norm.mpr hx)
    simpa [hB'apply, Real.norm_eq_abs] using this
  refine ⟨v₀, fun h0 => by simp [h0] at hv₀, ?_⟩
  rw [hv₀, mul_one]
  calc (K : ℝ)⁻¹ * ‖v‖ ≤ (K : ℝ)⁻¹ * (K * ‖B' v‖) := by gcongr
    _ = ‖B' v‖ := by field_simp
    _ ≤ |B v v₀| := hnorm

/-! ### `eq:kernel-stability-main`: the kernel inf-sup estimate -/

omit [FiniteDimensional ℝ W] in
/-- **Kernel inf-sup estimate** `eq:kernel-stability-main` (SI `lem:discrete-kernel-stability`)
in `∀∃` form: if the left kernel of `a` on `K_b × K_c` is trivial, there is `α > 0` such that
every nonzero `q ∈ K_b` admits a nonzero `q' ∈ K_c` with `α ‖q‖ ‖q'‖ ≤ |a(q, q')|`.
This is bridge lemma (b) applied to the restriction of `a` to `K_b × K_c`; when `K_c = ⊥`
the kernel condition forces `K_b = ⊥` and the statement is vacuous. -/
theorem kernel_infsup (a : Q →ₗ[ℝ] Q →ₗ[ℝ] ℝ) (b : Q →ₗ[ℝ] W →ₗ[ℝ] ℝ)
    (bc : W →ₗ[ℝ] Q →ₗ[ℝ] ℝ)
    (hker : ∀ q ∈ kerB b, (∀ q' ∈ kerC bc, a q q' = 0) → q = 0) :
    ∃ α > 0, ∀ q ∈ kerB b, q ≠ 0 → ∃ q' ∈ kerC bc, q' ≠ 0 ∧ α * ‖q‖ * ‖q'‖ ≤ |a q q'| := by
  by_cases hC : kerC bc = ⊥
  · refine ⟨1, one_pos, fun q hq hq0 => absurd (hker q hq fun q' hq' => ?_) hq0⟩
    rw [hC, Submodule.mem_bot] at hq'
    simp [hq']
  · have : Nontrivial (kerC bc) := Submodule.nontrivial_iff_ne_bot.mpr hC
    let B : kerB b →ₗ[ℝ] kerC bc →ₗ[ℝ] ℝ := a.compl₁₂ (kerB b).subtype (kerC bc).subtype
    have hB : ∀ v, (∀ v', B v v' = 0) → v = 0 := by
      intro v hv
      exact Subtype.ext (hker v v.2 fun q' hq' => hv ⟨q', hq'⟩)
    obtain ⟨α, hα, h⟩ := exists_infSup_const_of_left_kernel_trivial B hB
    refine ⟨α, hα, fun q hq _ => ?_⟩
    obtain ⟨v', hv', hle⟩ := h ⟨q, hq⟩
    refine ⟨v', v'.2, fun h0 => hv' (Subtype.ext h0), ?_⟩
    simpa [B] using hle

/-! ### Bridge lemma (a): from the `∀∃` form to the displayed `inf sup` -/

/-- **The `∀∃` inf-sup form implies the displayed inf-sup estimate.** If every nonzero `w`
admits a nonzero `q` with `β ‖q‖ ‖w‖ ≤ b(q, w)`, then for every nonzero `w`
`β ≤ sup_{q ≠ 0} b(q, w) / (‖q‖ ‖w‖)`, the supremum being taken over the subtype
`{q // q ≠ 0}` (the norm of `q` is written `‖(q : Q)‖` there).
The range is bounded above because `b` is continuous in finite dimensions. -/
theorem infSup_ge_of_forall_exists (b : Q →ₗ[ℝ] W →ₗ[ℝ] ℝ) {β : ℝ}
    (h : ∀ w, w ≠ 0 → ∃ q, q ≠ 0 ∧ β * ‖q‖ * ‖w‖ ≤ b q w) :
    ∀ w, w ≠ 0 → β ≤ ⨆ q : {q : Q // q ≠ 0}, b q w / (‖(q : Q)‖ * ‖w‖) := by
  intro w hw
  obtain ⟨q, hq, hle⟩ := h w hw
  -- `b` as a continuous bilinear map, to bound the range of the supremum
  let B' : Q →L[ℝ] W →L[ℝ] ℝ := LinearMap.toContinuousLinearMap
    ((LinearMap.toContinuousLinearMap : (W →ₗ[ℝ] ℝ) ≃ₗ[ℝ] (W →L[ℝ] ℝ)).toLinearMap ∘ₗ b)
  have hB'apply : ∀ q w, B' q w = b q w := fun q w => rfl
  have hbdd : BddAbove (Set.range fun q : {q : Q // q ≠ 0} => b q w / (‖(q : Q)‖ * ‖w‖)) := by
    refine ⟨‖B'‖, ?_⟩
    rintro _ ⟨q, rfl⟩
    have hpos : 0 < ‖(q : Q)‖ * ‖w‖ := mul_pos (norm_pos_iff.mpr q.2) (norm_pos_iff.mpr hw)
    rw [div_le_iff₀ hpos]
    calc b q w ≤ |b q w| := le_abs_self _
      _ = ‖B' q w‖ := by rw [hB'apply, Real.norm_eq_abs]
      _ ≤ ‖B'‖ * ‖(q : Q)‖ * ‖w‖ := B'.le_opNorm₂ q w
      _ = ‖B'‖ * (‖(q : Q)‖ * ‖w‖) := by ring
  refine le_trans ?_ (le_ciSup hbdd ⟨q, hq⟩)
  have hpos : 0 < ‖q‖ * ‖w‖ := mul_pos (norm_pos_iff.mpr hq) (norm_pos_iff.mpr hw)
  rw [le_div_iff₀ hpos]
  linarith [hle]

/-! ### Bridge lemma (c): the dimension count -/

/-- **Dimension count for `K_b`** (SI lines 1132-1136): if the constraint map of `b` has full
rank `dim W` (`hb`: `b(·, w) = 0` only for `w = 0`, the inf-sup condition for `b`), then
`dim K_b + dim W = dim Q`. Proof: `q ↦ b(q, ·)` is surjective onto `W'` because its dual map
is injective (`LinearMap.dualMap_injective_iff`), and rank-nullity. -/
theorem finrank_kerB (b : Q →ₗ[ℝ] W →ₗ[ℝ] ℝ) (hb : ∀ w, (∀ q, b q w = 0) → w = 0) :
    finrank ℝ (kerB b) + finrank ℝ W = finrank ℝ Q := by
  have hsurj : Function.Surjective b := by
    rw [← LinearMap.dualMap_injective_iff, ← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    intro φ hφ
    obtain ⟨w, rfl⟩ := (Module.evalEquiv ℝ W).surjective φ
    rw [LinearEquiv.map_eq_zero_iff]
    refine hb w fun q => ?_
    have h := LinearMap.congr_fun hφ q
    simpa using h
  have h := LinearMap.finrank_range_add_finrank_ker b
  rw [LinearMap.range_eq_top.mpr hsurj, finrank_top, Subspace.dual_finrank_eq] at h
  rw [add_comm]
  exact h

/-- **Dimension count for `K_c`** (SI lines 1132-1136): if the constraint map of `b_c` has
full rank `dim W` (`hbc`, the inf-sup condition for `b_c`), then `dim K_c + dim W = dim Q`.
This is `finrank_kerB` for the flipped form `b_c(·, ·)ᵀ`. -/
theorem finrank_kerC (bc : W →ₗ[ℝ] Q →ₗ[ℝ] ℝ) (hbc : ∀ w, (∀ q, bc w q = 0) → w = 0) :
    finrank ℝ (kerC bc) + finrank ℝ W = finrank ℝ Q :=
  finrank_kerB bc.flip fun w hw => hbc w hw

/-- Under both inf-sup conditions the two kernels have the same dimension
`dim Q - dim W` (SI line 1135). -/
theorem finrank_kerB_eq_finrank_kerC (b : Q →ₗ[ℝ] W →ₗ[ℝ] ℝ) (bc : W →ₗ[ℝ] Q →ₗ[ℝ] ℝ)
    (hb : ∀ w, (∀ q, b q w = 0) → w = 0) (hbc : ∀ w, (∀ q, bc w q = 0) → w = 0) :
    finrank ℝ (kerB b) = finrank ℝ (kerC bc) := by
  have h1 := finrank_kerB b hb
  have h2 := finrank_kerC bc hbc
  omega

end FlowCell.SaddlePoint
