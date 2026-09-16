import Mathlib

/-!
# Mixed finite-element spaces of the frozen Kirchhoff saddle-point problem

This file sets up, abstractly, the discrete spaces and bilinear forms of the manuscript
(`submission/manuscript_tipm.tex`: the paragraph "Discrete spaces" before `eq:42`, and
`eq:42`, `eq:bc-form`, `eq:discrete-a0`) that the SI uses in `lem:discrete-b-infsup` and
`lem:discrete-kernel-stability` (`latex/supplementary_information.tex`).

The SI proofs use only a handful of facts about the concrete spaces
`S_h^d ⊆ H¹(0,1)` (continuous piecewise polynomials) and `𝒳_d ⊆ L²(0,1)` (discontinuous
piecewise polynomials):

* derivatives of `S_h^d` lie in `𝒳_{d-1}`, and every element of `𝒳_{d-1}` is such a derivative;
* constants belong to `S_h^d` (derivative `0`, outlet trace `1`);
* `S_h^d ⊆ 𝒳_d`;
* the `L²` pairing on `S_h^d` is nondegenerate (Riesz lift);
* the frozen weights are bounded below by positive constants, the reaction weight is nonnegative.

Accordingly `MixedFESpaces L S` packages exactly these facts: `S` plays the role of `S_h^d`,
and its inner product *is* the `H¹` inner product (`MixedFESpaces.h1`); the `L²` pairing is
supplied by an injective embedding `ι` into an ambient real inner product space `L` (the role
of `L²(0,1)`), in which `𝒳_{d-1}` and `𝒳_d` are finite-dimensional submodules.

The product spaces `W_h = S_h^d × S_h^d` and `Q_h = 𝒳_{d-1}² × 𝒳_d² × ℝ` carry the paper's
ℓ²-type product norms, which is exactly what `WithLp 2` provides.
-/

namespace FlowCell.SaddlePoint

open scoped InnerProductSpace

/-- The abstract data of the discrete spaces `S_h^d`, `𝒳_{d-1}`, `𝒳_d` of the manuscript
(paragraph "Discrete spaces" before `eq:42`).  `S` is `S_h^d` with the `H¹` inner product,
`L` is the ambient `L²` space, `ι : S → L` is the inclusion `S_h^d ⊆ L²`, `D : S → L` is the
derivative, `one` is the constant function `1`, and `tr1` is the point trace at the outlet
`y = 1`. -/
structure MixedFESpaces (L S : Type*) [NormedAddCommGroup L] [InnerProductSpace ℝ L]
    [NormedAddCommGroup S] [InnerProductSpace ℝ S] [FiniteDimensional ℝ S] where
  /-- `𝒳_{d-1}`, the space of derivatives of `S_h^d`. -/
  Xdm1 : Submodule ℝ L
  /-- `𝒳_d`, the discontinuous space containing `S_h^d`. -/
  Xd : Submodule ℝ L
  /-- `𝒳_{d-1}` is finite-dimensional. -/
  finXdm1 : FiniteDimensional ℝ Xdm1
  /-- `𝒳_d` is finite-dimensional. -/
  finXd : FiniteDimensional ℝ Xd
  /-- The inclusion `S_h^d ⊆ L²`. -/
  ι : S →ₗ[ℝ] L
  /-- The derivative `N ↦ N'`. -/
  D : S →ₗ[ℝ] L
  ι_inj : Function.Injective ι
  /-- `S_h^d ⊆ 𝒳_d`. -/
  ι_mem : ∀ u, ι u ∈ Xd
  /-- Derivatives of `S_h^d` lie in `𝒳_{d-1}` and exhaust it. -/
  D_range : LinearMap.range D = Xdm1
  /-- The inner product of `S` is the `H¹` inner product. -/
  h1 : ∀ u v : S, ⟪u, v⟫_ℝ = ⟪ι u, ι v⟫_ℝ + ⟪D u, D v⟫_ℝ
  /-- The constant function `1 ∈ S_h^d`. -/
  one : S
  D_one : D one = 0
  /-- The point trace `N ↦ N(1)` at the outlet. -/
  tr1 : S →ₗ[ℝ] ℝ
  tr1_one : tr1 one = 1

variable {L S : Type*} [NormedAddCommGroup L] [InnerProductSpace ℝ L]
  [NormedAddCommGroup S] [InnerProductSpace ℝ S] [FiniteDimensional ℝ S]

namespace MixedFESpaces

variable (M : MixedFESpaces L S)

instance : FiniteDimensional ℝ M.Xdm1 := M.finXdm1
instance : FiniteDimensional ℝ M.Xd := M.finXd

/-- Derivatives of `S_h^d` lie in `𝒳_{d-1}`. -/
theorem D_mem (u : S) : M.D u ∈ M.Xdm1 := M.D_range ▸ LinearMap.mem_range_self M.D u

/-- Every element of `𝒳_{d-1}` is the derivative of some element of `S_h^d`. -/
theorem exists_D_eq (p : M.Xdm1) : ∃ u : S, M.D u = p := by
  have hp : (p : L) ∈ LinearMap.range M.D := by rw [M.D_range]; exact p.2
  exact LinearMap.mem_range.mp hp

/-- The derivative `N ↦ N'` as a linear map into `𝒳_{d-1}`. -/
def Dsub : S →ₗ[ℝ] M.Xdm1 := M.D.codRestrict M.Xdm1 M.D_mem

/-- The inclusion `S_h^d ⊆ 𝒳_d` as a linear map into `𝒳_d`. -/
def ιsub : S →ₗ[ℝ] M.Xd := M.ι.codRestrict M.Xd M.ι_mem

@[simp] theorem coe_Dsub (u : S) : (M.Dsub u : L) = M.D u := rfl

@[simp] theorem coe_ιsub (u : S) : (M.ιsub u : L) = M.ι u := rfl

@[simp] theorem norm_Dsub (u : S) : ‖M.Dsub u‖ = ‖M.D u‖ := rfl

@[simp] theorem norm_ιsub (u : S) : ‖M.ιsub u‖ = ‖M.ι u‖ := rfl

@[simp] theorem inner_Dsub (u v : S) : ⟪M.Dsub u, M.Dsub v⟫_ℝ = ⟪M.D u, M.D v⟫_ℝ := rfl

@[simp] theorem inner_ιsub (u v : S) : ⟪M.ιsub u, M.ιsub v⟫_ℝ = ⟪M.ι u, M.ι v⟫_ℝ := rfl

/-- The `H¹` norm: `‖u‖²_{H¹} = ‖u‖²_{L²} + ‖u'‖²_{L²}` (manuscript, norm of `W_h`). -/
theorem norm_sq_H1 (u : S) : ‖u‖ ^ 2 = ‖M.ι u‖ ^ 2 + ‖M.D u‖ ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq,
    ← real_inner_self_eq_norm_sq, M.h1]

end MixedFESpaces

/-- `Q_h = 𝒳_{d-1}² × 𝒳_d² × ℝ` with the norm
`‖q‖² = ‖P‖² + ‖Π‖² + ‖V_P‖² + ‖V_Π‖² + |Θ|²` (manuscript, norm of `Q_h`), realised as a nested
`WithLp 2` product `(P, (Π, (V_P, (V_Π, Θ))))`. -/
abbrev Qh (M : MixedFESpaces L S) : Type _ :=
  WithLp 2 (M.Xdm1 × WithLp 2 (M.Xdm1 × WithLp 2 (M.Xd × WithLp 2 (M.Xd × ℝ))))

/-- `W_h = S_h^d × S_h^d` with the norm `‖w‖² = ‖N^N‖²_{H¹} + ‖N^W‖²_{H¹}` (manuscript, norm of
`W_h`), realised as the `WithLp 2` product. -/
abbrev Wh (S : Type*) : Type _ := WithLp 2 (S × S)

/-! ### The space `W_h` -/

namespace Wh

section basic
variable {S : Type*}

/-- Assemble `w = (N^N, N^W) ∈ W_h`. -/
def mk (NN NW : S) : Wh S := WithLp.toLp 2 (NN, NW)

/-- The gas-side component `N^N` of `w ∈ W_h`. -/
def NN (w : Wh S) : S := (WithLp.ofLp w).1

/-- The water-side component `N^W` of `w ∈ W_h`. -/
def NW (w : Wh S) : S := (WithLp.ofLp w).2

@[simp] theorem NN_mk (NN NW : S) : (mk NN NW).NN = NN := rfl
@[simp] theorem NW_mk (NN NW : S) : (mk NN NW).NW = NW := rfl

@[simp] theorem mk_eta (w : Wh S) : mk w.NN w.NW = w := rfl

theorem ext {w w' : Wh S} (hNN : w.NN = w'.NN) (hNW : w.NW = w'.NW) : w = w' := by
  rw [← mk_eta w, ← mk_eta w', hNN, hNW]

theorem ext_iff {w w' : Wh S} : w = w' ↔ w.NN = w'.NN ∧ w.NW = w'.NW :=
  ⟨fun h => by rw [h]; exact ⟨rfl, rfl⟩, fun h => ext h.1 h.2⟩

end basic

section group
variable {S : Type*} [NormedAddCommGroup S]

@[simp] theorem NN_zero : (0 : Wh S).NN = 0 := rfl
@[simp] theorem NW_zero : (0 : Wh S).NW = 0 := rfl
@[simp] theorem NN_add (w w' : Wh S) : (w + w').NN = w.NN + w'.NN := rfl
@[simp] theorem NW_add (w w' : Wh S) : (w + w').NW = w.NW + w'.NW := rfl
@[simp] theorem NN_neg (w : Wh S) : (-w).NN = -w.NN := rfl
@[simp] theorem NW_neg (w : Wh S) : (-w).NW = -w.NW := rfl
@[simp] theorem NN_sub (w w' : Wh S) : (w - w').NN = w.NN - w'.NN := rfl
@[simp] theorem NW_sub (w w' : Wh S) : (w - w').NW = w.NW - w'.NW := rfl

@[simp] theorem mk_zero : (mk 0 0 : Wh S) = 0 := rfl
@[simp] theorem mk_add (NN NW NN' NW' : S) : mk NN NW + mk NN' NW' = mk (NN + NN') (NW + NW') := rfl
@[simp] theorem mk_neg (NN NW : S) : -mk NN NW = mk (-NN) (-NW) := rfl
@[simp] theorem mk_sub (NN NW NN' NW' : S) : mk NN NW - mk NN' NW' = mk (NN - NN') (NW - NW') := rfl

/-- The norm of `W_h`: `‖w‖² = ‖N^N‖²_{H¹} + ‖N^W‖²_{H¹}`. -/
theorem norm_sq (w : Wh S) : ‖w‖ ^ 2 = ‖w.NN‖ ^ 2 + ‖w.NW‖ ^ 2 :=
  WithLp.prod_norm_sq_eq_of_L2 w

theorem norm_sq_mk (NN NW : S) : ‖mk NN NW‖ ^ 2 = ‖NN‖ ^ 2 + ‖NW‖ ^ 2 :=
  norm_sq (mk NN NW)

end group

section inner
variable {S : Type*} [NormedAddCommGroup S] [InnerProductSpace ℝ S]

@[simp] theorem NN_smul (c : ℝ) (w : Wh S) : (c • w).NN = c • w.NN := rfl
@[simp] theorem NW_smul (c : ℝ) (w : Wh S) : (c • w).NW = c • w.NW := rfl
@[simp] theorem mk_smul (c : ℝ) (NN NW : S) : c • mk NN NW = mk (c • NN) (c • NW) := rfl

/-- `N^N` as a linear map `W_h → S_h^d`. -/
def NNₗ : Wh S →ₗ[ℝ] S := WithLp.fstₗ 2 ℝ S S

/-- `N^W` as a linear map `W_h → S_h^d`. -/
def NWₗ : Wh S →ₗ[ℝ] S := WithLp.sndₗ 2 ℝ S S

@[simp] theorem NNₗ_apply (w : Wh S) : NNₗ w = w.NN := rfl
@[simp] theorem NWₗ_apply (w : Wh S) : NWₗ w = w.NW := rfl

/-- The inner product of `W_h` in components. -/
theorem inner_apply (w w' : Wh S) : ⟪w, w'⟫_ℝ = ⟪w.NN, w'.NN⟫_ℝ + ⟪w.NW, w'.NW⟫_ℝ := rfl

theorem inner_mk_mk (NN NW NN' NW' : S) :
    ⟪mk NN NW, mk NN' NW'⟫_ℝ = ⟪NN, NN'⟫_ℝ + ⟪NW, NW'⟫_ℝ := rfl

end inner

end Wh

instance : FiniteDimensional ℝ (Wh S) := inferInstance

/-- `dim W_h = 2 dim S_h^d`. -/
theorem Wh.finrank : Module.finrank ℝ (Wh S) = 2 * Module.finrank ℝ S := by
  rw [(WithLp.linearEquiv 2 ℝ (S × S)).finrank_eq, Module.finrank_prod]; ring

/-! ### The space `Q_h` -/

namespace Qh

variable {M : MixedFESpaces L S}

/-- Assemble `q = (P, Π, V_P, V_Π, Θ) ∈ Q_h`. -/
def mk (P Pi : M.Xdm1) (VP VPi : M.Xd) (Θ : ℝ) : Qh M :=
  WithLp.toLp 2 (P, WithLp.toLp 2 (Pi, WithLp.toLp 2 (VP, WithLp.toLp 2 (VPi, Θ))))

/-- The gas pressure component `P ∈ 𝒳_{d-1}` of `q ∈ Q_h`. -/
def P (q : Qh M) : M.Xdm1 := (WithLp.ofLp q).1

/-- The water pressure component `Π ∈ 𝒳_{d-1}` of `q ∈ Q_h`. -/
def Pi (q : Qh M) : M.Xdm1 := (WithLp.ofLp (WithLp.ofLp q).2).1

/-- The gas flux component `V_P ∈ 𝒳_d` of `q ∈ Q_h`. -/
def VP (q : Qh M) : M.Xd := (WithLp.ofLp (WithLp.ofLp (WithLp.ofLp q).2).2).1

/-- The water flux component `V_Π ∈ 𝒳_d` of `q ∈ Q_h`. -/
def VPi (q : Qh M) : M.Xd := (WithLp.ofLp (WithLp.ofLp (WithLp.ofLp (WithLp.ofLp q).2).2).2).1

/-- The scalar outlet trace variable `Θ ∈ ℝ` of `q ∈ Q_h`. -/
def Θ (q : Qh M) : ℝ := (WithLp.ofLp (WithLp.ofLp (WithLp.ofLp (WithLp.ofLp q).2).2).2).2

section mk
variable (P Pi : M.Xdm1) (VP VPi : M.Xd) (Θ : ℝ)

@[simp] theorem P_mk : (mk P Pi VP VPi Θ).P = P := rfl
@[simp] theorem Pi_mk : (mk P Pi VP VPi Θ).Pi = Pi := rfl
@[simp] theorem VP_mk : (mk P Pi VP VPi Θ).VP = VP := rfl
@[simp] theorem VPi_mk : (mk P Pi VP VPi Θ).VPi = VPi := rfl
@[simp] theorem Θ_mk : (mk P Pi VP VPi Θ).Θ = Θ := rfl

end mk

@[simp] theorem mk_eta (q : Qh M) : mk q.P q.Pi q.VP q.VPi q.Θ = q := rfl

theorem ext {q q' : Qh M} (hP : q.P = q'.P) (hPi : q.Pi = q'.Pi) (hVP : q.VP = q'.VP)
    (hVPi : q.VPi = q'.VPi) (hΘ : q.Θ = q'.Θ) : q = q' := by
  rw [← mk_eta q, ← mk_eta q', hP, hPi, hVP, hVPi, hΘ]

theorem ext_iff {q q' : Qh M} :
    q = q' ↔ q.P = q'.P ∧ q.Pi = q'.Pi ∧ q.VP = q'.VP ∧ q.VPi = q'.VPi ∧ q.Θ = q'.Θ :=
  ⟨fun h => by rw [h]; exact ⟨rfl, rfl, rfl, rfl, rfl⟩,
    fun h => ext h.1 h.2.1 h.2.2.1 h.2.2.2.1 h.2.2.2.2⟩

@[simp] theorem P_zero : (0 : Qh M).P = 0 := rfl
@[simp] theorem Pi_zero : (0 : Qh M).Pi = 0 := rfl
@[simp] theorem VP_zero : (0 : Qh M).VP = 0 := rfl
@[simp] theorem VPi_zero : (0 : Qh M).VPi = 0 := rfl
@[simp] theorem Θ_zero : (0 : Qh M).Θ = 0 := rfl

@[simp] theorem P_add (q q' : Qh M) : (q + q').P = q.P + q'.P := rfl
@[simp] theorem Pi_add (q q' : Qh M) : (q + q').Pi = q.Pi + q'.Pi := rfl
@[simp] theorem VP_add (q q' : Qh M) : (q + q').VP = q.VP + q'.VP := rfl
@[simp] theorem VPi_add (q q' : Qh M) : (q + q').VPi = q.VPi + q'.VPi := rfl
@[simp] theorem Θ_add (q q' : Qh M) : (q + q').Θ = q.Θ + q'.Θ := rfl

@[simp] theorem P_neg (q : Qh M) : (-q).P = -q.P := rfl
@[simp] theorem Pi_neg (q : Qh M) : (-q).Pi = -q.Pi := rfl
@[simp] theorem VP_neg (q : Qh M) : (-q).VP = -q.VP := rfl
@[simp] theorem VPi_neg (q : Qh M) : (-q).VPi = -q.VPi := rfl
@[simp] theorem Θ_neg (q : Qh M) : (-q).Θ = -q.Θ := rfl

@[simp] theorem P_sub (q q' : Qh M) : (q - q').P = q.P - q'.P := rfl
@[simp] theorem Pi_sub (q q' : Qh M) : (q - q').Pi = q.Pi - q'.Pi := rfl
@[simp] theorem VP_sub (q q' : Qh M) : (q - q').VP = q.VP - q'.VP := rfl
@[simp] theorem VPi_sub (q q' : Qh M) : (q - q').VPi = q.VPi - q'.VPi := rfl
@[simp] theorem Θ_sub (q q' : Qh M) : (q - q').Θ = q.Θ - q'.Θ := rfl

@[simp] theorem P_smul (c : ℝ) (q : Qh M) : (c • q).P = c • q.P := rfl
@[simp] theorem Pi_smul (c : ℝ) (q : Qh M) : (c • q).Pi = c • q.Pi := rfl
@[simp] theorem VP_smul (c : ℝ) (q : Qh M) : (c • q).VP = c • q.VP := rfl
@[simp] theorem VPi_smul (c : ℝ) (q : Qh M) : (c • q).VPi = c • q.VPi := rfl
@[simp] theorem Θ_smul (c : ℝ) (q : Qh M) : (c • q).Θ = c • q.Θ := rfl

@[simp] theorem mk_zero : (mk 0 0 0 0 0 : Qh M) = 0 := rfl

@[simp] theorem mk_add (P Pi P' Pi' : M.Xdm1) (VP VPi VP' VPi' : M.Xd) (Θ Θ' : ℝ) :
    mk P Pi VP VPi Θ + mk P' Pi' VP' VPi' Θ' =
      mk (P + P') (Pi + Pi') (VP + VP') (VPi + VPi') (Θ + Θ') := rfl

@[simp] theorem mk_neg (P Pi : M.Xdm1) (VP VPi : M.Xd) (Θ : ℝ) :
    -mk P Pi VP VPi Θ = mk (-P) (-Pi) (-VP) (-VPi) (-Θ) := rfl

@[simp] theorem mk_sub (P Pi P' Pi' : M.Xdm1) (VP VPi VP' VPi' : M.Xd) (Θ Θ' : ℝ) :
    mk P Pi VP VPi Θ - mk P' Pi' VP' VPi' Θ' =
      mk (P - P') (Pi - Pi') (VP - VP') (VPi - VPi') (Θ - Θ') := rfl

@[simp] theorem mk_smul (c : ℝ) (P Pi : M.Xdm1) (VP VPi : M.Xd) (Θ : ℝ) :
    c • mk P Pi VP VPi Θ = mk (c • P) (c • Pi) (c • VP) (c • VPi) (c • Θ) := rfl

/-- `P` as a linear map `Q_h → 𝒳_{d-1}`. -/
def Pₗ : Qh M →ₗ[ℝ] M.Xdm1 := WithLp.fstₗ 2 ℝ _ _

/-- `Π` as a linear map `Q_h → 𝒳_{d-1}`. -/
def Piₗ : Qh M →ₗ[ℝ] M.Xdm1 := WithLp.fstₗ 2 ℝ _ _ ∘ₗ WithLp.sndₗ 2 ℝ _ _

/-- `V_P` as a linear map `Q_h → 𝒳_d`. -/
def VPₗ : Qh M →ₗ[ℝ] M.Xd :=
  WithLp.fstₗ 2 ℝ _ _ ∘ₗ WithLp.sndₗ 2 ℝ _ _ ∘ₗ WithLp.sndₗ 2 ℝ _ _

/-- `V_Π` as a linear map `Q_h → 𝒳_d`. -/
def VPiₗ : Qh M →ₗ[ℝ] M.Xd :=
  WithLp.fstₗ 2 ℝ _ _ ∘ₗ WithLp.sndₗ 2 ℝ _ _ ∘ₗ WithLp.sndₗ 2 ℝ _ _ ∘ₗ WithLp.sndₗ 2 ℝ _ _

/-- `Θ` as a linear map `Q_h → ℝ`. -/
def Θₗ : Qh M →ₗ[ℝ] ℝ :=
  WithLp.sndₗ 2 ℝ _ _ ∘ₗ WithLp.sndₗ 2 ℝ _ _ ∘ₗ WithLp.sndₗ 2 ℝ _ _ ∘ₗ WithLp.sndₗ 2 ℝ _ _

@[simp] theorem Pₗ_apply (q : Qh M) : Pₗ q = q.P := rfl
@[simp] theorem Piₗ_apply (q : Qh M) : Piₗ q = q.Pi := rfl
@[simp] theorem VPₗ_apply (q : Qh M) : VPₗ q = q.VP := rfl
@[simp] theorem VPiₗ_apply (q : Qh M) : VPiₗ q = q.VPi := rfl
@[simp] theorem Θₗ_apply (q : Qh M) : Θₗ q = q.Θ := rfl

/-- The inner product of `Q_h` in components. -/
theorem inner_apply (q q' : Qh M) :
    ⟪q, q'⟫_ℝ = ⟪q.P, q'.P⟫_ℝ + ⟪q.Pi, q'.Pi⟫_ℝ + ⟪q.VP, q'.VP⟫_ℝ + ⟪q.VPi, q'.VPi⟫_ℝ
      + q.Θ * q'.Θ := by
  simp only [P, Pi, VP, VPi, Θ, WithLp.prod_inner_apply, WithLp.ofLp_fst, WithLp.ofLp_snd,
    RCLike.inner_apply, conj_trivial]
  ring

theorem inner_mk_mk (P Pi P' Pi' : M.Xdm1) (VP VPi VP' VPi' : M.Xd) (Θ Θ' : ℝ) :
    ⟪mk P Pi VP VPi Θ, mk P' Pi' VP' VPi' Θ'⟫_ℝ =
      ⟪P, P'⟫_ℝ + ⟪Pi, Pi'⟫_ℝ + ⟪VP, VP'⟫_ℝ + ⟪VPi, VPi'⟫_ℝ + Θ * Θ' := by
  rw [inner_apply]; rfl

/-- The norm of `Q_h`: `‖q‖² = ‖P‖² + ‖Π‖² + ‖V_P‖² + ‖V_Π‖² + |Θ|²`. -/
theorem norm_sq (q : Qh M) :
    ‖q‖ ^ 2 = ‖q.P‖ ^ 2 + ‖q.Pi‖ ^ 2 + ‖q.VP‖ ^ 2 + ‖q.VPi‖ ^ 2 + q.Θ ^ 2 := by
  simp only [P, Pi, VP, VPi, Θ, WithLp.prod_norm_sq_eq_of_L2, WithLp.ofLp_fst, WithLp.ofLp_snd,
    Real.norm_eq_abs, sq_abs]
  ring

theorem norm_sq_mk (P Pi : M.Xdm1) (VP VPi : M.Xd) (Θ : ℝ) :
    ‖mk P Pi VP VPi Θ‖ ^ 2 = ‖P‖ ^ 2 + ‖Pi‖ ^ 2 + ‖VP‖ ^ 2 + ‖VPi‖ ^ 2 + Θ ^ 2 := by
  rw [norm_sq]; rfl

end Qh

instance (M : MixedFESpaces L S) : FiniteDimensional ℝ (Qh M) := inferInstance

/-- `dim Q_h = 2 dim 𝒳_{d-1} + 2 dim 𝒳_d + 1`. -/
theorem Qh.finrank (M : MixedFESpaces L S) :
    Module.finrank ℝ (Qh M) = 2 * Module.finrank ℝ M.Xdm1 + 2 * Module.finrank ℝ M.Xd + 1 := by
  simp only [Qh, LinearEquiv.finrank_eq (WithLp.linearEquiv 2 ℝ _), Module.finrank_prod,
    Module.finrank_self]
  ring

/-! ### The bilinear forms -/

/-- The coupling form `b(q, ŵ)` of `eq:42`:
`b(q, ŵ) = -(V_P, N̂^N) + (P, (N̂^N)') - (V_Π, N̂^W) + (Π, (N̂^W)') - Θ N̂^W(1)`. -/
def bForm (M : MixedFESpaces L S) : Qh M →ₗ[ℝ] Wh S →ₗ[ℝ] ℝ :=
  LinearMap.mk₂ ℝ
    (fun q w => -⟪(q.VP : L), M.ι w.NN⟫_ℝ + ⟪(q.P : L), M.D w.NN⟫_ℝ
      - ⟪(q.VPi : L), M.ι w.NW⟫_ℝ + ⟪(q.Pi : L), M.D w.NW⟫_ℝ - q.Θ * M.tr1 w.NW)
    (fun q q' w => by
      simp only [Qh.VP_add, Qh.P_add, Qh.VPi_add, Qh.Pi_add, Qh.Θ_add, Submodule.coe_add,
        inner_add_left]
      ring)
    (fun c q w => by
      simp only [Qh.VP_smul, Qh.P_smul, Qh.VPi_smul, Qh.Pi_smul, Qh.Θ_smul, Submodule.coe_smul,
        real_inner_smul_left, smul_eq_mul]
      ring)
    (fun q w w' => by
      simp only [Wh.NN_add, Wh.NW_add, map_add, inner_add_right]
      ring)
    (fun c q w => by
      simp only [Wh.NN_smul, Wh.NW_smul, map_smul, real_inner_smul_right, smul_eq_mul]
      ring)

@[simp] theorem bForm_apply (M : MixedFESpaces L S) (q : Qh M) (w : Wh S) :
    bForm M q w = -⟪(q.VP : L), M.ι w.NN⟫_ℝ + ⟪(q.P : L), M.D w.NN⟫_ℝ
      - ⟪(q.VPi : L), M.ι w.NW⟫_ℝ + ⟪(q.Pi : L), M.D w.NW⟫_ℝ - q.Θ * M.tr1 w.NW := rfl

/-- The family of coupling forms `b_c(w, q̂) = b(q̂, w) + c Θ̂ N^N(1)`, `c ∈ ℝ`, of `eq:bc-form`. -/
def bcForm (M : MixedFESpaces L S) (c : ℝ) : Wh S →ₗ[ℝ] Qh M →ₗ[ℝ] ℝ :=
  LinearMap.mk₂ ℝ (fun w q => bForm M q w + c * q.Θ * M.tr1 w.NN)
    (fun w w' q => by simp only [map_add, Wh.NN_add]; ring)
    (fun r w q => by simp only [map_smul, Wh.NN_smul, smul_eq_mul]; ring)
    (fun w q q' => by simp only [map_add, LinearMap.add_apply, Qh.Θ_add]; ring)
    (fun r w q => by simp only [map_smul, LinearMap.smul_apply, Qh.Θ_smul, smul_eq_mul]; ring)

/-- `b_c` in terms of `b` (`eq:bc-form`). -/
theorem bcForm_apply_eq (M : MixedFESpaces L S) (c : ℝ) (w : Wh S) (q : Qh M) :
    bcForm M c w q = bForm M q w + c * q.Θ * M.tr1 w.NN := rfl

@[simp] theorem bcForm_apply (M : MixedFESpaces L S) (c : ℝ) (w : Wh S) (q : Qh M) :
    bcForm M c w q = -⟪(q.VP : L), M.ι w.NN⟫_ℝ + ⟪(q.P : L), M.D w.NN⟫_ℝ
      - ⟪(q.VPi : L), M.ι w.NW⟫_ℝ + ⟪(q.Pi : L), M.D w.NW⟫_ℝ - q.Θ * M.tr1 w.NW
      + c * q.Θ * M.tr1 w.NN := rfl

/-- The frozen coefficient weights of `a_{0,h}` (`eq:discrete-a0`): the gas and water Kirchhoff
weights `wG = (K Λ_G^N(P̄, Π̄) ·, ·)` and `wW = (K Λ^W(P̄, Π̄) ·, ·)`, bounded below by positive
constants (`lem:discrete-kernel-stability`, hypothesis), and the nonnegative reaction weight
`r = ∫_0^φ · · dy`. -/
structure FrozenWeights (M : MixedFESpaces L S) where
  /-- The frozen gas weight `(K Λ_G^N(P̄, Π̄) V_P, V̂_P)`. -/
  wG : M.Xd →ₗ[ℝ] M.Xd →ₗ[ℝ] ℝ
  /-- The frozen water weight `(K Λ^W(P̄, Π̄) V_Π, V̂_Π)`. -/
  wW : M.Xd →ₗ[ℝ] M.Xd →ₗ[ℝ] ℝ
  /-- The reaction weight `∫_0^φ P P̂ dy`. -/
  r : M.Xdm1 →ₗ[ℝ] M.Xdm1 →ₗ[ℝ] ℝ
  /-- `ess inf K Λ_G^N(P̄, Π̄)`. -/
  cG : ℝ
  /-- `ess inf K Λ^W(P̄, Π̄)`. -/
  cW : ℝ
  cG_pos : 0 < cG
  cW_pos : 0 < cW
  wG_coercive : ∀ V, cG * ‖V‖ ^ 2 ≤ wG V V
  wW_coercive : ∀ V, cW * ‖V‖ ^ 2 ≤ wW V V
  r_nonneg : ∀ P, 0 ≤ r P P

/-- The frozen Kirchhoff block `a_{0,h}(q, q̂)` of `eq:discrete-a0`:
`a_{0,h}(q, q̂) = ∫_0^φ P P̂ + (K Λ_G^N V_P, V̂_P) + (K Λ^W V_Π, V̂_Π)`. -/
def a0Form (M : MixedFESpaces L S) (Wt : FrozenWeights M) : Qh M →ₗ[ℝ] Qh M →ₗ[ℝ] ℝ :=
  LinearMap.mk₂ ℝ (fun q q' => Wt.r q.P q'.P + Wt.wG q.VP q'.VP + Wt.wW q.VPi q'.VPi)
    (fun q q' q'' => by
      simp only [Qh.P_add, Qh.VP_add, Qh.VPi_add, map_add, LinearMap.add_apply]; ring)
    (fun c q q' => by
      simp only [Qh.P_smul, Qh.VP_smul, Qh.VPi_smul, map_smul, LinearMap.smul_apply,
        smul_eq_mul]; ring)
    (fun q q' q'' => by
      simp only [Qh.P_add, Qh.VP_add, Qh.VPi_add, map_add]; ring)
    (fun c q q' => by
      simp only [Qh.P_smul, Qh.VP_smul, Qh.VPi_smul, map_smul, smul_eq_mul]; ring)

@[simp] theorem a0Form_apply (M : MixedFESpaces L S) (Wt : FrozenWeights M) (q q' : Qh M) :
    a0Form M Wt q q' = Wt.r q.P q'.P + Wt.wG q.VP q'.VP + Wt.wW q.VPi q'.VPi := rfl

/-! ### The `L²` Riesz lift on `S_h^d` -/

namespace MixedFESpaces

variable (M : MixedFESpaces L S)

/-- The `L²` Gram map `G ↦ (N ↦ (G, N))` of `S_h^d` into its dual. -/
noncomputable def L2Gram : S →ₗ[ℝ] Module.Dual ℝ S := (innerₗ L).compl₁₂ M.ι M.ι

@[simp] theorem L2Gram_apply (G N : S) : M.L2Gram G N = ⟪M.ι G, M.ι N⟫_ℝ := rfl

/-- Nondegeneracy of the `L²` pairing on `S_h^d` (SI, proof of
`lem:discrete-kernel-stability`): the Gram map is injective. -/
theorem L2Gram_injective : Function.Injective M.L2Gram := by
  refine (injective_iff_map_eq_zero M.L2Gram).mpr fun G hG => ?_
  have h : ⟪M.ι G, M.ι G⟫_ℝ = 0 := by simpa using LinearMap.congr_fun hG G
  exact M.ι_inj ((inner_self_eq_zero.mp h).trans (map_zero M.ι).symm)

/-- Since `S_h^d` is finite-dimensional, the injective Gram map is onto the dual. -/
theorem L2Gram_surjective : Function.Surjective M.L2Gram :=
  (LinearMap.injective_iff_surjective_of_finrank_eq_finrank
    Subspace.dual_finrank_eq.symm).mp M.L2Gram_injective

/-- The `L²` Riesz lift on `S_h^d` (SI, proof of `lem:discrete-kernel-stability`): every linear
functional `φ` on `S_h^d` is represented as `φ(N) = (G, N)` for some `G ∈ S_h^d`. -/
theorem exists_L2_riesz (φ : S →ₗ[ℝ] ℝ) : ∃ G : S, ∀ N : S, ⟪M.ι G, M.ι N⟫_ℝ = φ N := by
  obtain ⟨G, hG⟩ := M.L2Gram_surjective φ
  exact ⟨G, fun N => by simpa using LinearMap.congr_fun hG N⟩

end MixedFESpaces

/-! ### The SI test elements for the coupling inf-sup (`lem:discrete-b-infsup`) -/

/-- The test element `q_h^b(w_h) = ((N^N)', (N^W)', -N^N, -N^W, -N^W(1))` of the SI proof of
`lem:discrete-b-infsup`. -/
def qb (M : MixedFESpaces L S) (w : Wh S) : Qh M :=
  Qh.mk (M.Dsub w.NN) (M.Dsub w.NW) (-(M.ιsub w.NN)) (-(M.ιsub w.NW)) (-(M.tr1 w.NW))

/-- The test element `q_{c,h}(w_h) = ((N^N)', (N^W)', -N^N, -N^W, c N^N(1) - N^W(1))` of the
SI proof of `lem:discrete-b-infsup`. -/
def qc (M : MixedFESpaces L S) (c : ℝ) (w : Wh S) : Qh M :=
  Qh.mk (M.Dsub w.NN) (M.Dsub w.NW) (-(M.ιsub w.NN)) (-(M.ιsub w.NW))
    (c * M.tr1 w.NN - M.tr1 w.NW)

/-- SI, proof of `lem:discrete-b-infsup`: `b(q_h^b(w_h), w_h) = ‖w_h‖² + |N^W(1)|²`. -/
theorem bForm_qb (M : MixedFESpaces L S) (w : Wh S) :
    bForm M (qb M w) w = ‖w‖ ^ 2 + (M.tr1 w.NW) ^ 2 := by
  simp only [bForm_apply, qb, Qh.P_mk, Qh.Pi_mk, Qh.VP_mk, Qh.VPi_mk, Qh.Θ_mk, Submodule.coe_neg,
    MixedFESpaces.coe_Dsub, MixedFESpaces.coe_ιsub, inner_neg_left, real_inner_self_eq_norm_sq,
    Wh.norm_sq, M.norm_sq_H1]
  ring

/-- SI, proof of `lem:discrete-b-infsup`: `‖q_h^b(w_h)‖² = ‖w_h‖² + |N^W(1)|²`. -/
theorem norm_sq_qb (M : MixedFESpaces L S) (w : Wh S) :
    ‖qb M w‖ ^ 2 = ‖w‖ ^ 2 + (M.tr1 w.NW) ^ 2 := by
  simp only [qb, Qh.norm_sq_mk, norm_neg, MixedFESpaces.norm_Dsub, MixedFESpaces.norm_ιsub,
    neg_sq, Wh.norm_sq, M.norm_sq_H1]
  ring

/-- SI, proof of `lem:discrete-b-infsup`:
`b_c(w_h, q_{c,h}(w_h)) = ‖w_h‖² + |c N^N(1) - N^W(1)|²`. -/
theorem bcForm_qc (M : MixedFESpaces L S) (c : ℝ) (w : Wh S) :
    bcForm M c w (qc M c w) = ‖w‖ ^ 2 + (c * M.tr1 w.NN - M.tr1 w.NW) ^ 2 := by
  simp only [bcForm_apply, qc, Qh.P_mk, Qh.Pi_mk, Qh.VP_mk, Qh.VPi_mk, Qh.Θ_mk, Submodule.coe_neg,
    MixedFESpaces.coe_Dsub, MixedFESpaces.coe_ιsub, inner_neg_left, real_inner_self_eq_norm_sq,
    Wh.norm_sq, M.norm_sq_H1]
  ring

/-- SI, proof of `lem:discrete-b-infsup`: `‖q_{c,h}(w_h)‖² = ‖w_h‖² + |c N^N(1) - N^W(1)|²`. -/
theorem norm_sq_qc (M : MixedFESpaces L S) (c : ℝ) (w : Wh S) :
    ‖qc M c w‖ ^ 2 = ‖w‖ ^ 2 + (c * M.tr1 w.NN - M.tr1 w.NW) ^ 2 := by
  simp only [qc, Qh.norm_sq_mk, norm_neg, MixedFESpaces.norm_Dsub, MixedFESpaces.norm_ιsub,
    Wh.norm_sq, M.norm_sq_H1]
  ring

end FlowCell.SaddlePoint
