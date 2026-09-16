import FlowCell.Symmetry.ReflectionPrinciple

/-!
# The scaled two-dimensional problem and Lemma 1 (`lem:symmetry`)

This file states the scaled two-dimensional problem of `submission/manuscript_tipm.tex`
(`eq:20`, `eq:21`, `eq:22`, `eqs:23`) on the rectangle `Ω = (0,β) × (0,1)` and, for the
proof, on slabs `(a,b) × (0,1)`, in the regularity class of Lemma 1 (`lem:symmetry`):
`P, Π ∈ C¹(Ω̄)`, fluxes continuous on `Ω̄` and `C¹` on the two open strips `0 < Y < φ`
and `φ < Y < 1`, balances classical on the strips. (The paper's additional
"weak-divergence sense on `Ω`" clause is omitted from the class by design; the README
records this.)

It then proves the three covariance facts of the SI proof (SI Section S3, lines 948-1031):

* reflection across the slab midline (`eq:si-slab-reflection`, `eq:si-reflected-scalars`,
  `eq:si-reflected-fluxes`) maps slab solutions to slab solutions (`reflect2D_isSol`);
* rescaling the horizontal coordinate `ξ = β (X - a) / L`, with the horizontal flux scaled
  by `β / L`, maps a slab solution to a solution of the rectangular problem with `K_xx`
  replaced by `(β / L)² K_xx` (`pullback_isSol`), so uniqueness of the rectangular problem
  for every `K_xx > 0` gives uniqueness on every slab (`slab_unique`);
* a slab solution restricts to a slab solution on each side of a vertical line where the
  horizontal flux vanishes (`restrict_isSol`).

These instantiate the abstract `ReflectionData` of `FlowCell.Symmetry.ReflectionPrinciple`
(`reflectionData`), which yields Lemma 1 exactly as stated in the paper
(`lemma_symmetry`, conclusion `eq:26`). The corollary of manuscript lines 614-648 follows:
`∂_X P = ∂_X Π = 0` (`dX_eq_zero`), `P` and `Π` are independent of `X` (`P_indep_X`), the
vertical flux components are independent of `X` (`flux_indep_X`), and the problem reduces
to the one-dimensional system `eqs:33`, `eqs:34` on every vertical slice (`oneD_system`).

Slice derivatives are the classical partial derivatives `dX`, `dY` (`deriv` of the
horizontal and vertical slices) and the divergence `divg` is their sum.
-/

namespace FlowCell.Symmetry

noncomputable section

open Set

/-! ### The problem data, fields and slice derivatives -/

/-- The `X`-independent data of the scaled problem (`eq:20`-`eqs:23`): vertical permeability
`K_yy`, membrane fraction `φ`, the source pressure `P_+`, the inlet and outlet pressures,
the coefficients `Λ_G^N(P, Π)` and `Λ^W(P, Π)`, and the outlet ratio `ρ(Π)`
(`eq:rho-def`). -/
structure ProblemData where
  /-- The vertical permeability `K_yy`. -/
  Kyy : ℝ
  /-- The membrane fraction `φ` (the source acts on `Y ≤ φ`). -/
  φ : ℝ
  /-- The source pressure `P_+` in `eq:20`. -/
  Pplus : ℝ
  /-- The inlet pressure `P_in` (`eq:23a`). -/
  Pin : ℝ
  /-- The outlet pressure `P_out` (`eq:23b`). -/
  Pout : ℝ
  /-- The nitrogen coefficient `Λ_G^N(P, Π)` of `eq:20`. -/
  LamGN : ℝ → ℝ → ℝ
  /-- The water coefficient `Λ^W(P, Π)` of `eq:21`. -/
  LamW : ℝ → ℝ → ℝ
  /-- The outlet ratio `ρ(Π)` of `eq:23b`, `eq:rho-def`. -/
  rho : ℝ → ℝ
  /-- `0 < φ`. -/
  φ_pos : 0 < φ
  /-- `φ < 1`. -/
  φ_lt_one : φ < 1

/-- The unknown fields of the scaled problem: pressures `P`, `Π` and molar fluxes
`N^N`, `N^W` on `ℝ × ℝ` (only their values on the closed slab matter). -/
structure Fields2D where
  /-- The gas pressure `P`. -/
  P : ℝ × ℝ → ℝ
  /-- The water (Kirchhoff) pressure `Π`. -/
  Pi : ℝ × ℝ → ℝ
  /-- The nitrogen flux `N^N`. -/
  NN : ℝ × ℝ → ℝ × ℝ
  /-- The water flux `N^W`. -/
  NW : ℝ × ℝ → ℝ × ℝ

/-- The horizontal partial derivative `∂_X f` at `p`, as the derivative of the horizontal
slice `t ↦ f (t, p.2)`. -/
noncomputable def dX (f : ℝ × ℝ → ℝ) (p : ℝ × ℝ) : ℝ := deriv (fun t => f (t, p.2)) p.1

/-- The vertical partial derivative `∂_Y f` at `p`, as the derivative of the vertical slice
`t ↦ f (p.1, t)`. -/
noncomputable def dY (f : ℝ × ℝ → ℝ) (p : ℝ × ℝ) : ℝ := deriv (fun t => f (p.1, t)) p.2

/-- The classical divergence `∇ ⋅ N = ∂_X N_x + ∂_Y N_y` of a vector field. -/
noncomputable def divg (N : ℝ × ℝ → ℝ × ℝ) (p : ℝ × ℝ) : ℝ :=
  dX (fun q => (N q).1) p + dY (fun q => (N q).2) p

/-- The closed slab `[a,b] × [0,1]` (for `a = 0`, `b = β`: `Ω̄`). -/
def slab (a b : ℝ) : Set (ℝ × ℝ) := Icc a b ×ˢ Icc 0 1

/-- The open slab `(a,b) × (0,1)` (for `a = 0`, `b = β`: `Ω`). -/
def openSlab (a b : ℝ) : Set (ℝ × ℝ) := Ioo a b ×ˢ Ioo 0 1

/-- The lower open strip `(a,b) × (0,φ)` of Lemma 1. -/
def stripLow (a b φ : ℝ) : Set (ℝ × ℝ) := Ioo a b ×ˢ Ioo 0 φ

/-- The upper open strip `(a,b) × (φ,1)` of Lemma 1. -/
def stripHigh (a b φ : ℝ) : Set (ℝ × ℝ) := Ioo a b ×ˢ Ioo φ 1

/-- The right-hand side `1_{Y ≤ φ} (P_+ - P)` of the nitrogen balance `eq:20`. -/
def source (d : ProblemData) (u : Fields2D) (p : ℝ × ℝ) : ℝ :=
  if p.2 ≤ d.φ then d.Pplus - u.P p else 0

/-- `u` solves the scaled problem `eq:20`-`eqs:23` on the slab `(a,b) × (0,1)` with
horizontal permeability `Kxx`, in the regularity class of Lemma 1 (`lem:symmetry`):
`P, Π ∈ C¹` on the closed slab, fluxes continuous on the closed slab and `C¹` on the two
open strips, constitutive laws on the open slab, balances classical on the strips, inlet
and outlet conditions `eqs:23` on the closed horizontal sides, wall condition `eq:22` on
the vertical sides. -/
structure IsSol2D (d : ProblemData) (a b Kxx : ℝ) (u : Fields2D) : Prop where
  /-- `P ∈ C¹(Ω̄)`. -/
  P_c1 : ContDiffOn ℝ 1 u.P (slab a b)
  /-- `Π ∈ C¹(Ω̄)`. -/
  Pi_c1 : ContDiffOn ℝ 1 u.Pi (slab a b)
  /-- `N^N ∈ C(Ω̄)²`. -/
  NN_cont : ContinuousOn u.NN (slab a b)
  /-- `N^W ∈ C(Ω̄)²`. -/
  NW_cont : ContinuousOn u.NW (slab a b)
  /-- `N^N` is `C¹` on the lower strip. -/
  NN_c1_low : ContDiffOn ℝ 1 u.NN (stripLow a b d.φ)
  /-- `N^N` is `C¹` on the upper strip. -/
  NN_c1_high : ContDiffOn ℝ 1 u.NN (stripHigh a b d.φ)
  /-- `N^W` is `C¹` on the lower strip. -/
  NW_c1_low : ContDiffOn ℝ 1 u.NW (stripLow a b d.φ)
  /-- `N^W` is `C¹` on the upper strip. -/
  NW_c1_high : ContDiffOn ℝ 1 u.NW (stripHigh a b d.φ)
  /-- The nitrogen constitutive law `N^N = -Λ_G^N(P, Π) K ∇P` (`eq:20`), `K` diagonal. -/
  NN_law : ∀ p ∈ openSlab a b,
    u.NN p = (-(d.LamGN (u.P p) (u.Pi p)) * (Kxx * dX u.P p),
      -(d.LamGN (u.P p) (u.Pi p)) * (d.Kyy * dY u.P p))
  /-- The water constitutive law `N^W = -Λ^W(P, Π) K ∇Π` (`eq:21`), `K` diagonal. -/
  NW_law : ∀ p ∈ openSlab a b,
    u.NW p = (-(d.LamW (u.P p) (u.Pi p)) * (Kxx * dX u.Pi p),
      -(d.LamW (u.P p) (u.Pi p)) * (d.Kyy * dY u.Pi p))
  /-- The nitrogen balance `∇ ⋅ N^N = 1_{Y ≤ φ} (P_+ - P)` (`eq:20`), classical on the
  strips. -/
  NN_balance : ∀ p ∈ stripLow a b d.φ ∪ stripHigh a b d.φ, divg u.NN p = source d u p
  /-- The water balance `∇ ⋅ N^W = 0` (`eq:21`), classical on the strips. -/
  NW_balance : ∀ p ∈ stripLow a b d.φ ∪ stripHigh a b d.φ, divg u.NW p = 0
  /-- The inlet conditions `Π(X, 0) = P(X, 0) = P_in` (`eq:23a`). -/
  inlet : ∀ x ∈ Icc a b, u.P (x, 0) = d.Pin ∧ u.Pi (x, 0) = d.Pin
  /-- The outlet pressure condition `P(X, 1) = P_out` (`eq:23b`). -/
  outlet_P : ∀ x ∈ Icc a b, u.P (x, 1) = d.Pout
  /-- The outlet flux condition `N^W ⋅ n = ρ(Π) N^N ⋅ n` at `Y = 1` (`eq:23b`). -/
  outlet_flux : ∀ x ∈ Icc a b, (u.NW (x, 1)).2 = d.rho (u.Pi (x, 1)) * (u.NN (x, 1)).2
  /-- The wall condition `N^N ⋅ n = N^W ⋅ n = 0` on the vertical sides (`eq:22`). -/
  wall : ∀ y ∈ Ioo (0:ℝ) 1,
    (u.NN (a, y)).1 = 0 ∧ (u.NW (a, y)).1 = 0 ∧ (u.NN (b, y)).1 = 0 ∧ (u.NW (b, y)).1 = 0

/-! ### Elementary facts about the slabs and strips -/

theorem isOpen_openSlab (a b : ℝ) : IsOpen (openSlab a b) := isOpen_Ioo.prod isOpen_Ioo

theorem isOpen_stripLow (a b φ : ℝ) : IsOpen (stripLow a b φ) := isOpen_Ioo.prod isOpen_Ioo

theorem isOpen_stripHigh (a b φ : ℝ) : IsOpen (stripHigh a b φ) := isOpen_Ioo.prod isOpen_Ioo

theorem openSlab_subset_slab (a b : ℝ) : openSlab a b ⊆ slab a b :=
  Set.prod_mono Ioo_subset_Icc_self Ioo_subset_Icc_self

theorem stripLow_subset_openSlab {a b φ : ℝ} (hφ : φ ≤ 1) : stripLow a b φ ⊆ openSlab a b :=
  Set.prod_mono subset_rfl (Ioo_subset_Ioo_right hφ)

theorem stripHigh_subset_openSlab {a b φ : ℝ} (hφ : 0 ≤ φ) : stripHigh a b φ ⊆ openSlab a b :=
  Set.prod_mono subset_rfl (Ioo_subset_Ioo_left hφ)

/-- Both strips of the problem data lie in the open slab. -/
theorem strips_subset_openSlab (d : ProblemData) (a b : ℝ) :
    stripLow a b d.φ ∪ stripHigh a b d.φ ⊆ openSlab a b :=
  Set.union_subset (stripLow_subset_openSlab d.φ_lt_one.le)
    (stripHigh_subset_openSlab d.φ_pos.le)

theorem slab_mono {a b a' b' : ℝ} (ha : a ≤ a') (hb : b' ≤ b) : slab a' b' ⊆ slab a b :=
  Set.prod_mono (Icc_subset_Icc ha hb) subset_rfl

theorem openSlab_mono {a b a' b' : ℝ} (ha : a ≤ a') (hb : b' ≤ b) :
    openSlab a' b' ⊆ openSlab a b :=
  Set.prod_mono (Ioo_subset_Ioo ha hb) subset_rfl

theorem stripLow_mono {a b a' b' φ : ℝ} (ha : a ≤ a') (hb : b' ≤ b) :
    stripLow a' b' φ ⊆ stripLow a b φ :=
  Set.prod_mono (Ioo_subset_Ioo ha hb) subset_rfl

theorem stripHigh_mono {a b a' b' φ : ℝ} (ha : a ≤ a') (hb : b' ≤ b) :
    stripHigh a' b' φ ⊆ stripHigh a b φ :=
  Set.prod_mono (Ioo_subset_Ioo ha hb) subset_rfl

/-- The closed slab is a neighbourhood of each of its interior points. -/
theorem slab_mem_nhds {a b : ℝ} {p : ℝ × ℝ} (hp : p ∈ openSlab a b) : slab a b ∈ nhds p :=
  mem_nhds_iff.mpr ⟨openSlab a b, openSlab_subset_slab a b, isOpen_openSlab a b, hp⟩

/-! ### Differentiability of the slices -/

section Slices

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- A `C¹` map on an open set is differentiable at each of its points. -/
theorem differentiableAt_of_contDiffOn_isOpen {f : ℝ × ℝ → E} {s : Set (ℝ × ℝ)}
    (hs : IsOpen s) (hf : ContDiffOn ℝ 1 f s) {p : ℝ × ℝ} (hp : p ∈ s) :
    DifferentiableAt ℝ f p :=
  ((hf.differentiableOn one_ne_zero) p hp).differentiableAt (hs.mem_nhds hp)

/-- A `C¹` map on the closed slab is differentiable at each interior point. -/
theorem differentiableAt_of_contDiffOn_slab {a b : ℝ} {f : ℝ × ℝ → E}
    (hf : ContDiffOn ℝ 1 f (slab a b)) {p : ℝ × ℝ} (hp : p ∈ openSlab a b) :
    DifferentiableAt ℝ f p :=
  ((hf.differentiableOn one_ne_zero) p (openSlab_subset_slab a b hp)).differentiableAt
    (slab_mem_nhds hp)

/-- A map `C¹` on both strips is differentiable at each point of their union. -/
theorem differentiableAt_of_contDiffOn_strips {a b φ : ℝ} {f : ℝ × ℝ → E}
    (hlow : ContDiffOn ℝ 1 f (stripLow a b φ)) (hhigh : ContDiffOn ℝ 1 f (stripHigh a b φ))
    {p : ℝ × ℝ} (hp : p ∈ stripLow a b φ ∪ stripHigh a b φ) : DifferentiableAt ℝ f p := by
  rcases hp with hp | hp
  · exact differentiableAt_of_contDiffOn_isOpen (isOpen_stripLow a b φ) hlow hp
  · exact differentiableAt_of_contDiffOn_isOpen (isOpen_stripHigh a b φ) hhigh hp

/-- The horizontal slice of a differentiable map is differentiable. -/
theorem sliceX_differentiableAt {f : ℝ × ℝ → E} {p : ℝ × ℝ} (hf : DifferentiableAt ℝ f p) :
    DifferentiableAt ℝ (fun t => f (t, p.2)) p.1 :=
  hf.comp p.1 (differentiableAt_id.prodMk (differentiableAt_const _))

/-- The vertical slice of a differentiable map is differentiable. -/
theorem sliceY_differentiableAt {f : ℝ × ℝ → E} {p : ℝ × ℝ} (hf : DifferentiableAt ℝ f p) :
    DifferentiableAt ℝ (fun t => f (p.1, t)) p.2 :=
  hf.comp p.2 ((differentiableAt_const _).prodMk differentiableAt_id)

end Slices

/-! ### Slice derivatives under affine changes of the horizontal coordinate -/

/-- Chain rule for `dX` under a reparametrization `t ↦ h t` of the horizontal coordinate. -/
theorem dX_comp_hasDerivAt (f : ℝ × ℝ → ℝ) (h : ℝ → ℝ) {h' : ℝ} (p : ℝ × ℝ)
    (hh : HasDerivAt h h' p.1) (hf : DifferentiableAt ℝ (fun t => f (t, p.2)) (h p.1)) :
    dX (fun q => f (h q.1, q.2)) p = dX f (h p.1, p.2) * h' := by
  unfold dX
  exact (hf.hasDerivAt.comp p.1 hh).deriv

/-- `dY` is unchanged by a reparametrization of the horizontal coordinate. -/
theorem dY_comp (f : ℝ × ℝ → ℝ) (h : ℝ → ℝ) (p : ℝ × ℝ) :
    dY (fun q => f (h q.1, q.2)) p = dY f (h p.1, p.2) := rfl

theorem dX_neg (f : ℝ × ℝ → ℝ) (p : ℝ × ℝ) : dX (fun q => -(f q)) p = -(dX f p) := deriv.neg

theorem dX_const_mul (c : ℝ) (f : ℝ × ℝ → ℝ) (p : ℝ × ℝ) :
    dX (fun q => c * f q) p = c * dX f p := deriv_const_mul_field c

theorem hasDerivAt_reflectX (a b x : ℝ) : HasDerivAt (fun t : ℝ => a + b - t) (-1) x := by
  simpa using (hasDerivAt_id x).const_sub (a + b)

theorem hasDerivAt_scaleX (a b β x : ℝ) :
    HasDerivAt (fun t : ℝ => a + (b - a) * t / β) ((b - a) / β) x := by
  have := (((hasDerivAt_id x).const_mul (b - a)).div_const β).const_add a
  exact this.congr_deriv (by ring)

/-- `∂_X` of the reflected field `f ∘ R` is the negated `∂_X f` at the mirror point
(the horizontal part of `eq:si-reflected-fluxes`). -/
theorem dX_reflect (f : ℝ × ℝ → ℝ) (a b : ℝ) (p : ℝ × ℝ)
    (hf : DifferentiableAt ℝ (fun t => f (t, p.2)) (a + b - p.1)) :
    dX (fun q => f (a + b - q.1, q.2)) p = -(dX f (a + b - p.1, p.2)) :=
  (dX_comp_hasDerivAt f (fun t => a + b - t) p (hasDerivAt_reflectX a b p.1) hf).trans
    (mul_neg_one _)

/-- `∂_Y` of the reflected field is `∂_Y f` at the mirror point. -/
theorem dY_reflect (f : ℝ × ℝ → ℝ) (a b : ℝ) (p : ℝ × ℝ) :
    dY (fun q => f (a + b - q.1, q.2)) p = dY f (a + b - p.1, p.2) := rfl

/-- `∂_ξ` of the pulled-back field `f (a + L ξ / β, Y)` is `(L / β) ∂_X f` (SI proof of
Lemma 1, the rescaling `ξ = β (X - a) / L`). -/
theorem dX_scale (f : ℝ × ℝ → ℝ) (a b β : ℝ) (p : ℝ × ℝ)
    (hf : DifferentiableAt ℝ (fun t => f (t, p.2)) (a + (b - a) * p.1 / β)) :
    dX (fun q => f (a + (b - a) * q.1 / β, q.2)) p =
      ((b - a) / β) * dX f (a + (b - a) * p.1 / β, p.2) :=
  (dX_comp_hasDerivAt f (fun t => a + (b - a) * t / β) p (hasDerivAt_scaleX a b β p.1)
    hf).trans (mul_comm _ _)

/-- `∂_Y` of the pulled-back field is `∂_Y f` at the image point. -/
theorem dY_scale (f : ℝ × ℝ → ℝ) (a b β : ℝ) (p : ℝ × ℝ) :
    dY (fun q => f (a + (b - a) * q.1 / β, q.2)) p = dY f (a + (b - a) * p.1 / β, p.2) := rfl

/-! ### Reflection across the slab midline (SI `eq:si-slab-reflection`) -/

/-- The slab reflection `R(X, Y) = (a + b - X, Y)` (`eq:si-slab-reflection`). -/
def reflMap (a b : ℝ) (p : ℝ × ℝ) : ℝ × ℝ := (a + b - p.1, p.2)

/-- The sign flip `diag(-1, 1)` of `eq:si-reflected-fluxes`. -/
def flipX (v : ℝ × ℝ) : ℝ × ℝ := (-v.1, v.2)

theorem contDiff_reflMap (a b : ℝ) : ContDiff ℝ 1 (reflMap a b) :=
  (contDiff_const.sub contDiff_fst).prodMk contDiff_snd

theorem contDiff_flipX : ContDiff ℝ 1 flipX := contDiff_fst.neg.prodMk contDiff_snd

theorem reflect_mem_Icc {a b x : ℝ} (hx : x ∈ Icc a b) : a + b - x ∈ Icc a b :=
  ⟨by linarith [hx.2], by linarith [hx.1]⟩

theorem reflect_mem_Ioo {a b x : ℝ} (hx : x ∈ Ioo a b) : a + b - x ∈ Ioo a b :=
  ⟨by linarith [hx.2], by linarith [hx.1]⟩

theorem reflect_mem_slab {a b : ℝ} {p : ℝ × ℝ} (hp : p ∈ slab a b) :
    (a + b - p.1, p.2) ∈ slab a b :=
  ⟨reflect_mem_Icc hp.1, hp.2⟩

theorem reflect_mem_openSlab {a b : ℝ} {p : ℝ × ℝ} (hp : p ∈ openSlab a b) :
    (a + b - p.1, p.2) ∈ openSlab a b :=
  ⟨reflect_mem_Ioo hp.1, hp.2⟩

theorem reflect_mem_stripLow {a b φ : ℝ} {p : ℝ × ℝ} (hp : p ∈ stripLow a b φ) :
    (a + b - p.1, p.2) ∈ stripLow a b φ :=
  ⟨reflect_mem_Ioo hp.1, hp.2⟩

theorem reflect_mem_stripHigh {a b φ : ℝ} {p : ℝ × ℝ} (hp : p ∈ stripHigh a b φ) :
    (a + b - p.1, p.2) ∈ stripHigh a b φ :=
  ⟨reflect_mem_Ioo hp.1, hp.2⟩

theorem reflect_mem_strips {a b φ : ℝ} {p : ℝ × ℝ} (hp : p ∈ stripLow a b φ ∪ stripHigh a b φ) :
    (a + b - p.1, p.2) ∈ stripLow a b φ ∪ stripHigh a b φ := by
  rcases hp with hp | hp
  · exact Or.inl (reflect_mem_stripLow hp)
  · exact Or.inr (reflect_mem_stripHigh hp)

theorem reflMap_mapsTo_slab (a b : ℝ) : MapsTo (reflMap a b) (slab a b) (slab a b) :=
  fun _ hp => reflect_mem_slab hp

theorem reflMap_mapsTo_stripLow (a b φ : ℝ) :
    MapsTo (reflMap a b) (stripLow a b φ) (stripLow a b φ) :=
  fun _ hp => reflect_mem_stripLow hp

theorem reflMap_mapsTo_stripHigh (a b φ : ℝ) :
    MapsTo (reflMap a b) (stripHigh a b φ) (stripHigh a b φ) :=
  fun _ hp => reflect_mem_stripHigh hp

/-- The reflected fields of the SI proof of Lemma 1: scalars by `eq:si-reflected-scalars`,
fluxes by `eq:si-reflected-fluxes` (`diag(-1, 1) N ∘ R`). -/
def reflect2D (a b : ℝ) (u : Fields2D) : Fields2D where
  P := fun p => u.P (a + b - p.1, p.2)
  Pi := fun p => u.Pi (a + b - p.1, p.2)
  NN := fun p => (-(u.NN (a + b - p.1, p.2)).1, (u.NN (a + b - p.1, p.2)).2)
  NW := fun p => (-(u.NW (a + b - p.1, p.2)).1, (u.NW (a + b - p.1, p.2)).2)

/-- The source term is `X`-independent, hence reflection-invariant. -/
theorem source_reflect2D (d : ProblemData) (a b : ℝ) (u : Fields2D) (p : ℝ × ℝ) :
    source d (reflect2D a b u) p = source d u (a + b - p.1, p.2) := rfl

/-- Reflection maps slab solutions to slab solutions (SI proof of Lemma 1: `K` is diagonal
and the data do not depend on `X`). -/
theorem reflect2D_isSol (d : ProblemData) {a b Kxx : ℝ} {u : Fields2D}
    (hu : IsSol2D d a b Kxx u) : IsSol2D d a b Kxx (reflect2D a b u) where
  P_c1 := hu.P_c1.comp (contDiff_reflMap a b).contDiffOn (reflMap_mapsTo_slab a b)
  Pi_c1 := hu.Pi_c1.comp (contDiff_reflMap a b).contDiffOn (reflMap_mapsTo_slab a b)
  NN_cont := contDiff_flipX.continuous.comp_continuousOn
    (hu.NN_cont.comp (contDiff_reflMap a b).continuous.continuousOn (reflMap_mapsTo_slab a b))
  NW_cont := contDiff_flipX.continuous.comp_continuousOn
    (hu.NW_cont.comp (contDiff_reflMap a b).continuous.continuousOn (reflMap_mapsTo_slab a b))
  NN_c1_low := contDiff_flipX.comp_contDiffOn
    (hu.NN_c1_low.comp (contDiff_reflMap a b).contDiffOn (reflMap_mapsTo_stripLow a b d.φ))
  NN_c1_high := contDiff_flipX.comp_contDiffOn
    (hu.NN_c1_high.comp (contDiff_reflMap a b).contDiffOn (reflMap_mapsTo_stripHigh a b d.φ))
  NW_c1_low := contDiff_flipX.comp_contDiffOn
    (hu.NW_c1_low.comp (contDiff_reflMap a b).contDiffOn (reflMap_mapsTo_stripLow a b d.φ))
  NW_c1_high := contDiff_flipX.comp_contDiffOn
    (hu.NW_c1_high.comp (contDiff_reflMap a b).contDiffOn (reflMap_mapsTo_stripHigh a b d.φ))
  NN_law := by
    intro p hp
    have hp' := reflect_mem_openSlab hp
    have hdiff : DifferentiableAt ℝ (fun t => u.P (t, p.2)) (a + b - p.1) :=
      sliceX_differentiableAt (differentiableAt_of_contDiffOn_slab hu.P_c1 hp')
    have hlaw := hu.NN_law _ hp'
    simp only [reflect2D]
    rw [hlaw, dX_reflect u.P a b p hdiff, dY_reflect]
    simp only [Prod.mk.injEq, and_true]
    ring
  NW_law := by
    intro p hp
    have hp' := reflect_mem_openSlab hp
    have hdiff : DifferentiableAt ℝ (fun t => u.Pi (t, p.2)) (a + b - p.1) :=
      sliceX_differentiableAt (differentiableAt_of_contDiffOn_slab hu.Pi_c1 hp')
    have hlaw := hu.NW_law _ hp'
    simp only [reflect2D]
    rw [hlaw, dX_reflect u.Pi a b p hdiff, dY_reflect]
    simp only [Prod.mk.injEq, and_true]
    ring
  NN_balance := by
    intro p hp
    have hp' := reflect_mem_strips hp
    have hdiff : DifferentiableAt ℝ (fun t => (u.NN (t, p.2)).1) (a + b - p.1) :=
      sliceX_differentiableAt
        (differentiableAt_of_contDiffOn_strips hu.NN_c1_low hu.NN_c1_high hp').fst
    have hbal := hu.NN_balance _ hp'
    rw [source_reflect2D]
    show dX (fun q => -(u.NN (a + b - q.1, q.2)).1) p +
      dY (fun q => (u.NN (a + b - q.1, q.2)).2) p = _
    rw [dX_neg, dX_reflect (fun q => (u.NN q).1) a b p hdiff, dY_reflect (fun q => (u.NN q).2)]
    unfold divg at hbal
    linarith
  NW_balance := by
    intro p hp
    have hp' := reflect_mem_strips hp
    have hdiff : DifferentiableAt ℝ (fun t => (u.NW (t, p.2)).1) (a + b - p.1) :=
      sliceX_differentiableAt
        (differentiableAt_of_contDiffOn_strips hu.NW_c1_low hu.NW_c1_high hp').fst
    have hbal := hu.NW_balance _ hp'
    show dX (fun q => -(u.NW (a + b - q.1, q.2)).1) p +
      dY (fun q => (u.NW (a + b - q.1, q.2)).2) p = _
    rw [dX_neg, dX_reflect (fun q => (u.NW q).1) a b p hdiff, dY_reflect (fun q => (u.NW q).2)]
    unfold divg at hbal
    linarith
  inlet := fun x hx => hu.inlet (a + b - x) (reflect_mem_Icc hx)
  outlet_P := fun x hx => hu.outlet_P (a + b - x) (reflect_mem_Icc hx)
  outlet_flux := fun x hx => hu.outlet_flux (a + b - x) (reflect_mem_Icc hx)
  wall := by
    intro y hy
    obtain ⟨h1, h2, h3, h4⟩ := hu.wall y hy
    simp [reflect2D, h1, h2, h3, h4]

/-! ### Rescaling a slab to the reference rectangle (SI proof of Lemma 1) -/

/-- The horizontal rescaling `ξ ↦ a + L ξ / β`, `L = b - a`, inverse to
`ξ = β (X - a) / L` (SI proof of Lemma 1). -/
def scaleMap (a b β : ℝ) (p : ℝ × ℝ) : ℝ × ℝ := (a + (b - a) * p.1 / β, p.2)

/-- Scaling of the horizontal component of a vector by `c`. -/
def scaleX (c : ℝ) (v : ℝ × ℝ) : ℝ × ℝ := (c * v.1, v.2)

theorem contDiff_scaleMap (a b β : ℝ) : ContDiff ℝ 1 (scaleMap a b β) :=
  (contDiff_const.add ((contDiff_const.mul contDiff_fst).div_const β)).prodMk contDiff_snd

theorem contDiff_scaleX (c : ℝ) : ContDiff ℝ 1 (scaleX c) :=
  (contDiff_const.mul contDiff_fst).prodMk contDiff_snd

theorem scale_mem_Icc {a b β x : ℝ} (hab : a < b) (hβ : 0 < β) (hx : x ∈ Icc 0 β) :
    a + (b - a) * x / β ∈ Icc a b := by
  obtain ⟨h0, h1⟩ := hx
  have hL : 0 < b - a := sub_pos.mpr hab
  constructor
  · have : 0 ≤ (b - a) * x / β := div_nonneg (mul_nonneg hL.le h0) hβ.le
    linarith
  · have : (b - a) * x / β ≤ b - a := by
      rw [div_le_iff₀ hβ]
      exact mul_le_mul_of_nonneg_left h1 hL.le
    linarith

theorem scale_mem_Ioo {a b β x : ℝ} (hab : a < b) (hβ : 0 < β) (hx : x ∈ Ioo 0 β) :
    a + (b - a) * x / β ∈ Ioo a b := by
  obtain ⟨h0, h1⟩ := hx
  have hL : 0 < b - a := sub_pos.mpr hab
  constructor
  · have : 0 < (b - a) * x / β := div_pos (mul_pos hL h0) hβ
    linarith
  · have : (b - a) * x / β < b - a := by
      rw [div_lt_iff₀ hβ]
      exact mul_lt_mul_of_pos_left h1 hL
    linarith

theorem scale_mem_slab {a b β : ℝ} (hab : a < b) (hβ : 0 < β) {p : ℝ × ℝ}
    (hp : p ∈ slab 0 β) : (a + (b - a) * p.1 / β, p.2) ∈ slab a b :=
  ⟨scale_mem_Icc hab hβ hp.1, hp.2⟩

theorem scale_mem_openSlab {a b β : ℝ} (hab : a < b) (hβ : 0 < β) {p : ℝ × ℝ}
    (hp : p ∈ openSlab 0 β) : (a + (b - a) * p.1 / β, p.2) ∈ openSlab a b :=
  ⟨scale_mem_Ioo hab hβ hp.1, hp.2⟩

theorem scale_mem_stripLow {a b β φ : ℝ} (hab : a < b) (hβ : 0 < β) {p : ℝ × ℝ}
    (hp : p ∈ stripLow 0 β φ) : (a + (b - a) * p.1 / β, p.2) ∈ stripLow a b φ :=
  ⟨scale_mem_Ioo hab hβ hp.1, hp.2⟩

theorem scale_mem_stripHigh {a b β φ : ℝ} (hab : a < b) (hβ : 0 < β) {p : ℝ × ℝ}
    (hp : p ∈ stripHigh 0 β φ) : (a + (b - a) * p.1 / β, p.2) ∈ stripHigh a b φ :=
  ⟨scale_mem_Ioo hab hβ hp.1, hp.2⟩

theorem scale_mem_strips {a b β φ : ℝ} (hab : a < b) (hβ : 0 < β) {p : ℝ × ℝ}
    (hp : p ∈ stripLow 0 β φ ∪ stripHigh 0 β φ) :
    (a + (b - a) * p.1 / β, p.2) ∈ stripLow a b φ ∪ stripHigh a b φ := by
  rcases hp with hp | hp
  · exact Or.inl (scale_mem_stripLow hab hβ hp)
  · exact Or.inr (scale_mem_stripHigh hab hβ hp)

theorem scaleMap_mapsTo_slab {a b β : ℝ} (hab : a < b) (hβ : 0 < β) :
    MapsTo (scaleMap a b β) (slab 0 β) (slab a b) :=
  fun _ hp => scale_mem_slab hab hβ hp

theorem scaleMap_mapsTo_stripLow {a b β : ℝ} (hab : a < b) (hβ : 0 < β) (φ : ℝ) :
    MapsTo (scaleMap a b β) (stripLow 0 β φ) (stripLow a b φ) :=
  fun _ hp => scale_mem_stripLow hab hβ hp

theorem scaleMap_mapsTo_stripHigh {a b β : ℝ} (hab : a < b) (hβ : 0 < β) (φ : ℝ) :
    MapsTo (scaleMap a b β) (stripHigh 0 β φ) (stripHigh a b φ) :=
  fun _ hp => scale_mem_stripHigh hab hβ hp

/-- The algebra behind the pullback laws: with `c = β / L` and `r = L / β`, `c r = 1`, the
scaled horizontal flux `c ⋅ (-Λ K ∂_X f)` equals `-Λ (c² K) (r ∂_X f)`. -/
theorem scale_law_aux {c r L K D : ℝ} (hc : c * r = 1) :
    c * (-L * (K * D)) = -L * (c ^ 2 * K * (r * D)) := by
  linear_combination (L * K * D * c) * hc

/-- The pullback of a slab field to the reference rectangle `(0,β) × (0,1)`: the scalars
are composed with `ξ ↦ a + L ξ / β`, the horizontal flux components are scaled by `β / L`
(SI proof of Lemma 1). -/
def pullback (a b β : ℝ) (u : Fields2D) : Fields2D where
  P := fun p => u.P (a + (b - a) * p.1 / β, p.2)
  Pi := fun p => u.Pi (a + (b - a) * p.1 / β, p.2)
  NN := fun p => ((β / (b - a)) * (u.NN (a + (b - a) * p.1 / β, p.2)).1,
    (u.NN (a + (b - a) * p.1 / β, p.2)).2)
  NW := fun p => ((β / (b - a)) * (u.NW (a + (b - a) * p.1 / β, p.2)).1,
    (u.NW (a + (b - a) * p.1 / β, p.2)).2)

/-- The source term is `X`-independent, hence invariant under the rescaling. -/
theorem source_pullback (d : ProblemData) (a b β : ℝ) (u : Fields2D) (p : ℝ × ℝ) :
    source d (pullback a b β u) p = source d u (a + (b - a) * p.1 / β, p.2) := rfl

/-- The pullback of a slab solution solves the rectangular problem on `(0,β) × (0,1)` with
`K_xx` replaced by `(β / L)² K_xx` (SI proof of Lemma 1). -/
theorem pullback_isSol (d : ProblemData) {a b β Kxx : ℝ} (hab : a < b) (hβ : 0 < β)
    {u : Fields2D} (hu : IsSol2D d a b Kxx u) :
    IsSol2D d 0 β ((β / (b - a)) ^ 2 * Kxx) (pullback a b β u) where
  P_c1 := hu.P_c1.comp (contDiff_scaleMap a b β).contDiffOn (scaleMap_mapsTo_slab hab hβ)
  Pi_c1 := hu.Pi_c1.comp (contDiff_scaleMap a b β).contDiffOn (scaleMap_mapsTo_slab hab hβ)
  NN_cont := (contDiff_scaleX (β / (b - a))).continuous.comp_continuousOn
    (hu.NN_cont.comp (contDiff_scaleMap a b β).continuous.continuousOn
      (scaleMap_mapsTo_slab hab hβ))
  NW_cont := (contDiff_scaleX (β / (b - a))).continuous.comp_continuousOn
    (hu.NW_cont.comp (contDiff_scaleMap a b β).continuous.continuousOn
      (scaleMap_mapsTo_slab hab hβ))
  NN_c1_low := (contDiff_scaleX (β / (b - a))).comp_contDiffOn
    (hu.NN_c1_low.comp (contDiff_scaleMap a b β).contDiffOn
      (scaleMap_mapsTo_stripLow hab hβ d.φ))
  NN_c1_high := (contDiff_scaleX (β / (b - a))).comp_contDiffOn
    (hu.NN_c1_high.comp (contDiff_scaleMap a b β).contDiffOn
      (scaleMap_mapsTo_stripHigh hab hβ d.φ))
  NW_c1_low := (contDiff_scaleX (β / (b - a))).comp_contDiffOn
    (hu.NW_c1_low.comp (contDiff_scaleMap a b β).contDiffOn
      (scaleMap_mapsTo_stripLow hab hβ d.φ))
  NW_c1_high := (contDiff_scaleX (β / (b - a))).comp_contDiffOn
    (hu.NW_c1_high.comp (contDiff_scaleMap a b β).contDiffOn
      (scaleMap_mapsTo_stripHigh hab hβ d.φ))
  NN_law := by
    intro p hp
    have hL : b - a ≠ 0 := (sub_pos.mpr hab).ne'
    have hp' := scale_mem_openSlab hab hβ hp
    have hdiff : DifferentiableAt ℝ (fun t => u.P (t, p.2)) (a + (b - a) * p.1 / β) :=
      sliceX_differentiableAt (differentiableAt_of_contDiffOn_slab hu.P_c1 hp')
    have hlaw := hu.NN_law _ hp'
    have hc : β / (b - a) * ((b - a) / β) = 1 := by field_simp
    simp only [pullback]
    rw [hlaw, dX_scale u.P a b β p hdiff, dY_scale]
    simp only [Prod.mk.injEq, and_true]
    exact scale_law_aux hc
  NW_law := by
    intro p hp
    have hL : b - a ≠ 0 := (sub_pos.mpr hab).ne'
    have hp' := scale_mem_openSlab hab hβ hp
    have hdiff : DifferentiableAt ℝ (fun t => u.Pi (t, p.2)) (a + (b - a) * p.1 / β) :=
      sliceX_differentiableAt (differentiableAt_of_contDiffOn_slab hu.Pi_c1 hp')
    have hlaw := hu.NW_law _ hp'
    have hc : β / (b - a) * ((b - a) / β) = 1 := by field_simp
    simp only [pullback]
    rw [hlaw, dX_scale u.Pi a b β p hdiff, dY_scale]
    simp only [Prod.mk.injEq, and_true]
    exact scale_law_aux hc
  NN_balance := by
    intro p hp
    have hL : b - a ≠ 0 := (sub_pos.mpr hab).ne'
    have hp' := scale_mem_strips hab hβ hp
    have hdiff : DifferentiableAt ℝ (fun t => (u.NN (t, p.2)).1) (a + (b - a) * p.1 / β) :=
      sliceX_differentiableAt
        (differentiableAt_of_contDiffOn_strips hu.NN_c1_low hu.NN_c1_high hp').fst
    have hbal := hu.NN_balance _ hp'
    rw [source_pullback]
    show dX (fun q => (β / (b - a)) * (u.NN (a + (b - a) * q.1 / β, q.2)).1) p +
      dY (fun q => (u.NN (a + (b - a) * q.1 / β, q.2)).2) p = _
    rw [dX_const_mul, dX_scale (fun q => (u.NN q).1) a b β p hdiff,
      dY_scale (fun q => (u.NN q).2)]
    unfold divg at hbal
    have hc : β / (b - a) * ((b - a) / β) = 1 := by field_simp
    rw [← mul_assoc, hc, one_mul]
    exact hbal
  NW_balance := by
    intro p hp
    have hL : b - a ≠ 0 := (sub_pos.mpr hab).ne'
    have hp' := scale_mem_strips hab hβ hp
    have hdiff : DifferentiableAt ℝ (fun t => (u.NW (t, p.2)).1) (a + (b - a) * p.1 / β) :=
      sliceX_differentiableAt
        (differentiableAt_of_contDiffOn_strips hu.NW_c1_low hu.NW_c1_high hp').fst
    have hbal := hu.NW_balance _ hp'
    show dX (fun q => (β / (b - a)) * (u.NW (a + (b - a) * q.1 / β, q.2)).1) p +
      dY (fun q => (u.NW (a + (b - a) * q.1 / β, q.2)).2) p = _
    rw [dX_const_mul, dX_scale (fun q => (u.NW q).1) a b β p hdiff,
      dY_scale (fun q => (u.NW q).2)]
    unfold divg at hbal
    have hc : β / (b - a) * ((b - a) / β) = 1 := by field_simp
    rw [← mul_assoc, hc, one_mul]
    exact hbal
  inlet := fun x hx => hu.inlet _ (scale_mem_Icc hab hβ hx)
  outlet_P := fun x hx => hu.outlet_P _ (scale_mem_Icc hab hβ hx)
  outlet_flux := fun x hx => hu.outlet_flux _ (scale_mem_Icc hab hβ hx)
  wall := by
    intro y hy
    obtain ⟨h1, h2, h3, h4⟩ := hu.wall y hy
    have eβ : a + (b - a) * β / β = b := by
      rw [mul_div_assoc, div_self hβ.ne', mul_one]; ring
    simp only [pullback, mul_zero, zero_div, add_zero, eβ, h1, h2, h3, h4, and_self]

/-- The pullback determines the slab fields: if the pullbacks of `u` and `v` agree on the
closed reference rectangle, then `u` and `v` agree on the closed slab (write
`X = a + L ξ / β` with `ξ = β (X - a) / L ∈ [0, β]`). -/
theorem pullback_injective_on_slab {a b β : ℝ} (hab : a < b) (hβ : 0 < β) {u v : Fields2D}
    (h : ∀ p ∈ slab 0 β, (pullback a b β u).P p = (pullback a b β v).P p ∧
      (pullback a b β u).Pi p = (pullback a b β v).Pi p ∧
      (pullback a b β u).NN p = (pullback a b β v).NN p ∧
      (pullback a b β u).NW p = (pullback a b β v).NW p) :
    ∀ p ∈ slab a b, u.P p = v.P p ∧ u.Pi p = v.Pi p ∧ u.NN p = v.NN p ∧ u.NW p = v.NW p := by
  intro p hp
  have hL : 0 < b - a := sub_pos.mpr hab
  have hc : β / (b - a) ≠ 0 := (div_pos hβ hL).ne'
  obtain ⟨⟨hpa, hpb⟩, hp2⟩ := hp
  -- the reference coordinate `ξ = β (X - a) / L`
  have hξ0 : 0 ≤ β * (p.1 - a) / (b - a) :=
    div_nonneg (mul_nonneg hβ.le (sub_nonneg.mpr hpa)) hL.le
  have hξβ : β * (p.1 - a) / (b - a) ≤ β := by
    rw [div_le_iff₀ hL]
    exact mul_le_mul_of_nonneg_left (by linarith) hβ.le
  have hS : a + (b - a) * (β * (p.1 - a) / (b - a)) / β = p.1 := by
    field_simp
    ring
  obtain ⟨h1, h2, h3, h4⟩ := h (β * (p.1 - a) / (b - a), p.2) ⟨⟨hξ0, hξβ⟩, hp2⟩
  simp only [pullback, hS, Prod.mk.eta, Prod.mk.injEq] at h1 h2 h3 h4
  exact ⟨h1, h2, Prod.ext (mul_left_cancel₀ hc h3.1) h3.2,
    Prod.ext (mul_left_cancel₀ hc h4.1) h4.2⟩

/-! ### Uniqueness of the slab problems -/

/-- The uniqueness hypothesis of Lemma 1 (`lem:symmetry`): for every `K_xx > 0`, the
rectangular problem on `(0,β) × (0,1)` has at most one solution in the regularity class. -/
def UniqueSol (d : ProblemData) (β : ℝ) : Prop :=
  ∀ K : ℝ, 0 < K → ∀ u v : Fields2D, IsSol2D d 0 β K u → IsSol2D d 0 β K v →
    ∀ p ∈ slab 0 β, u.P p = v.P p ∧ u.Pi p = v.Pi p ∧ u.NN p = v.NN p ∧ u.NW p = v.NW p

/-- Slab uniqueness (SI proof of Lemma 1): two solutions of the slab problem agree on the
closed slab, by pulling both back to the reference rectangle, where `K_xx` becomes
`(β / L)² K_xx > 0`. -/
theorem slab_unique_full {d : ProblemData} {β : ℝ} (hU : UniqueSol d β) (hβ : 0 < β)
    {a b Kxx : ℝ} (hab : a < b) (hK : 0 < Kxx) {u v : Fields2D}
    (hu : IsSol2D d a b Kxx u) (hv : IsSol2D d a b Kxx v) :
    ∀ p ∈ slab a b, u.P p = v.P p ∧ u.Pi p = v.Pi p ∧ u.NN p = v.NN p ∧ u.NW p = v.NW p := by
  have hK' : 0 < (β / (b - a)) ^ 2 * Kxx :=
    mul_pos (pow_pos (div_pos hβ (sub_pos.mpr hab)) 2) hK
  exact pullback_injective_on_slab hab hβ
    (hU _ hK' _ _ (pullback_isSol d hab hβ hu) (pullback_isSol d hab hβ hv))

/-- Slab uniqueness for the horizontal flux components (the form used by the reflection
principle). -/
theorem slab_unique {d : ProblemData} {β : ℝ} (hU : UniqueSol d β) (hβ : 0 < β)
    {a b Kxx : ℝ} (hab : a < b) (hK : 0 < Kxx) {u v : Fields2D}
    (hu : IsSol2D d a b Kxx u) (hv : IsSol2D d a b Kxx v) :
    ∀ p ∈ slab a b, (u.NN p).1 = (v.NN p).1 ∧ (u.NW p).1 = (v.NW p).1 := by
  intro p hp
  obtain ⟨-, -, h3, h4⟩ := slab_unique_full hU hβ hab hK hu hv p hp
  exact ⟨by rw [h3], by rw [h4]⟩

/-! ### Restriction to sub-slabs -/

/-- A slab solution is a solution on any sub-slab on whose vertical sides the horizontal
flux vanishes. -/
theorem isSol2D_of_subslab (d : ProblemData) {a b a' b' Kxx : ℝ} {u : Fields2D}
    (hu : IsSol2D d a b Kxx u) (ha : a ≤ a') (hb : b' ≤ b)
    (hwall : ∀ y ∈ Ioo (0:ℝ) 1, (u.NN (a', y)).1 = 0 ∧ (u.NW (a', y)).1 = 0 ∧
      (u.NN (b', y)).1 = 0 ∧ (u.NW (b', y)).1 = 0) :
    IsSol2D d a' b' Kxx u where
  P_c1 := hu.P_c1.mono (slab_mono ha hb)
  Pi_c1 := hu.Pi_c1.mono (slab_mono ha hb)
  NN_cont := hu.NN_cont.mono (slab_mono ha hb)
  NW_cont := hu.NW_cont.mono (slab_mono ha hb)
  NN_c1_low := hu.NN_c1_low.mono (stripLow_mono ha hb)
  NN_c1_high := hu.NN_c1_high.mono (stripHigh_mono ha hb)
  NW_c1_low := hu.NW_c1_low.mono (stripLow_mono ha hb)
  NW_c1_high := hu.NW_c1_high.mono (stripHigh_mono ha hb)
  NN_law := fun p hp => hu.NN_law p (openSlab_mono ha hb hp)
  NW_law := fun p hp => hu.NW_law p (openSlab_mono ha hb hp)
  NN_balance := fun p hp =>
    hu.NN_balance p (Set.union_subset_union (stripLow_mono ha hb) (stripHigh_mono ha hb) hp)
  NW_balance := fun p hp =>
    hu.NW_balance p (Set.union_subset_union (stripLow_mono ha hb) (stripHigh_mono ha hb) hp)
  inlet := fun x hx => hu.inlet x (Icc_subset_Icc ha hb hx)
  outlet_P := fun x hx => hu.outlet_P x (Icc_subset_Icc ha hb hx)
  outlet_flux := fun x hx => hu.outlet_flux x (Icc_subset_Icc ha hb hx)
  wall := hwall

/-- A slab solution whose horizontal flux vanishes on the interior line `X = c` restricts
to a slab solution on each side of that line (SI proof of Lemma 1: the level-`(i+1)`
slabs inherit homogeneous normal-flux conditions). -/
theorem restrict_isSol (d : ProblemData) {a b c Kxx : ℝ} {u : Fields2D} (hac : a < c)
    (hcb : c < b) (hu : IsSol2D d a b Kxx u)
    (hc : ∀ y ∈ Ioo (0:ℝ) 1, (u.NN (c, y)).1 = 0 ∧ (u.NW (c, y)).1 = 0) :
    IsSol2D d a c Kxx u ∧ IsSol2D d c b Kxx u := by
  constructor
  · refine isSol2D_of_subslab d hu le_rfl hcb.le fun y hy => ?_
    obtain ⟨h1, h2, -, -⟩ := hu.wall y hy
    exact ⟨h1, h2, (hc y hy).1, (hc y hy).2⟩
  · refine isSol2D_of_subslab d hu hac.le le_rfl fun y hy => ?_
    obtain ⟨-, -, h3, h4⟩ := hu.wall y hy
    exact ⟨(hc y hy).1, (hc y hy).2, h3, h4⟩

/-! ### Lemma 1 (`lem:symmetry`) -/

/-- The concrete reflection data of Lemma 1: `IsSol` is the slab problem `IsSol2D d`, the
tracked horizontal flux is the pair `(N^N ⋅ n_X, N^W ⋅ n_X) ∈ ℝ × ℝ`, and `reflect` is the
slab reflection `reflect2D`. The fields are `reflect2D_isSol`, the wall condition,
`restrict_isSol` and `slab_unique`. -/
def reflectionData (d : ProblemData) {β : ℝ} (hβ : 0 < β) (hU : UniqueSol d β) :
    ReflectionData Fields2D (ℝ × ℝ) where
  IsSol := fun a b K u => IsSol2D d a b K u
  Nx := fun u p => ((u.NN p).1, (u.NW p).1)
  reflect := reflect2D
  Nx_reflect := by
    intro a b u x y
    simp [reflect2D]
  reflect_sol := fun _ _ _ _ hu => reflect2D_isSol d hu
  wall := fun _ _ _ _ hu y hy => by
    obtain ⟨h1, h2, h3, h4⟩ := hu.wall y hy
    exact ⟨Prod.ext h1 h2, Prod.ext h3 h4⟩
  restrict := fun _ _ _ _ _ hac hcb hu hc =>
    restrict_isSol d hac hcb hu fun y hy => by
      have h := hc y hy
      simpa [Prod.ext_iff] using h
  unique := fun _ _ _ u v hab hK hu hv x hx y hy => by
    obtain ⟨h3, h4⟩ := slab_unique hU hβ hab hK hu hv (x, y) ⟨hx, hy.1.le, hy.2.le⟩
    simp only [h3, h4]

/-- Lemma 1 (`lem:symmetry`, `eq:26`): under the uniqueness hypothesis for every
`K_xx > 0`, a solution on `Ω = (0,β) × (0,1)` has vanishing horizontal flux components on
`𝒟_i × (0,1)` for every `i`, and hence, by continuity of the fluxes and density of `𝒟`
(SI Lemma S1), on all of `[0,β] × (0,1)`. -/
theorem lemma_symmetry (d : ProblemData) {β : ℝ} (hβ : 0 < β) (hU : UniqueSol d β)
    {Kxx : ℝ} (hK : 0 < Kxx) {u : Fields2D} (hu : IsSol2D d 0 β Kxx u) :
    (∀ i : ℕ, ∀ x ∈ dyadicLevel β i, ∀ y ∈ Set.Ioo (0:ℝ) 1,
      (u.NN (x, y)).1 = 0 ∧ (u.NW (x, y)).1 = 0) ∧
    (∀ x ∈ Set.Icc 0 β, ∀ y ∈ Set.Ioo (0:ℝ) 1,
      (u.NN (x, y)).1 = 0 ∧ (u.NW (x, y)).1 = 0) := by
  have hRsol : (reflectionData d hβ hU).IsSol 0 β Kxx u := hu
  constructor
  · intro i x hx y hy
    have h : ((u.NN (x, y)).1, (u.NW (x, y)).1) = (0 : ℝ × ℝ) :=
      (reflectionData d hβ hU).flux_zero_on_dyadicLevel hβ hK hRsol i x hx y hy
    simpa [Prod.ext_iff] using h
  · intro x hx y hy
    -- continuity of the horizontal flux components in `x`, from `N ∈ C(Ω̄)²`
    have hcont : ∀ y ∈ Ioo (0:ℝ) 1,
        ContinuousOn (fun x => (reflectionData d hβ hU).Nx u (x, y)) (Icc 0 β) := by
      intro y hy
      have hmaps : MapsTo (fun x : ℝ => (x, y)) (Icc 0 β) (slab 0 β) :=
        fun x hx => ⟨hx, hy.1.le, hy.2.le⟩
      have hNN : ContinuousOn (fun x : ℝ => u.NN (x, y)) (Icc 0 β) :=
        hu.NN_cont.comp (Continuous.prodMk_left y).continuousOn hmaps
      have hNW : ContinuousOn (fun x : ℝ => u.NW (x, y)) (Icc 0 β) :=
        hu.NW_cont.comp (Continuous.prodMk_left y).continuousOn hmaps
      exact hNN.fst.prodMk hNW.fst
    have h : ((u.NN (x, y)).1, (u.NW (x, y)).1) = (0 : ℝ × ℝ) :=
      (reflectionData d hβ hU).flux_zero hβ hK hRsol hcont x hx y hy
    simpa [Prod.ext_iff] using h

/-! ### The corollary: reduction to one dimension (manuscript lines 614-648) -/

/-- `∂_X P = ∂_X Π = 0` on `Ω`: the constitutive laws with `K` diagonal, `K_xx > 0` and
positive coefficients turn vanishing horizontal fluxes into vanishing horizontal
derivatives (manuscript lines 614-618). -/
theorem dX_eq_zero (d : ProblemData) {β Kxx : ℝ} {u : Fields2D} (hu : IsSol2D d 0 β Kxx u)
    (hK : 0 < Kxx)
    (hpos : ∀ p ∈ openSlab 0 β, 0 < d.LamGN (u.P p) (u.Pi p) ∧ 0 < d.LamW (u.P p) (u.Pi p))
    (hflux : ∀ x ∈ Set.Icc 0 β, ∀ y ∈ Set.Ioo (0:ℝ) 1,
      (u.NN (x, y)).1 = 0 ∧ (u.NW (x, y)).1 = 0) :
    ∀ p ∈ openSlab 0 β, dX u.P p = 0 ∧ dX u.Pi p = 0 := by
  intro p hp
  obtain ⟨hLN, hLW⟩ := hpos p hp
  have hN : (u.NN p).1 = 0 := (hflux p.1 (Ioo_subset_Icc_self hp.1) p.2 hp.2).1
  have hW : (u.NW p).1 = 0 := (hflux p.1 (Ioo_subset_Icc_self hp.1) p.2 hp.2).2
  rw [hu.NN_law p hp] at hN
  rw [hu.NW_law p hp] at hW
  simp only at hN hW
  constructor
  · have hne : -(d.LamGN (u.P p) (u.Pi p)) * Kxx ≠ 0 :=
      mul_ne_zero (neg_ne_zero.mpr hLN.ne') hK.ne'
    rw [← mul_assoc] at hN
    exact (mul_eq_zero.mp hN).resolve_left hne
  · have hne : -(d.LamW (u.P p) (u.Pi p)) * Kxx ≠ 0 :=
      mul_ne_zero (neg_ne_zero.mpr hLW.ne') hK.ne'
    rw [← mul_assoc] at hW
    exact (mul_eq_zero.mp hW).resolve_left hne

/-- A `C¹` function on `Ω̄` whose horizontal derivative vanishes on `Ω` is constant along
every horizontal line `Y = y`, `0 < y < 1`, of the closed rectangle (constancy on the open
interval from `∂_X f = 0`, extended to the endpoints by continuity). -/
theorem sliceX_const_of_dX_zero {β : ℝ} (hβ : 0 < β) {f : ℝ × ℝ → ℝ}
    (hf : ContDiffOn ℝ 1 f (slab 0 β)) (h0 : ∀ p ∈ openSlab 0 β, dX f p = 0) {y : ℝ}
    (hy : y ∈ Ioo (0:ℝ) 1) :
    ∀ x ∈ Icc 0 β, ∀ x' ∈ Icc 0 β, f (x, y) = f (x', y) := by
  have hmaps : MapsTo (fun t : ℝ => (t, y)) (Icc 0 β) (slab 0 β) :=
    fun t ht => ⟨ht, hy.1.le, hy.2.le⟩
  have hc : ContinuousOn (fun t => f (t, y)) (Icc 0 β) :=
    hf.continuousOn.comp (Continuous.prodMk_left y).continuousOn hmaps
  have hd : DifferentiableOn ℝ (fun t => f (t, y)) (Ioo 0 β) := fun x hx => by
    have hpt : (x, y) ∈ openSlab 0 β := ⟨hx, hy⟩
    exact (sliceX_differentiableAt
      (differentiableAt_of_contDiffOn_slab hf hpt)).differentiableWithinAt
  have hd0 : ∀ x ∈ Ioo 0 β, deriv (fun t => f (t, y)) x = 0 := fun x hx => h0 (x, y) ⟨hx, hy⟩
  have hmid : β / 2 ∈ Ioo 0 β := ⟨by positivity, by linarith⟩
  have hEq : EqOn (fun t => f (t, y)) (fun _ => f (β / 2, y)) (Ioo 0 β) := fun x hx =>
    isOpen_Ioo.is_const_of_deriv_eq_zero isPreconnected_Ioo hd hd0 hx hmid
  have hEq' := hEq.of_subset_closure hc continuousOn_const Ioo_subset_Icc_self
    (closure_Ioo hβ.ne).symm.subset
  intro x hx x' hx'
  exact (hEq' hx).trans (hEq' hx').symm

/-- `P` and `Π` are independent of `X` on `Ω̄` (manuscript lines 614-618): along every
horizontal line `Y = y` of the closed rectangle, `P` and `Π` take the same value at any two
points. -/
theorem P_indep_X (d : ProblemData) {β Kxx : ℝ} (hβ : 0 < β) {u : Fields2D}
    (hu : IsSol2D d 0 β Kxx u) (hK : 0 < Kxx)
    (hpos : ∀ p ∈ openSlab 0 β, 0 < d.LamGN (u.P p) (u.Pi p) ∧ 0 < d.LamW (u.P p) (u.Pi p))
    (hflux : ∀ x ∈ Set.Icc 0 β, ∀ y ∈ Set.Ioo (0:ℝ) 1,
      (u.NN (x, y)).1 = 0 ∧ (u.NW (x, y)).1 = 0) :
    ∀ y ∈ Set.Ioo (0:ℝ) 1, ∀ x ∈ Set.Icc 0 β, ∀ x' ∈ Set.Icc 0 β,
      u.P (x, y) = u.P (x', y) ∧ u.Pi (x, y) = u.Pi (x', y) := by
  have hdX := dX_eq_zero d hu hK hpos hflux
  intro y hy x hx x' hx'
  exact ⟨sliceX_const_of_dX_zero hβ hu.P_c1 (fun p hp => (hdX p hp).1) hy x hx x' hx',
    sliceX_const_of_dX_zero hβ hu.Pi_c1 (fun p hp => (hdX p hp).2) hy x hx x' hx'⟩

/-- The vertical flux components are independent of `X` on `Ω` (manuscript lines 618-619):
by the constitutive laws, `N_y` at `(x, y)` is a function of the vertical slice of `P`, `Π`
at `x`, and these slices do not depend on `x`. -/
theorem flux_indep_X (d : ProblemData) {β Kxx : ℝ} (hβ : 0 < β) {u : Fields2D}
    (hu : IsSol2D d 0 β Kxx u) (hK : 0 < Kxx)
    (hpos : ∀ p ∈ openSlab 0 β, 0 < d.LamGN (u.P p) (u.Pi p) ∧ 0 < d.LamW (u.P p) (u.Pi p))
    (hflux : ∀ x ∈ Set.Icc 0 β, ∀ y ∈ Set.Ioo (0:ℝ) 1,
      (u.NN (x, y)).1 = 0 ∧ (u.NW (x, y)).1 = 0) :
    ∀ y ∈ Set.Ioo (0:ℝ) 1, ∀ x ∈ Set.Ioo 0 β, ∀ x' ∈ Set.Ioo 0 β,
      (u.NN (x, y)).2 = (u.NN (x', y)).2 ∧ (u.NW (x, y)).2 = (u.NW (x', y)).2 := by
  have hP := P_indep_X d hβ hu hK hpos hflux
  intro y hy x hx x' hx'
  have hpx : (x, y) ∈ openSlab 0 β := ⟨hx, hy⟩
  have hpx' : (x', y) ∈ openSlab 0 β := ⟨hx', hy⟩
  have hx0 := Ioo_subset_Icc_self hx
  have hx0' := Ioo_subset_Icc_self hx'
  have hPeq : u.P (x, y) = u.P (x', y) := (hP y hy x hx0 x' hx0').1
  have hPieq : u.Pi (x, y) = u.Pi (x', y) := (hP y hy x hx0 x' hx0').2
  -- the vertical slices at `x` and `x'` agree near `y`, so their derivatives agree
  have hdYP : dY u.P (x, y) = dY u.P (x', y) :=
    Filter.EventuallyEq.deriv_eq (Filter.eventually_of_mem (isOpen_Ioo.mem_nhds hy)
      fun t ht => (hP t ht x hx0 x' hx0').1)
  have hdYPi : dY u.Pi (x, y) = dY u.Pi (x', y) :=
    Filter.EventuallyEq.deriv_eq (Filter.eventually_of_mem (isOpen_Ioo.mem_nhds hy)
      fun t ht => (hP t ht x hx0 x' hx0').2)
  constructor
  · rw [hu.NN_law _ hpx, hu.NN_law _ hpx']
    simp only
    rw [hPeq, hPieq, hdYP]
  · rw [hu.NW_law _ hpx, hu.NW_law _ hpx']
    simp only
    rw [hPeq, hPieq, hdYPi]

/-- On a vertical slice `X = x₀` of `Ω`, the horizontal flux components vanish identically
in `x`, so their `∂_X` is zero and the divergence reduces to `∂_Y` of the vertical
component. -/
theorem dX_horizontal_eq_zero {β : ℝ} {N : ℝ × ℝ → ℝ × ℝ}
    (hN : ∀ x ∈ Set.Icc 0 β, ∀ y ∈ Set.Ioo (0:ℝ) 1, (N (x, y)).1 = 0) {x₀ y : ℝ}
    (hx₀ : x₀ ∈ Ioo 0 β) (hy : y ∈ Ioo (0:ℝ) 1) : dX (fun q => (N q).1) (x₀, y) = 0 := by
  show deriv (fun t => (N (t, y)).1) x₀ = 0
  have h : (fun t => (N (t, y)).1) =ᶠ[nhds x₀] fun _ => (0:ℝ) :=
    Filter.eventually_of_mem (isOpen_Ioo.mem_nhds hx₀)
      fun t ht => hN t (Ioo_subset_Icc_self ht) y hy
  rw [h.deriv_eq, deriv_const]

/-- The one-dimensional system (`eqs:33`, `eqs:34`) on the vertical slice `X = x₀`,
`0 < x₀ < β`, with `p(Y) = P(x₀, Y)`, `π(Y) = Π(x₀, Y)`, `n^N(Y) = N^N_y(x₀, Y)`,
`n^W(Y) = N^W_y(x₀, Y)`: on `(0, φ) ∪ (φ, 1)`,
`d n^N / dY = 1_{Y ≤ φ} (P_+ - p)` (`eq:33a`), `n^N = Λ_G^N(p, π) K_yy (-dp/dY)`
(`eq:33b`, `eq:33c`), `d n^W / dY = 0` (`eq:34a`) and `n^W = Λ^W(p, π) K_yy (-dπ/dY)`
(`eq:34b`, `eq:34c`). The divergence reduces to `∂_Y` because the horizontal components
vanish identically (`lemma_symmetry`). -/
theorem oneD_system (d : ProblemData) {β Kxx : ℝ} {u : Fields2D} (hu : IsSol2D d 0 β Kxx u)
    (hflux : ∀ x ∈ Set.Icc 0 β, ∀ y ∈ Set.Ioo (0:ℝ) 1,
      (u.NN (x, y)).1 = 0 ∧ (u.NW (x, y)).1 = 0)
    {x₀ : ℝ} (hx₀ : x₀ ∈ Set.Ioo 0 β) :
    ∀ y ∈ Set.Ioo 0 d.φ ∪ Set.Ioo d.φ 1,
      deriv (fun t => (u.NN (x₀, t)).2) y = (if y ≤ d.φ then d.Pplus - u.P (x₀, y) else 0) ∧
      (u.NN (x₀, y)).2 =
        d.LamGN (u.P (x₀, y)) (u.Pi (x₀, y)) * (d.Kyy * (-(deriv (fun t => u.P (x₀, t)) y))) ∧
      deriv (fun t => (u.NW (x₀, t)).2) y = 0 ∧
      (u.NW (x₀, y)).2 =
        d.LamW (u.P (x₀, y)) (u.Pi (x₀, y)) * (d.Kyy * (-(deriv (fun t => u.Pi (x₀, t)) y))) := by
  intro y hy
  have hy01 : y ∈ Ioo (0:ℝ) 1 := by
    rcases hy with hy | hy
    · exact ⟨hy.1, hy.2.trans d.φ_lt_one⟩
    · exact ⟨d.φ_pos.trans hy.1, hy.2⟩
  have hstrip : (x₀, y) ∈ stripLow 0 β d.φ ∪ stripHigh 0 β d.φ := by
    rcases hy with hy | hy
    · exact Or.inl ⟨hx₀, hy⟩
    · exact Or.inr ⟨hx₀, hy⟩
  have hopen : (x₀, y) ∈ openSlab 0 β := ⟨hx₀, hy01⟩
  have hNN0 : dX (fun q => (u.NN q).1) (x₀, y) = 0 :=
    dX_horizontal_eq_zero (fun x hx y hy => (hflux x hx y hy).1) hx₀ hy01
  have hNW0 : dX (fun q => (u.NW q).1) (x₀, y) = 0 :=
    dX_horizontal_eq_zero (fun x hx y hy => (hflux x hx y hy).2) hx₀ hy01
  have hbalN := hu.NN_balance _ hstrip
  have hbalW := hu.NW_balance _ hstrip
  unfold divg at hbalN hbalW
  rw [hNN0, zero_add] at hbalN
  rw [hNW0, zero_add] at hbalW
  have hlawN := hu.NN_law _ hopen
  have hlawW := hu.NW_law _ hopen
  refine ⟨hbalN, ?_, hbalW, ?_⟩
  · rw [hlawN]
    simp only
    show -(d.LamGN (u.P (x₀, y)) (u.Pi (x₀, y))) * (d.Kyy * deriv (fun t => u.P (x₀, t)) y) = _
    ring
  · rw [hlawW]
    simp only
    show -(d.LamW (u.P (x₀, y)) (u.Pi (x₀, y))) * (d.Kyy * deriv (fun t => u.Pi (x₀, t)) y) = _
    ring

end

end FlowCell.Symmetry
