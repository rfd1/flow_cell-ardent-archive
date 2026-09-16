import Mathlib

/-!
# The Kirchhoff transform `Φ` and its inverse `Ψ`

This module formalizes the analytic properties of the Kirchhoff map used to define the
complementary pressure `Π := P + Φ(s)` in `submission/manuscript_tipm.tex` (the paragraph
introducing the Kirchhoff map, lines 446-487), together with the "Inverse tangent" proposition of
`latex/kirchhoff_inverse_implementation_note.tex` (lines 109-121; the same identity is the analytic
Jacobian tangent of the manuscript, lines 1214-1228).

The manuscript defines

* `Λ^W(s) := P_G^w λ_G(s) + ν λ_L(s)` (`LamW`),
* `Φ(s) := ∫_s^1 ν λ_L(σ) P_c'(σ) / Λ^W(σ) dσ` (`Phi`, with integrand `integrand`),

and claims that on any compact admissible saturation interval `I_s = [s₋, s₊] ⊂ (0, 1]`

* `Φ'(s) = −ν λ_L(s) P_c'(s) / Λ^W(s) > 0`, so `Φ` is strictly increasing with derivative bounded
  away from zero (`Phi_hasDerivAt`, `Phi_strictMonoOn`, `exists_deriv_floor`);
* the inverse `Ψ := (Φ|_{I_s})⁻¹` exists on `Φ(I_s) = [Φ(s₋), Φ(s₊)]` (`Psi`, `Psi_Phi`, `Phi_Psi`,
  `image_Icc`), and `Ψ` and `Ψ' = 1/(Φ' ∘ Ψ)` are bounded there (`Psi_lipschitzOnWith`,
  `Psi_hasDerivAt`, `Psi_deriv_formula`);
* if `1 ∈ I_s` then `Ψ(0) = 1` (`Psi_zero`).

Sign convention: the integrand `ν λ_L P_c' / Λ^W` is negative, so `Φ ≤ 0` with `Φ(1) = 0`
(`Phi_nonpos`, `Phi_one`) and `Φ' = -integrand > 0`.

The module is self-contained: it is parametrized by the closure functions `λ_G, λ_L, P_c'` and the
constants `P_G^w, ν`, and takes as hypotheses (bundled in `AdmissibleInterval`) exactly the two
analytic facts the manuscript derives from its closure assumptions (`Assumption ass:closures`): the
integrand is continuous on `[s₋, 1]`, and `Φ' > 0` on `[s₋, 1]`. The closure-level facts that
discharge these hypotheses live in another module.

Naming: the paper's endpoints `s₋`, `s₊` are the Lean variables `sm`, `sp` (the subscript minus
sign is not a legal identifier character in Lean 4).
-/

namespace FlowCell.Kirchhoff

open Set MeasureTheory

section Defs

variable (PGw ν : ℝ) (lamG lamL pc' : ℝ → ℝ)

/-- The wetting-phase weighted total mobility `Λ^W(s) := P_G^w λ_G(s) + ν λ_L(s)`
(manuscript, line 460). -/
noncomputable def LamW (s : ℝ) : ℝ := PGw * lamG s + ν * lamL s

/-- The integrand `ν λ_L(σ) P_c'(σ) / Λ^W(σ)` of the Kirchhoff map (manuscript, lines 449-457).
Its negative is `Φ'`. -/
noncomputable def integrand (σ : ℝ) : ℝ := ν * lamL σ * pc' σ / LamW PGw ν lamG lamL σ

/-- The Kirchhoff map `Φ(s) := ∫_s^1 ν λ_L(σ) P_c'(σ) / Λ^W(σ) dσ` (manuscript, lines 449-457). -/
noncomputable def Phi (s : ℝ) : ℝ := ∫ σ in s..1, integrand PGw ν lamG lamL pc' σ

variable (sm sp : ℝ)

/-- A compact admissible saturation interval `I_s = [s₋, s₊] ⊂ (0, 1]` (manuscript, lines 474-476;
here `sm = s₋`, `sp = s₊`) together with the two analytic facts about the integrand of `Φ` that
the manuscript derives from its closure assumptions: continuity on `[s₋, 1]`, and
`Φ' = -integrand > 0` on `[s₋, 1]`. Continuity is required on all of `[s₋, 1]` (not only on
`I_s`) because `Φ` integrates from `s` to `1`; this is what makes `Φ` differentiable on `I_s`. -/
structure AdmissibleInterval : Prop where
  /-- `sm < sp`: the interval is non-degenerate. -/
  lt : sm < sp
  /-- `I_s ⊂ (0, 1]`. -/
  sub : Icc sm sp ⊆ Ioc 0 1
  /-- The integrand of `Φ` is continuous on `[sm, 1]`. -/
  cont : ContinuousOn (integrand PGw ν lamG lamL pc') (Icc sm 1)
  /-- `Φ'(s) = -ν λ_L(s) P_c'(s) / Λ^W(s) > 0` on `[sm, 1]` (manuscript, lines 471-473). -/
  deriv_pos : ∀ s ∈ Icc sm 1, 0 < -(integrand PGw ν lamG lamL pc' s)

/-- The inverse `Ψ := (Φ|_{I_s})⁻¹` of the Kirchhoff map restricted to `I_s = [sm, sp]`
(manuscript, lines 477-481), realized as `Function.invFunOn`. Its defining properties on
`Φ(I_s) = [Φ(sm), Φ(sp)]` are `Psi_Phi`, `Phi_Psi` and `Psi_mapsTo`. -/
noncomputable def Psi : ℝ → ℝ := Function.invFunOn (Phi PGw ν lamG lamL pc') (Icc sm sp)

end Defs

section Properties

variable {PGw ν : ℝ} {lamG lamL pc' : ℝ → ℝ} {sm sp : ℝ}

local notation "Φ" => Phi PGw ν lamG lamL pc'
local notation "Ψ" => Psi PGw ν lamG lamL pc' sm sp

/-! ### Elementary consequences of admissibility -/

/-- `sp ≤ 1` (from `I_s ⊂ (0, 1]`). -/
theorem AdmissibleInterval.sup_le_one (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) :
    sp ≤ 1 :=
  (h.sub (right_mem_Icc.2 h.lt.le)).2

/-- `sm ≤ 1`. -/
theorem AdmissibleInterval.le_one (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) :
    sm ≤ 1 :=
  h.lt.le.trans h.sup_le_one

/-- `0 < sm` (from `I_s ⊂ (0, 1]`). -/
theorem AdmissibleInterval.pos (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) : 0 < sm :=
  (h.sub (left_mem_Icc.2 h.lt.le)).1

/-- `1 ∈ [sm, 1]`. -/
theorem AdmissibleInterval.one_mem (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) :
    (1 : ℝ) ∈ Icc sm 1 :=
  right_mem_Icc.2 h.le_one

/-- `I_s = [sm, sp] ⊆ [sm, 1]`, the set on which `Φ` is differentiable. -/
theorem AdmissibleInterval.Icc_subset (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) :
    Icc sm sp ⊆ Icc sm 1 :=
  Icc_subset_Icc_right h.sup_le_one

/-- `Λ^W` does not vanish on `[sm, 1]`: if it did, the integrand would be `0` there
(`x / 0 = 0`), contradicting `Φ' > 0`. (The manuscript, lines 462-470, derives positivity of
`Λ^W` from the closure assumptions; here only non-vanishing is needed and it already follows
from `deriv_pos`.) -/
theorem LamW_ne_zero (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) {s : ℝ}
    (hs : s ∈ Icc sm 1) : LamW PGw ν lamG lamL s ≠ 0 := by
  intro h0
  have hpos := h.deriv_pos s hs
  rw [integrand, h0, div_zero, neg_zero] at hpos
  exact lt_irrefl 0 hpos

/-! ### `Φ`: value at `1`, derivative, continuity, monotonicity -/

/-- `Φ(1) = 0`: the Kirchhoff map vanishes at full saturation (manuscript sign convention;
this is what makes `Ψ(0) = 1` in `Psi_zero`). -/
theorem Phi_one : Phi PGw ν lamG lamL pc' 1 = 0 :=
  intervalIntegral.integral_same

/-- The integrand of `Φ` is interval-integrable on `[x, 1]` for every `x ∈ [sm, 1]`. -/
theorem integrand_intervalIntegrable (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) {x : ℝ}
    (hx : x ∈ Icc sm 1) :
    IntervalIntegrable (integrand PGw ν lamG lamL pc') volume x 1 :=
  ContinuousOn.intervalIntegrable_of_Icc hx.2 (h.cont.mono (Icc_subset_Icc_left hx.1))

/-- Derivative of `Φ` within `[sm, 1]` (one-sided at the endpoints):
`Φ'(x) = -ν λ_L(x) P_c'(x) / Λ^W(x)` (manuscript, lines 471-473). The derivative in the lower
integration limit is minus the integrand. -/
theorem Phi_hasDerivWithinAt (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) {x : ℝ}
    (hx : x ∈ Icc sm 1) :
    HasDerivWithinAt Φ (-(integrand PGw ν lamG lamL pc' x)) (Icc sm 1) x := by
  have : Fact (x ∈ Icc sm 1) := ⟨hx⟩
  exact intervalIntegral.integral_hasDerivWithinAt_left (integrand_intervalIntegrable h hx)
    (h.cont.stronglyMeasurableAtFilter_nhdsWithin measurableSet_Icc x) (h.cont x hx)

/-- Two-sided derivative of `Φ` at interior points of `[sm, 1]`:
`Φ'(x) = -ν λ_L(x) P_c'(x) / Λ^W(x)` (manuscript, lines 471-473). -/
theorem Phi_hasDerivAt (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) {x : ℝ}
    (hx : x ∈ Ioo sm 1) :
    HasDerivAt Φ (-(integrand PGw ν lamG lamL pc' x)) x :=
  (Phi_hasDerivWithinAt h (Ioo_subset_Icc_self hx)).hasDerivAt (Icc_mem_nhds hx.1 hx.2)

/-- `Φ` is continuous on `[sm, 1]`. -/
theorem Phi_continuousOn (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) :
    ContinuousOn Φ (Icc sm 1) :=
  fun _ hx => (Phi_hasDerivWithinAt h hx).continuousWithinAt

/-- `Φ` is strictly increasing on `[sm, 1]` (manuscript, lines 474-476: "Φ is strictly
increasing" on the admissible interval), because `Φ' > 0` on the interior. -/
theorem Phi_strictMonoOn (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) :
    StrictMonoOn Φ (Icc sm 1) := by
  refine strictMonoOn_of_deriv_pos (convex_Icc sm 1) (Phi_continuousOn h) fun x hx => ?_
  rw [interior_Icc] at hx
  rw [(Phi_hasDerivAt h hx).deriv]
  exact h.deriv_pos x (Ioo_subset_Icc_self hx)

/-- `Φ ≤ 0` on `[sm, 1]`: the integrand is negative and `Φ(1) = 0`. -/
theorem Phi_nonpos (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) {s : ℝ}
    (hs : s ∈ Icc sm 1) : Φ s ≤ 0 :=
  le_of_le_of_eq ((Phi_strictMonoOn h).monotoneOn hs h.one_mem hs.2) Phi_one

/-- `Φ < 0` strictly below full saturation. -/
theorem Phi_neg_of_lt_one (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) {s : ℝ}
    (hs : s ∈ Icc sm 1) (hlt : s < 1) : Φ s < 0 :=
  lt_of_lt_of_eq (Phi_strictMonoOn h hs h.one_mem hlt) Phi_one

/-- `Φ'` is bounded away from zero on `[sm, 1]` (manuscript, line 476: "derivative bounded away
from zero"): there is `c > 0` with `c ≤ Φ'(x) = -integrand(x)` for all `x ∈ [sm, 1]`. -/
theorem exists_deriv_floor (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) :
    ∃ c > 0, ∀ x ∈ Icc sm 1, c ≤ -(integrand PGw ν lamG lamL pc' x) := by
  obtain ⟨x₀, hx₀, hmin⟩ :=
    isCompact_Icc.exists_isMinOn (nonempty_Icc.2 h.le_one) h.cont.neg
  exact ⟨-(integrand PGw ν lamG lamL pc' x₀), h.deriv_pos x₀ hx₀,
    fun x hx => isMinOn_iff.1 hmin x hx⟩

/-! ### The image `Φ(I_s)` and the inverse `Ψ` -/

/-- `Φ(I_s) = [Φ(sm), Φ(sp)]`: the image of the admissible interval is the closed interval
between the endpoint values (manuscript, line 480: `η ∈ Φ(I_s)`). -/
theorem image_Icc (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) :
    Φ '' Icc sm sp = Icc (Φ sm) (Φ sp) :=
  ContinuousOn.image_Icc_of_monotoneOn h.lt.le ((Phi_continuousOn h).mono h.Icc_subset)
    ((Phi_strictMonoOn h).mono h.Icc_subset).monotoneOn

/-- `Ψ ∘ Φ = id` on `I_s`: `Ψ` is a left inverse of `Φ|_{I_s}` (manuscript, line 479). -/
theorem Psi_Phi (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) {s : ℝ}
    (hs : s ∈ Icc sm sp) : Ψ (Φ s) = s :=
  ((Phi_strictMonoOn h).mono h.Icc_subset).injOn.leftInvOn_invFunOn hs

/-- `Ψ` maps `Φ(I_s) = [Φ(sm), Φ(sp)]` into `I_s = [sm, sp]`. -/
theorem Psi_mapsTo (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) :
    MapsTo Ψ (Icc (Φ sm) (Φ sp)) (Icc sm sp) := by
  intro z hz
  rw [← image_Icc h] at hz
  exact Function.invFunOn_mem ((mem_image _ _ _).1 hz)

/-- `Φ ∘ Ψ = id` on `Φ(I_s)`: `Ψ` is a right inverse of `Φ|_{I_s}` (manuscript, line 480:
`s = Ψ(Π - P)`). -/
theorem Phi_Psi (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) {z : ℝ}
    (hz : z ∈ Icc (Φ sm) (Φ sp)) : Φ (Ψ z) = z := by
  rw [← image_Icc h] at hz
  exact Function.invFunOn_eq ((mem_image _ _ _).1 hz)

/-- `Ψ` is strictly increasing on `Φ(I_s)`. -/
theorem Psi_strictMonoOn (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) :
    StrictMonoOn Ψ (Icc (Φ sm) (Φ sp)) := by
  intro z₁ hz₁ z₂ hz₂ hlt
  have hm := (Phi_strictMonoOn h).mono h.Icc_subset
  rw [← hm.lt_iff_lt (Psi_mapsTo h hz₁) (Psi_mapsTo h hz₂), Phi_Psi h hz₁, Phi_Psi h hz₂]
  exact hlt

/-- Boundedness of `Ψ'` in Lipschitz form (manuscript, lines 481-483: `Ψ' = 1/(Φ' ∘ Ψ)` is
bounded on `Φ(I_s)`): `Ψ` is Lipschitz on `Φ(I_s)` with constant `1/c`, where `c > 0` is the
floor of `Φ'` on `[sm, 1]` from `exists_deriv_floor`. Proved via the mean value inequality
`c (y - x) ≤ Φ(y) - Φ(x)` for `Φ`, so no endpoint derivatives of `Ψ` are needed. -/
theorem Psi_lipschitzOnWith (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) :
    ∃ Kc : NNReal, LipschitzOnWith Kc Ψ (Icc (Φ sm) (Φ sp)) := by
  obtain ⟨c, hc, hcle⟩ := exists_deriv_floor h
  -- mean value inequality for `Φ` on `[sm, 1]` with derivative floor `c`
  have hmvt : ∀ x ∈ Icc sm 1, ∀ y ∈ Icc sm 1, x ≤ y → c * (y - x) ≤ Φ y - Φ x := by
    refine (convex_Icc sm 1).mul_sub_le_image_sub_of_le_deriv (Phi_continuousOn h) ?_ ?_
    · intro x hx
      rw [interior_Icc] at hx
      exact (Phi_hasDerivAt h hx).differentiableAt.differentiableWithinAt
    · intro x hx
      rw [interior_Icc] at hx
      rw [(Phi_hasDerivAt h hx).deriv]
      exact hcle x (Ioo_subset_Icc_self hx)
  -- the one-sided estimate `Ψ z₂ - Ψ z₁ ≤ (z₂ - z₁) / c` for `z₁ ≤ z₂`
  have key : ∀ z₁ ∈ Icc (Φ sm) (Φ sp), ∀ z₂ ∈ Icc (Φ sm) (Φ sp), z₁ ≤ z₂ →
      Ψ z₂ - Ψ z₁ ≤ 1 / c * (z₂ - z₁) := by
    intro z₁ hz₁ z₂ hz₂ hle
    have h₁ := h.Icc_subset (Psi_mapsTo h hz₁)
    have h₂ := h.Icc_subset (Psi_mapsTo h hz₂)
    have hle' : Ψ z₁ ≤ Ψ z₂ := (Psi_strictMonoOn h).monotoneOn hz₁ hz₂ hle
    have hcm : c * (Ψ z₂ - Ψ z₁) ≤ z₂ - z₁ := by
      have := hmvt _ h₁ _ h₂ hle'
      rwa [Phi_Psi h hz₁, Phi_Psi h hz₂] at this
    rw [div_mul_eq_mul_div, one_mul, le_div_iff₀ hc, mul_comm]
    exact hcm
  refine ⟨Real.toNNReal (1 / c), LipschitzOnWith.of_dist_le_mul fun x hx y hy => ?_⟩
  rw [Real.coe_toNNReal _ (one_div_pos.2 hc).le, Real.dist_eq, Real.dist_eq]
  rcases le_total x y with hxy | hxy
  · rw [abs_of_nonpos (sub_nonpos.2 ((Psi_strictMonoOn h).monotoneOn hx hy hxy)),
      abs_of_nonpos (sub_nonpos.2 hxy), neg_sub, neg_sub]
    exact key x hx y hy hxy
  · rw [abs_of_nonneg (sub_nonneg.2 ((Psi_strictMonoOn h).monotoneOn hy hx hxy)),
      abs_of_nonneg (sub_nonneg.2 hxy)]
    exact key y hy x hx hxy

/-- `Ψ` is continuous on `Φ(I_s)` (manuscript, line 483: `Ψ` is bounded and, at `η = 0`,
understood by continuous extension). -/
theorem Psi_continuousOn (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) :
    ContinuousOn Ψ (Icc (Φ sm) (Φ sp)) := by
  obtain ⟨_, hK⟩ := Psi_lipschitzOnWith h
  exact hK.continuousOn

/-- Interior points of `Φ(I_s)` are sent by `Ψ` to interior points of `I_s`. -/
theorem Psi_mem_Ioo (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) {z : ℝ}
    (hz : z ∈ Ioo (Φ sm) (Φ sp)) : Ψ z ∈ Ioo sm sp := by
  have hz' := Ioo_subset_Icc_self hz
  have hmem := Psi_mapsTo h hz'
  refine ⟨lt_of_le_of_ne hmem.1 fun heq => ?_, lt_of_le_of_ne hmem.2 fun heq => ?_⟩
  · have := Phi_Psi h hz'
    rw [← heq] at this
    exact hz.1.ne this
  · have := Phi_Psi h hz'
    rw [heq] at this
    exact hz.2.ne' this

/-! ### Inverse tangent -/

/-- **Inverse tangent** (Kirchhoff note, Proposition "Inverse tangent", lines 109-121; manuscript,
lines 1214-1228): at interior points `z` of `Φ(I_s)`, `Ψ` is differentiable with
`Ψ'(z) = 1 / Φ'(Ψ(z))`, where `Φ'(s) = -integrand(s)`. -/
theorem Psi_hasDerivAt (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) {z : ℝ}
    (hz : z ∈ Ioo (Φ sm) (Φ sp)) :
    HasDerivAt Ψ (1 / -(integrand PGw ν lamG lamL pc' (Ψ z))) z := by
  have hz' := Ioo_subset_Icc_self hz
  have hcont : ContinuousAt Ψ z :=
    (Psi_continuousOn h).continuousAt (Icc_mem_nhds hz.1 hz.2)
  have hΦ : HasDerivAt Φ (-(integrand PGw ν lamG lamL pc' (Ψ z))) (Ψ z) :=
    Phi_hasDerivAt h (Ioo_subset_Ioo_right h.sup_le_one (Psi_mem_Ioo h hz))
  have hne : -(integrand PGw ν lamG lamL pc' (Ψ z)) ≠ 0 :=
    (h.deriv_pos _ (h.Icc_subset (Psi_mapsTo h hz'))).ne'
  have hfg : ∀ᶠ y in nhds z, Φ (Ψ y) = y :=
    Filter.eventually_of_mem (Ioo_mem_nhds hz.1 hz.2) fun y hy =>
      Phi_Psi h (Ioo_subset_Icc_self hy)
  rw [one_div]
  exact HasDerivAt.of_local_left_inverse hcont hΦ hne hfg

/-- The inverse tangent in the paper's closed form (Kirchhoff note, Proposition "Inverse
tangent"; manuscript, lines 1214-1228):
`Ψ'(z) = (P_G^w λ_G(s) + ν λ_L(s)) / (-ν λ_L(s) P_c'(s))` with `s = Ψ(z)`. -/
theorem Psi_deriv_formula (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) {z : ℝ}
    (hz : z ∈ Ioo (Φ sm) (Φ sp)) :
    HasDerivAt Ψ
      (LamW PGw ν lamG lamL (Ψ z) / (-(ν * lamL (Ψ z) * pc' (Ψ z)))) z := by
  refine (Psi_hasDerivAt h hz).congr_deriv ?_
  unfold integrand
  rw [div_neg, div_neg, one_div_div]

/-! ### The endpoint value `Ψ(0) = 1` -/

/-- If `1 ∈ I_s` (that is, `sp = 1`) then `Ψ(0) = 1` (manuscript, lines 483-484: the endpoint
value understood by continuous extension is, in this formalization, an honest value of `Ψ`,
since `Φ(1) = 0` and `Ψ ∘ Φ = id` on `I_s`). -/
theorem Psi_zero (h : AdmissibleInterval PGw ν lamG lamL pc' sm sp) (h1 : sp = 1) :
    Ψ 0 = 1 := by
  subst h1
  have := Psi_Phi h (right_mem_Icc.2 h.lt.le)
  rwa [Phi_one] at this

end Properties

end FlowCell.Kirchhoff
