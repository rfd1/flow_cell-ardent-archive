import FlowCell.Kirchhoff.Transform
import FlowCell.Closures.Derived

/-!
# The Kirchhoff map under Assumption 2

This module specializes the parametrized Kirchhoff module `FlowCell.Kirchhoff` (the map `Φ`,
its inverse `Ψ`, and the `AdmissibleInterval` hypothesis of `Transform.lean`) to the closure
structure `ClosureAssumptions` (Assumption 2, `ass:closures`). It renders the Kirchhoff-map
paragraph of `submission/manuscript_tipm.tex`, lines 446-487:

* `Φ(s) := ∫_s^1 ν λ_L(σ) P_c'(σ) / Λ^W(σ) dσ` with `Λ^W := P_G^w λ_G + ν λ_L` (lines 447-456;
  `Phi`, `LamW_eq`);
* `Φ' = -ν λ_L P_c' / Λ^W > 0` on `(0, 1]`, so on any compact admissible saturation interval
  `I_s = [s₋, s₊] ⊂ (0, 1]` the map `Φ` is strictly increasing with derivative bounded away from
  zero (lines 472-477; `admissibleInterval`, `Phi_hasDerivAt`, `Phi_strictMonoOn`,
  `exists_Phi_deriv_floor`, and `Phi_strictMonoOn_Ioc` on the whole range `(0, 1]`);
* the inverse `Ψ := (Φ|_{I_s})⁻¹` on `Φ(I_s)`, with `Ψ` and `Ψ' = 1/(Φ' ∘ Ψ)` bounded there
  (lines 478-486; `Psi`, `Psi_Phi`, `Phi_Psi`, `Psi_lipschitzOnWith`, `Psi_hasDerivAt`,
  `Psi_deriv_formula`);
* `Ψ(0) = 1` when `1 ∈ I_s` (lines 486-487; `Psi_zero`).

The two analytic hypotheses bundled in `Kirchhoff.AdmissibleInterval` (continuity of the
integrand on `[s₋, 1]` and `Φ' > 0` there) are discharged by `Phi_integrand_continuousOn` and
`Phi_deriv_pos` of `FlowCell.Closures.Derived`, so every fact below takes only the interval data
`0 < s₋ < s₊ ≤ 1` (Lean variables `sm`, `sp`) as hypotheses and is a one-line application of the
corresponding parametrized theorem. Derivatives are stated in the paper's form
`-(ν λ_L(x) P_c'(x)) / Λ^W(x)`; the parametrized module writes `-(integrand x)` instead, and
`neg_integrand_eq` bridges the two.
-/

namespace FlowCell.ClosureAssumptions

open Set

variable (C : ClosureAssumptions)

/-! ### The parametrized objects, specialized to `C` -/

/-- The two definitions of `Λ^W = P_G^w λ_G + ν λ_L` (manuscript, line 456) agree: the one of
the parametrized Kirchhoff module and the one of `FlowCell.Closures.Derived`. -/
theorem LamW_eq : Kirchhoff.LamW C.PGw C.ν C.lamG C.lamL = C.LamW := rfl

/-- The integrand `ν λ_L P_c' / Λ^W` of the Kirchhoff map (manuscript, lines 449-455), written
with the closure fields of `C`. -/
theorem integrand_eq :
    Kirchhoff.integrand C.PGw C.ν C.lamG C.lamL C.pc' =
      fun s => C.ν * C.lamL s * C.pc' s / C.LamW s := rfl

/-- `Φ' = -integrand` in the paper's form `-ν λ_L(x) P_c'(x) / Λ^W(x)` (manuscript,
lines 472-474). -/
theorem neg_integrand_eq (x : ℝ) :
    -(Kirchhoff.integrand C.PGw C.ν C.lamG C.lamL C.pc' x) =
      -(C.ν * C.lamL x * C.pc' x) / C.LamW x :=
  (neg_div _ _).symm

/-- The Kirchhoff map `Φ(s) := ∫_s^1 ν λ_L(σ) P_c'(σ) / Λ^W(σ) dσ` of the closures `C`
(manuscript, lines 447-456). -/
noncomputable def Phi : ℝ → ℝ := Kirchhoff.Phi C.PGw C.ν C.lamG C.lamL C.pc'

/-- `Phi` unfolds to the parametrized Kirchhoff map. -/
theorem Phi_def : C.Phi = Kirchhoff.Phi C.PGw C.ν C.lamG C.lamL C.pc' := rfl

/-- The inverse `Ψ := (Φ|_{I_s})⁻¹` of the Kirchhoff map of `C` on the admissible interval
`I_s = [sm, sp]` (manuscript, lines 478-483; here `sm = s₋`, `sp = s₊`). -/
noncomputable def Psi (sm sp : ℝ) : ℝ → ℝ :=
  Kirchhoff.Psi C.PGw C.ν C.lamG C.lamL C.pc' sm sp

/-- `Psi` unfolds to the parametrized inverse. -/
theorem Psi_def (sm sp : ℝ) :
    C.Psi sm sp = Kirchhoff.Psi C.PGw C.ν C.lamG C.lamL C.pc' sm sp := rfl

/-! ### Admissibility of compact intervals `[s₋, s₊] ⊂ (0, 1]` -/

/-- Every compact interval `I_s = [sm, sp]` with `0 < sm < sp ≤ 1` is admissible for the
Kirchhoff map of `C` (manuscript, lines 475-477): the integrand is continuous on `[sm, 1]`
(`Phi_integrand_continuousOn`) and `Φ' > 0` there (`Phi_deriv_pos`), both consequences of
`ass:closures`. -/
theorem admissibleInterval {sm sp : ℝ} (hsm : 0 < sm) (hlt : sm < sp) (hsp : sp ≤ 1) :
    Kirchhoff.AdmissibleInterval C.PGw C.ν C.lamG C.lamL C.pc' sm sp :=
  ⟨hlt, Icc_subset_Ioc hsm hsp,
    C.Phi_integrand_continuousOn.mono (Icc_subset_Ioc_left hsm),
    fun s hs => by
      rw [neg_integrand_eq]
      exact C.Phi_deriv_pos s (Icc_subset_Ioc_left hsm hs)⟩

/-! ### `Φ` on a compact admissible interval -/

section Interval

variable {sm sp : ℝ}

/-- `Φ(1) = 0`: the Kirchhoff map vanishes at full saturation (manuscript sign convention,
lines 449-455). -/
theorem Phi_one : C.Phi 1 = 0 :=
  Kirchhoff.Phi_one

/-- Derivative of `Φ` within `[sm, 1]` (one-sided at the endpoints):
`Φ'(x) = -ν λ_L(x) P_c'(x) / Λ^W(x)` (manuscript, lines 472-474). -/
theorem Phi_hasDerivWithinAt (hsm : 0 < sm) (hlt : sm < sp) (hsp : sp ≤ 1) {x : ℝ}
    (hx : x ∈ Icc sm 1) :
    HasDerivWithinAt C.Phi (-(C.ν * C.lamL x * C.pc' x) / C.LamW x) (Icc sm 1) x :=
  (Kirchhoff.Phi_hasDerivWithinAt (C.admissibleInterval hsm hlt hsp) hx).congr_deriv
    (C.neg_integrand_eq x)

/-- Two-sided derivative of `Φ` at interior points of `[sm, 1]`:
`Φ'(x) = -ν λ_L(x) P_c'(x) / Λ^W(x)` (manuscript, lines 472-474). -/
theorem Phi_hasDerivAt (hsm : 0 < sm) (hlt : sm < sp) (hsp : sp ≤ 1) {x : ℝ}
    (hx : x ∈ Ioo sm 1) :
    HasDerivAt C.Phi (-(C.ν * C.lamL x * C.pc' x) / C.LamW x) x :=
  (Kirchhoff.Phi_hasDerivAt (C.admissibleInterval hsm hlt hsp) hx).congr_deriv
    (C.neg_integrand_eq x)

/-- `Φ` is continuous on `[sm, 1]`. -/
theorem Phi_continuousOn (hsm : 0 < sm) (hlt : sm < sp) (hsp : sp ≤ 1) :
    ContinuousOn C.Phi (Icc sm 1) :=
  Kirchhoff.Phi_continuousOn (C.admissibleInterval hsm hlt hsp)

/-- `Φ` is strictly increasing on `[sm, 1]` (manuscript, lines 475-477). -/
theorem Phi_strictMonoOn (hsm : 0 < sm) (hlt : sm < sp) (hsp : sp ≤ 1) :
    StrictMonoOn C.Phi (Icc sm 1) :=
  Kirchhoff.Phi_strictMonoOn (C.admissibleInterval hsm hlt hsp)

/-- `Φ ≤ 0` on `[sm, 1]`: the integrand is negative and `Φ(1) = 0`. -/
theorem Phi_nonpos (hsm : 0 < sm) (hlt : sm < sp) (hsp : sp ≤ 1) {s : ℝ}
    (hs : s ∈ Icc sm 1) : C.Phi s ≤ 0 :=
  Kirchhoff.Phi_nonpos (C.admissibleInterval hsm hlt hsp) hs

/-- `Φ'` is bounded away from zero on `[sm, 1]` (manuscript, line 477: "derivative bounded
away from zero"): there is `c > 0` with `c ≤ Φ'(x) = -ν λ_L(x) P_c'(x) / Λ^W(x)` for all
`x ∈ [sm, 1]`. -/
theorem exists_Phi_deriv_floor (hsm : 0 < sm) (hlt : sm < sp) (hsp : sp ≤ 1) :
    ∃ c > 0, ∀ x ∈ Icc sm 1, c ≤ -(C.ν * C.lamL x * C.pc' x) / C.LamW x := by
  obtain ⟨c, hc, hle⟩ := Kirchhoff.exists_deriv_floor (C.admissibleInterval hsm hlt hsp)
  exact ⟨c, hc, fun x hx => by
    rw [← C.neg_integrand_eq]
    exact hle x hx⟩

/-! ### The inverse `Ψ` on `Φ(I_s)` -/

/-- `Φ(I_s) = [Φ(sm), Φ(sp)]`: the image of the admissible interval is the closed interval
between the endpoint values (manuscript, line 482: `η ∈ Φ(I_s)`). -/
theorem image_Icc (hsm : 0 < sm) (hlt : sm < sp) (hsp : sp ≤ 1) :
    C.Phi '' Icc sm sp = Icc (C.Phi sm) (C.Phi sp) :=
  Kirchhoff.image_Icc (C.admissibleInterval hsm hlt hsp)

/-- `Ψ ∘ Φ = id` on `I_s`: `Ψ` is a left inverse of `Φ|_{I_s}` (manuscript, line 481). -/
theorem Psi_Phi (hsm : 0 < sm) (hlt : sm < sp) (hsp : sp ≤ 1) {s : ℝ}
    (hs : s ∈ Icc sm sp) : C.Psi sm sp (C.Phi s) = s :=
  Kirchhoff.Psi_Phi (C.admissibleInterval hsm hlt hsp) hs

/-- `Ψ` maps `Φ(I_s) = [Φ(sm), Φ(sp)]` into `I_s = [sm, sp]`. -/
theorem Psi_mapsTo (hsm : 0 < sm) (hlt : sm < sp) (hsp : sp ≤ 1) :
    MapsTo (C.Psi sm sp) (Icc (C.Phi sm) (C.Phi sp)) (Icc sm sp) :=
  Kirchhoff.Psi_mapsTo (C.admissibleInterval hsm hlt hsp)

/-- `Φ ∘ Ψ = id` on `Φ(I_s)`: `Ψ` is a right inverse of `Φ|_{I_s}` (manuscript, line 484:
`s = Ψ(Π - P)`). -/
theorem Phi_Psi (hsm : 0 < sm) (hlt : sm < sp) (hsp : sp ≤ 1) {z : ℝ}
    (hz : z ∈ Icc (C.Phi sm) (C.Phi sp)) : C.Phi (C.Psi sm sp z) = z :=
  Kirchhoff.Phi_Psi (C.admissibleInterval hsm hlt hsp) hz

/-- `Ψ` is strictly increasing on `Φ(I_s)`. -/
theorem Psi_strictMonoOn (hsm : 0 < sm) (hlt : sm < sp) (hsp : sp ≤ 1) :
    StrictMonoOn (C.Psi sm sp) (Icc (C.Phi sm) (C.Phi sp)) :=
  Kirchhoff.Psi_strictMonoOn (C.admissibleInterval hsm hlt hsp)

/-- Boundedness of `Ψ'` in Lipschitz form (manuscript, lines 484-486: `Ψ' = 1/(Φ' ∘ Ψ)` is
bounded on `Φ(I_s)`): `Ψ` is Lipschitz on `Φ(I_s)`. -/
theorem Psi_lipschitzOnWith (hsm : 0 < sm) (hlt : sm < sp) (hsp : sp ≤ 1) :
    ∃ Kc : NNReal, LipschitzOnWith Kc (C.Psi sm sp) (Icc (C.Phi sm) (C.Phi sp)) :=
  Kirchhoff.Psi_lipschitzOnWith (C.admissibleInterval hsm hlt hsp)

/-- `Ψ` is continuous on `Φ(I_s)` (manuscript, lines 484-487: `Ψ` is bounded and, at `η = 0`,
understood by continuous extension). -/
theorem Psi_continuousOn (hsm : 0 < sm) (hlt : sm < sp) (hsp : sp ≤ 1) :
    ContinuousOn (C.Psi sm sp) (Icc (C.Phi sm) (C.Phi sp)) :=
  Kirchhoff.Psi_continuousOn (C.admissibleInterval hsm hlt hsp)

/-- **Inverse tangent** (Kirchhoff note, Proposition "Inverse tangent"; manuscript, line 485:
`Ψ' = 1/(Φ' ∘ Ψ)`): at interior points `z` of `Φ(I_s)`, `Ψ` is differentiable with
`Ψ'(z) = 1 / Φ'(Ψ(z))`, where `Φ'(s) = -ν λ_L(s) P_c'(s) / Λ^W(s)`. -/
theorem Psi_hasDerivAt (hsm : 0 < sm) (hlt : sm < sp) (hsp : sp ≤ 1) {z : ℝ}
    (hz : z ∈ Ioo (C.Phi sm) (C.Phi sp)) :
    HasDerivAt (C.Psi sm sp)
      (1 / (-(C.ν * C.lamL (C.Psi sm sp z) * C.pc' (C.Psi sm sp z)) / C.LamW (C.Psi sm sp z)))
      z :=
  (Kirchhoff.Psi_hasDerivAt (C.admissibleInterval hsm hlt hsp) hz).congr_deriv
    (congrArg (1 / ·) (C.neg_integrand_eq _))

/-- The inverse tangent in the paper's closed form (Kirchhoff note, Proposition "Inverse
tangent"; manuscript, lines 1214-1228):
`Ψ'(z) = (P_G^w λ_G(s) + ν λ_L(s)) / (-ν λ_L(s) P_c'(s))` with `s = Ψ(z)`. -/
theorem Psi_deriv_formula (hsm : 0 < sm) (hlt : sm < sp) (hsp : sp ≤ 1) {z : ℝ}
    (hz : z ∈ Ioo (C.Phi sm) (C.Phi sp)) :
    HasDerivAt (C.Psi sm sp)
      (C.LamW (C.Psi sm sp z) / (-(C.ν * C.lamL (C.Psi sm sp z) * C.pc' (C.Psi sm sp z)))) z :=
  Kirchhoff.Psi_deriv_formula (C.admissibleInterval hsm hlt hsp) hz

/-- If `1 ∈ I_s` (that is, `sp = 1`) then `Ψ(0) = 1` (manuscript, lines 486-487: the endpoint
value understood by continuous extension is, in this formalization, an honest value of `Ψ`,
since `Φ(1) = 0` and `Ψ ∘ Φ = id` on `I_s`). -/
theorem Psi_zero (hsm : 0 < sm) (hlt : sm < sp) (h1 : sp = 1) : C.Psi sm sp 0 = 1 :=
  Kirchhoff.Psi_zero (C.admissibleInterval hsm hlt h1.le) h1

end Interval

/-! ### `Φ` on the whole admissible range `(0, 1]` -/

/-- `Φ` is strictly increasing on all of `(0, 1]` (manuscript, lines 472-477: `Φ' > 0` on
`(0, 1]`). For `0 < s < t ≤ 1` this is the compact-interval statement `Phi_strictMonoOn` on
`I_s = [s, t]`. -/
theorem Phi_strictMonoOn_Ioc : StrictMonoOn C.Phi (Ioc 0 1) :=
  fun _ hs _ ht hst =>
    Kirchhoff.Phi_strictMonoOn (C.admissibleInterval hs.1 hst ht.2)
      ⟨le_rfl, hst.le.trans ht.2⟩ ⟨hst.le, ht.2⟩ hst

/-- `Φ < 0` strictly below full saturation, on `(0, 1)`: `Φ` is strictly increasing on `(0, 1]`
and `Φ(1) = 0`. -/
theorem Phi_neg {s : ℝ} (hs : s ∈ Ioo 0 1) : C.Phi s < 0 :=
  lt_of_lt_of_eq
    (C.Phi_strictMonoOn_Ioc (Ioo_subset_Ioc_self hs) (right_mem_Ioc.2 zero_lt_one) hs.2)
    C.Phi_one

end FlowCell.ClosureAssumptions
