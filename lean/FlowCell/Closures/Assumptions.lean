import Mathlib

/-!
# Constitutive closures: Assumption 2 (`ass:closures`)

Formal counterpart of Assumption 2 of `submission/manuscript_tipm.tex` (label
`ass:closures`): the relative mobilities `λ_G`, `λ_L`, the capillary pressure `p_c`, and the
positive constants `P_G^w` (scaled water vapour pressure) and `ν` of the scaled model.

Design decision (explicit-derivative form). Instead of `ContDiffOn` statements, the structure
carries the first and second derivatives as explicit fields (`lamG'`, `lamG''`, `lamL'`,
`lamL''`, `pc'`, `pc''`) together with `HasDerivAt` (open interval `(0,1)`) or
`HasDerivWithinAt` (half-open interval `(0,1]`) facts and continuity of the second derivative.
Later files then never need `deriv`/`derivWithin` bookkeeping. The bridge to the paper's `C²`
wording is `ClosureAssumptions.lamG_contDiffOn`, `ClosureAssumptions.lamL_contDiffOn`, and
`ClosureAssumptions.pc_contDiffOn`; conversely `ClosureAssumptions.ofContDiff` builds the
structure from the `ContDiffOn` form, using `deriv` and `derivWithin` as the derivative
fields.
-/

namespace FlowCell

open Set

/-- **Assumption 2 (`ass:closures`), constitutive closures.**

* `lamG`, `lamL` are the relative mobilities `λ_G`, `λ_L`: continuous on `[0,1]` and `C²` on
  `(0,1)` (encoded by the explicit derivatives `lamG'`, `lamG''`, `lamL'`, `lamL''`), with
  `λ_G` strictly decreasing, `λ_L` strictly increasing, and the normalisation
  `λ_G(0) = λ_L(1) = 1`, `λ_G(1) = λ_L(0) = 0`.
* `pc` is the capillary pressure `p_c`: `C²` on `(0,1]` (encoded by the one-sided derivatives
  `pc'`, `pc''` within `(0,1]`), with `p_c(1) = 0` and `p_c' < 0` on `(0,1]`.
* `PGw`, `ν` are the positive constants `P_G^w` and `ν` of the scaled model. -/
structure ClosureAssumptions where
  /-- Gas relative mobility `λ_G`. -/
  lamG : ℝ → ℝ
  /-- Liquid relative mobility `λ_L`. -/
  lamL : ℝ → ℝ
  /-- Capillary pressure `p_c`. -/
  pc : ℝ → ℝ
  /-- First derivative `λ_G'` (meaningful on `(0,1)`). -/
  lamG' : ℝ → ℝ
  /-- Second derivative `λ_G''` (meaningful on `(0,1)`). -/
  lamG'' : ℝ → ℝ
  /-- First derivative `λ_L'` (meaningful on `(0,1)`). -/
  lamL' : ℝ → ℝ
  /-- Second derivative `λ_L''` (meaningful on `(0,1)`). -/
  lamL'' : ℝ → ℝ
  /-- First derivative `p_c'` within `(0,1]`. -/
  pc' : ℝ → ℝ
  /-- Second derivative `p_c''` within `(0,1]`. -/
  pc'' : ℝ → ℝ
  /-- Scaled water vapour pressure `P_G^w`. -/
  PGw : ℝ
  /-- Mobility-ratio constant `ν`. -/
  ν : ℝ
  PGw_pos : 0 < PGw
  ν_pos : 0 < ν
  /-- `λ_G ∈ C[0,1]`. -/
  lamG_cont : ContinuousOn lamG (Icc 0 1)
  /-- `λ_L ∈ C[0,1]`. -/
  lamL_cont : ContinuousOn lamL (Icc 0 1)
  lamG_hasDeriv : ∀ s ∈ Ioo (0:ℝ) 1, HasDerivAt lamG (lamG' s) s
  lamG'_hasDeriv : ∀ s ∈ Ioo (0:ℝ) 1, HasDerivAt lamG' (lamG'' s) s
  lamG''_cont : ContinuousOn lamG'' (Ioo 0 1)
  lamL_hasDeriv : ∀ s ∈ Ioo (0:ℝ) 1, HasDerivAt lamL (lamL' s) s
  lamL'_hasDeriv : ∀ s ∈ Ioo (0:ℝ) 1, HasDerivAt lamL' (lamL'' s) s
  lamL''_cont : ContinuousOn lamL'' (Ioo 0 1)
  /-- `λ_G` is strictly decreasing on `[0,1]`. -/
  lamG_anti : StrictAntiOn lamG (Icc 0 1)
  /-- `λ_L` is strictly increasing on `[0,1]`. -/
  lamL_mono : StrictMonoOn lamL (Icc 0 1)
  lamG_zero : lamG 0 = 1
  lamG_one : lamG 1 = 0
  lamL_zero : lamL 0 = 0
  lamL_one : lamL 1 = 1
  pc_hasDeriv : ∀ s ∈ Ioc (0:ℝ) 1, HasDerivWithinAt pc (pc' s) (Ioc 0 1) s
  pc'_hasDeriv : ∀ s ∈ Ioc (0:ℝ) 1, HasDerivWithinAt pc' (pc'' s) (Ioc 0 1) s
  pc''_cont : ContinuousOn pc'' (Ioc 0 1)
  pc_one : pc 1 = 0
  /-- `p_c' < 0` on `(0,1]`. -/
  pc'_neg : ∀ s ∈ Ioc (0:ℝ) 1, pc' s < 0

/-- `C²` from explicit derivatives, on a set with unique derivatives: if `f` has derivative
`f'` within `s`, `f'` has derivative `f''` within `s`, and `f''` is continuous on `s`, then
`f ∈ C²(s)`. This is the bridge from the explicit-derivative encoding of `ass:closures` to
its `ContDiffOn` wording. -/
theorem contDiffOn_two_of_hasDerivWithinAt {f f' f'' : ℝ → ℝ} {s : Set ℝ}
    (hs : UniqueDiffOn ℝ s)
    (hf : ∀ x ∈ s, HasDerivWithinAt f (f' x) s x)
    (hf' : ∀ x ∈ s, HasDerivWithinAt f' (f'' x) s x)
    (hf'' : ContinuousOn f'' s) : ContDiffOn ℝ 2 f s := by
  rw [show (2 : WithTop ℕ∞) = 1 + 1 from rfl, contDiffOn_succ_iff_derivWithin hs]
  refine ⟨fun x hx => (hf x hx).differentiableWithinAt, by simp, ?_⟩
  refine ContDiffOn.congr ?_ (fun x hx => (hf x hx).derivWithin (hs x hx))
  rw [show (1 : WithTop ℕ∞) = 0 + 1 from rfl, contDiffOn_succ_iff_derivWithin hs]
  refine ⟨fun x hx => (hf' x hx).differentiableWithinAt, by simp, ?_⟩
  rw [contDiffOn_zero]
  exact hf''.congr (fun x hx => (hf' x hx).derivWithin (hs x hx))

/-- Open-set version of `contDiffOn_two_of_hasDerivWithinAt`, with two-sided derivatives. -/
theorem contDiffOn_two_of_hasDerivAt {f f' f'' : ℝ → ℝ} {s : Set ℝ} (hs : IsOpen s)
    (hf : ∀ x ∈ s, HasDerivAt f (f' x) x)
    (hf' : ∀ x ∈ s, HasDerivAt f' (f'' x) x)
    (hf'' : ContinuousOn f'' s) : ContDiffOn ℝ 2 f s :=
  contDiffOn_two_of_hasDerivWithinAt hs.uniqueDiffOn
    (fun x hx => (hf x hx).hasDerivWithinAt) (fun x hx => (hf' x hx).hasDerivWithinAt) hf''

namespace ClosureAssumptions

variable (C : ClosureAssumptions)

/-! ### Bridge to the paper's wording of `ass:closures` -/

/-- `ass:closures`: `λ_G ∈ C²(0,1)`. -/
theorem lamG_contDiffOn : ContDiffOn ℝ 2 C.lamG (Ioo 0 1) :=
  contDiffOn_two_of_hasDerivAt isOpen_Ioo C.lamG_hasDeriv C.lamG'_hasDeriv C.lamG''_cont

/-- `ass:closures`: `λ_L ∈ C²(0,1)`. -/
theorem lamL_contDiffOn : ContDiffOn ℝ 2 C.lamL (Ioo 0 1) :=
  contDiffOn_two_of_hasDerivAt isOpen_Ioo C.lamL_hasDeriv C.lamL'_hasDeriv C.lamL''_cont

/-- `ass:closures`: `p_c ∈ C²((0,1])`. -/
theorem pc_contDiffOn : ContDiffOn ℝ 2 C.pc (Ioc 0 1) :=
  contDiffOn_two_of_hasDerivWithinAt (uniqueDiffOn_Ioc 0 1) C.pc_hasDeriv C.pc'_hasDeriv
    C.pc''_cont

/-- `λ_G'` is continuous on `(0,1)` (it is differentiable there). -/
theorem lamG'_continuousOn : ContinuousOn C.lamG' (Ioo 0 1) :=
  fun s hs => (C.lamG'_hasDeriv s hs).continuousAt.continuousWithinAt

/-- `λ_L'` is continuous on `(0,1)` (it is differentiable there). -/
theorem lamL'_continuousOn : ContinuousOn C.lamL' (Ioo 0 1) :=
  fun s hs => (C.lamL'_hasDeriv s hs).continuousAt.continuousWithinAt

/-- `p_c` is continuous on `(0,1]` (it is differentiable within `(0,1]`). -/
theorem pc_continuousOn : ContinuousOn C.pc (Ioc 0 1) :=
  fun s hs => (C.pc_hasDeriv s hs).continuousWithinAt

/-- `p_c'` is continuous on `(0,1]` (it is differentiable within `(0,1]`). -/
theorem pc'_continuousOn : ContinuousOn C.pc' (Ioc 0 1) :=
  fun s hs => (C.pc'_hasDeriv s hs).continuousWithinAt

/-- `p_c` is differentiable within `(0,1]`. -/
theorem pc_differentiableOn : DifferentiableOn ℝ C.pc (Ioc 0 1) :=
  fun s hs => (C.pc_hasDeriv s hs).differentiableWithinAt

/-- `p_c'` is differentiable within `(0,1]`. -/
theorem pc'_differentiableOn : DifferentiableOn ℝ C.pc' (Ioc 0 1) :=
  fun s hs => (C.pc'_hasDeriv s hs).differentiableWithinAt

/-! ### Constructor from the `ContDiffOn` wording of `ass:closures` -/

/-- Build a `ClosureAssumptions` record from the paper's own wording of `ass:closures`:
`λ_G, λ_L ∈ C²(0,1) ∩ C[0,1]` with the monotonicity and normalisation, and
`p_c ∈ C²((0,1])` with `p_c(1) = 0` and `p_c' < 0` on `(0,1]` (the sign condition is stated for
`derivWithin p_c (Ioc 0 1)`). The derivative fields are `deriv` (for `λ_G`, `λ_L`, on the open
interval) and `derivWithin _ (Ioc 0 1)` (for `p_c`). -/
noncomputable def ofContDiff (lamG lamL pc : ℝ → ℝ) (PGw ν : ℝ)
    (PGw_pos : 0 < PGw) (ν_pos : 0 < ν)
    (lamG_smooth : ContDiffOn ℝ 2 lamG (Ioo 0 1))
    (lamL_smooth : ContDiffOn ℝ 2 lamL (Ioo 0 1))
    (lamG_cont : ContinuousOn lamG (Icc 0 1)) (lamL_cont : ContinuousOn lamL (Icc 0 1))
    (lamG_anti : StrictAntiOn lamG (Icc 0 1)) (lamL_mono : StrictMonoOn lamL (Icc 0 1))
    (lamG_zero : lamG 0 = 1) (lamG_one : lamG 1 = 0)
    (lamL_zero : lamL 0 = 0) (lamL_one : lamL 1 = 1)
    (pc_smooth : ContDiffOn ℝ 2 pc (Ioc 0 1)) (pc_one : pc 1 = 0)
    (pc'_neg : ∀ s ∈ Ioc (0:ℝ) 1, derivWithin pc (Ioc 0 1) s < 0) :
    ClosureAssumptions where
  lamG := lamG
  lamL := lamL
  pc := pc
  lamG' := deriv lamG
  lamG'' := deriv (deriv lamG)
  lamL' := deriv lamL
  lamL'' := deriv (deriv lamL)
  pc' := derivWithin pc (Ioc 0 1)
  pc'' := derivWithin (derivWithin pc (Ioc 0 1)) (Ioc 0 1)
  PGw := PGw
  ν := ν
  PGw_pos := PGw_pos
  ν_pos := ν_pos
  lamG_cont := lamG_cont
  lamL_cont := lamL_cont
  lamG_hasDeriv := fun s hs =>
    (((lamG_smooth.differentiableOn (by simp)) s hs).differentiableAt
      (isOpen_Ioo.mem_nhds hs)).hasDerivAt
  lamG'_hasDeriv := fun s hs =>
    ((((lamG_smooth.deriv_of_isOpen isOpen_Ioo (m := 1) le_rfl).differentiableOn (by simp))
      s hs).differentiableAt (isOpen_Ioo.mem_nhds hs)).hasDerivAt
  lamG''_cont :=
    (lamG_smooth.deriv_of_isOpen isOpen_Ioo (m := 1) le_rfl).continuousOn_deriv_of_isOpen
      isOpen_Ioo le_rfl
  lamL_hasDeriv := fun s hs =>
    (((lamL_smooth.differentiableOn (by simp)) s hs).differentiableAt
      (isOpen_Ioo.mem_nhds hs)).hasDerivAt
  lamL'_hasDeriv := fun s hs =>
    ((((lamL_smooth.deriv_of_isOpen isOpen_Ioo (m := 1) le_rfl).differentiableOn (by simp))
      s hs).differentiableAt (isOpen_Ioo.mem_nhds hs)).hasDerivAt
  lamL''_cont :=
    (lamL_smooth.deriv_of_isOpen isOpen_Ioo (m := 1) le_rfl).continuousOn_deriv_of_isOpen
      isOpen_Ioo le_rfl
  lamG_anti := lamG_anti
  lamL_mono := lamL_mono
  lamG_zero := lamG_zero
  lamG_one := lamG_one
  lamL_zero := lamL_zero
  lamL_one := lamL_one
  pc_hasDeriv := fun s hs => ((pc_smooth.differentiableOn (by simp)) s hs).hasDerivWithinAt
  pc'_hasDeriv := fun s hs =>
    (((pc_smooth.derivWithin (uniqueDiffOn_Ioc 0 1) (m := 1) le_rfl).differentiableOn (by simp))
      s hs).hasDerivWithinAt
  pc''_cont :=
    (pc_smooth.derivWithin (uniqueDiffOn_Ioc 0 1) (m := 1) le_rfl).continuousOn_derivWithin
      (uniqueDiffOn_Ioc 0 1) le_rfl
  pc_one := pc_one
  pc'_neg := pc'_neg

end ClosureAssumptions

end FlowCell
