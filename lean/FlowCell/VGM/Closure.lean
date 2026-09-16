import FlowCell.VGM.Capped
import FlowCell.VGM.WetEnd
import FlowCell.VGM.Monotonicity
import FlowCell.Closures.Assumptions
import FlowCell.Closures.Derived

/-!
# The computed closure as an instance of Assumption 2

This file assembles the closures of the computed model of `submission/manuscript_tipm.tex`
(`sec:closures`, the two paragraphs following eqs. (72)) into a `FlowCell.ClosureAssumptions`
record, the formal counterpart of Assumption 2 (`ass:closures`):

* the gas mobility is the dry-end capped law `lamGcap` of `FlowCell.VGM.Capped` (manuscript: "the
  capped `λ_G ∈ C²(0,1)` is strictly decreasing, nonnegative, and normalized, so the gas mobility
  satisfies Assumption 2");
* the liquid mobility is the wet-end regularized law `lamLreg` of `FlowCell.VGM.WetEnd`
  (manuscript: "the resulting `λ_L ∈ C²(0,1)` is strictly increasing, and `D` stays finite and
  positive up to `s = 1`");
* the capillary pressure is the one *implied* by the regularized pair `(λ_L, D)`,
  `p_c(s) := ∫_s^1 D(σ)/λ_L(σ) dσ` (`pcReg`), "which discharges the capillary clause of
  Assumption 2: `p_c(1) = 0`, `p_c' = -D/λ_L < 0`, and `p_c ∈ C²((0,1])`, since `D` and `λ_L` are
  positive and `C²` across the junction. Below `s_ℓ` it differs from `p_c^VGM` only by an
  additive constant, immaterial because only `p_c'` enters the model."

The main results are

* `pcReg_one`, `pcReg_hasDerivWithinAt`, `pcReg'_hasDerivWithinAt`, `pcReg''_continuousOn` and
  `pcReg'_neg`: the capillary clause of `ass:closures` for `pcReg`, with the closed-form
  derivatives `pcReg' = -D/λ_L` and `pcReg''` (quotient rule);
* `pcReg_eq_pc_add_const`: on `(0, s_ℓ]` the implied `p_c` is the raw `p_c^VGM` of
  `FlowCell.VGM.Raw` up to an additive constant;
* `manuscriptClosure`: the parametric closure record, taking as hypotheses the parameter ranges,
  the cap amplitude `A > 0`, the sign of the raw gas slope on `[s_c, 1)`, and the three
  numerically certified sign facts of the SI (`hcert`, `hslope`, `hd`);
* `manuscriptClosureInstance`: the record for the manuscript constants `m = 0.59`, `a = 1/2`,
  `b_G = 1 - 2m`, `s_c = 0.15`, `s_ℓ = 0.995`, `M_1 = 5000`, `M_2 = 10000` and
  `R = p_e/p_out = 9900/101325`, in which every hypothesis except the three numerically
  certified facts is discharged by `norm_num` and the analytic lemmas of `FlowCell.VGM.Capped`;
* the corollaries `manuscriptClosureInstance_lamG_contDiffOn`, `…_lamL_contDiffOn`,
  `…_pc_contDiffOn`, `…_LamW_pos` and `…_exists_LamW_floor`, showing that the downstream theory
  of `FlowCell.Closures.Assumptions` and `FlowCell.Closures.Derived` applies verbatim to the
  manuscript's closure.
-/

namespace FlowCell.VGM

open Real Set Filter Topology MeasureTheory

/-! ### The implied capillary pressure and its derivatives -/

/-- The capillary pressure implied by the regularized pair `(λ_L, D)`:
`p_c(s) := ∫_s^1 D(σ)/λ_L(σ) dσ` (manuscript `sec:closures`, the display following "The
regularized pair `(λ_L, D)` implies the capillary pressure"). -/
noncomputable def pcReg (a m R sl M1 M2 : ℝ) (s : ℝ) : ℝ :=
  ∫ σ in s..1, Dreg a m R sl M2 σ / lamLreg a m sl M1 σ

/-- Closed-form `p_c' = -D/λ_L` (manuscript `sec:closures`). -/
noncomputable def pcReg' (a m R sl M1 M2 : ℝ) (s : ℝ) : ℝ :=
  -(Dreg a m R sl M2 s / lamLreg a m sl M1 s)

/-- Closed-form `p_c'' = -(D' λ_L - D λ_L') / λ_L²` (the quotient rule applied to `pcReg'`). -/
noncomputable def pcReg'' (a m R sl M1 M2 : ℝ) (s : ℝ) : ℝ :=
  -((Dreg' a m R sl M2 s * lamLreg a m sl M1 s - Dreg a m R sl M2 s * lamLreg' a m sl M1 s)
    / lamLreg a m sl M1 s ^ 2)

section CapillaryPressure

variable {a m R sl M1 M2 s : ℝ}

/-- `p_c(1) = 0` (manuscript `sec:closures`): the integral from `1` to `1` vanishes. -/
theorem pcReg_one : pcReg a m R sl M1 M2 1 = 0 := intervalIntegral.integral_same

/-- The raw-slope hypothesis `hraw` of `lamLreg_closure`, `(λ_L^VGM)' > 0` on `(0, s_ℓ)`, is
discharged analytically for `a > 0` by `lamL'_pos` (SI `prop:admissible-exponents` (i), which
needs only `a > -2/m`). -/
theorem lamL'_pos_below (hm : 0 < m) (hm1 : m < 1) (ha : 0 < a) (hsl1 : sl < 1) :
    ∀ s ∈ Ioo (0:ℝ) sl, 0 < lamL' a m s := by
  have h2 : 0 < 2 / m := by positivity
  have ha' : -2 / m < a := by rw [neg_div]; linarith
  exact fun s hs => lamL'_pos hm hm1 ha' ⟨hs.1, lt_trans hs.2 hsl1⟩

/-- The integrand `D/λ_L` of `p_c` is continuous on `(0, 1]`: `D` is continuous there
(`Dreg_continuousOn_Ioc`), `λ_L` is continuous (`lamLreg_continuous`) and positive
(`lamLreg_pos`). -/
theorem integrand_continuousOn (hm : 0 < m) (ha : 0 < a) (hsl : 0 < sl) (hsl1 : sl < 1)
    (hrawL : ∀ s ∈ Ioo (0:ℝ) sl, 0 < lamL' a m s)
    (hslope : ∀ s ∈ Icc sl 1, 0 < ell' a m sl M1 s) :
    ContinuousOn (fun σ => Dreg a m R sl M2 σ / lamLreg a m sl M1 σ) (Ioc 0 1) :=
  (Dreg_continuousOn_Ioc hm hsl1).div (lamLreg_continuous hm ha.le).continuousOn
    fun s hs => (lamLreg_pos hm ha hsl hsl1 hrawL hslope s hs).ne'

/-- Derivative of `p_c` within `(0, 1]` (one-sided at `s = 1`): `p_c' = -D/λ_L` (manuscript
`sec:closures`). The derivative in the lower integration limit is minus the integrand; the
fundamental theorem of calculus is applied on `[s/2, 1]`, which is a neighbourhood of `s`
within `(0, 1]`. -/
theorem pcReg_hasDerivWithinAt (hm : 0 < m) (ha : 0 < a) (hsl : 0 < sl) (hsl1 : sl < 1)
    (hrawL : ∀ s ∈ Ioo (0:ℝ) sl, 0 < lamL' a m s)
    (hslope : ∀ s ∈ Icc sl 1, 0 < ell' a m sl M1 s) (hs : s ∈ Ioc (0:ℝ) 1) :
    HasDerivWithinAt (pcReg a m R sl M1 M2) (pcReg' a m R sl M1 M2 s) (Ioc 0 1) s := by
  have hcont := integrand_continuousOn (R := R) (M2 := M2) hm ha hsl hsl1 hrawL hslope
  have ht : s / 2 < s := half_lt_self hs.1
  have hsub : Icc (s / 2) 1 ⊆ Ioc 0 1 := fun x hx => ⟨by linarith [hx.1, hs.1], hx.2⟩
  have hcont' := hcont.mono hsub
  have hmem : s ∈ Icc (s / 2) 1 := ⟨ht.le, hs.2⟩
  have : Fact (s ∈ Icc (s / 2) 1) := ⟨hmem⟩
  have hint : IntervalIntegrable (fun σ => Dreg a m R sl M2 σ / lamLreg a m sl M1 σ)
      volume s 1 :=
    ContinuousOn.intervalIntegrable_of_Icc hs.2 (hcont'.mono (Icc_subset_Icc_left ht.le))
  have hd : HasDerivWithinAt (fun u => ∫ x in u..1, Dreg a m R sl M2 x / lamLreg a m sl M1 x)
      (-(Dreg a m R sl M2 s / lamLreg a m sl M1 s)) (Icc (s / 2) 1) s :=
    intervalIntegral.integral_hasDerivWithinAt_left hint
      (hcont'.stronglyMeasurableAtFilter_nhdsWithin measurableSet_Icc s) (hcont' s hmem)
  refine hd.mono_of_mem_nhdsWithin ?_
  refine mem_nhdsWithin.mpr ⟨Ioi (s / 2), isOpen_Ioi, ht, ?_⟩
  rintro x ⟨hx1, hx2⟩
  exact ⟨le_of_lt hx1, hx2.2⟩

/-- `Dreg` is differentiable at every point of `(0, 1]` with derivative `Dreg'`: interior points
by `Dreg_hasDerivAt`, the endpoint `s = 1` by `Dreg_hasDerivAt_one` (polynomial branch). -/
theorem Dreg_hasDerivAt_Ioc (hm : 0 < m) (hsl1 : sl < 1) (hs : s ∈ Ioc (0:ℝ) 1) :
    HasDerivAt (Dreg a m R sl M2) (Dreg' a m R sl M2 s) s := by
  rcases eq_or_lt_of_le hs.2 with h | h
  · subst h
    have e : Dreg' a m R sl M2 1 = dcont' a m R sl M2 1 := ite_eq_right (not_le.mpr hsl1)
    rw [e]
    exact Dreg_hasDerivAt_one hsl1
  · exact Dreg_hasDerivAt hm ⟨hs.1, h⟩

/-- `lamLreg` is differentiable at every point of `(0, 1]` with derivative `lamLreg'`: interior
points by `lamLreg_hasDerivAt`, the endpoint `s = 1` by `lamLreg_hasDerivAt_one`. -/
theorem lamLreg_hasDerivAt_Ioc (hm : 0 < m) (hsl1 : sl < 1) (hs : s ∈ Ioc (0:ℝ) 1) :
    HasDerivAt (lamLreg a m sl M1) (lamLreg' a m sl M1 s) s := by
  rcases eq_or_lt_of_le hs.2 with h | h
  · subst h
    have e : lamLreg' a m sl M1 1 = ell' a m sl M1 1 := ite_eq_right (not_le.mpr hsl1)
    rw [e]
    exact lamLreg_hasDerivAt_one hsl1
  · exact lamLreg_hasDerivAt hm ⟨hs.1, h⟩

/-- Derivative of `p_c'` within `(0, 1]`: the quotient rule for `-D/λ_L`, from the two-sided
derivatives of `D` and `λ_L` at every point of `(0, 1]` (manuscript `sec:closures`: "`D` and
`λ_L` are positive and `C²` across the junction"). -/
theorem pcReg'_hasDerivWithinAt (hm : 0 < m) (ha : 0 < a) (hsl : 0 < sl) (hsl1 : sl < 1)
    (hrawL : ∀ s ∈ Ioo (0:ℝ) sl, 0 < lamL' a m s)
    (hslope : ∀ s ∈ Icc sl 1, 0 < ell' a m sl M1 s) (hs : s ∈ Ioc (0:ℝ) 1) :
    HasDerivWithinAt (pcReg' a m R sl M1 M2) (pcReg'' a m R sl M1 M2 s) (Ioc 0 1) s := by
  have hD := Dreg_hasDerivAt_Ioc (a := a) (R := R) (M2 := M2) hm hsl1 hs
  have hL := lamLreg_hasDerivAt_Ioc (a := a) (M1 := M1) hm hsl1 hs
  have hL0 : lamLreg a m sl M1 s ≠ 0 := (lamLreg_pos hm ha hsl hsl1 hrawL hslope s hs).ne'
  exact ((hD.fun_div hL hL0).fun_neg).hasDerivWithinAt

/-- `p_c''` is continuous on `(0, 1]`; with `pcReg_hasDerivWithinAt` and
`pcReg'_hasDerivWithinAt` this is `p_c ∈ C²((0, 1])` (manuscript `sec:closures`). -/
theorem pcReg''_continuousOn (hm : 0 < m) (ha : 0 < a) (hsl : 0 < sl) (hsl1 : sl < 1)
    (hrawL : ∀ s ∈ Ioo (0:ℝ) sl, 0 < lamL' a m s)
    (hslope : ∀ s ∈ Icc sl 1, 0 < ell' a m sl M1 s) :
    ContinuousOn (pcReg'' a m R sl M1 M2) (Ioc 0 1) := by
  have hD := Dreg_continuousOn_Ioc (a := a) (R := R) (M2 := M2) hm hsl1
  have hD' := Dreg'_continuousOn_Ioc (a := a) (R := R) (M2 := M2) hm hsl1
  have hL : ContinuousOn (lamLreg a m sl M1) (Ioc 0 1) :=
    (lamLreg_continuous hm ha.le).continuousOn
  have hL' := lamLreg'_continuousOn_Ioc (a := a) (M1 := M1) hm hsl1
  have hL0 : ∀ s ∈ Ioc (0:ℝ) 1, lamLreg a m sl M1 s ^ 2 ≠ 0 := fun s hs =>
    pow_ne_zero 2 (lamLreg_pos hm ha hsl hsl1 hrawL hslope s hs).ne'
  exact (((hD'.mul hL).sub (hD.mul hL')).div (hL.pow 2) hL0).neg

/-- `p_c' = -D/λ_L < 0` on `(0, 1]` (manuscript `sec:closures`): `D > 0` (`Dreg_pos`) and
`λ_L > 0` (`lamLreg_pos`). -/
theorem pcReg'_neg (hm : 0 < m) (hm1 : m < 1) (ha : 0 < a) (hR : 0 < R) (hsl : 0 < sl)
    (hsl1 : sl < 1) (hrawL : ∀ s ∈ Ioo (0:ℝ) sl, 0 < lamL' a m s)
    (hslope : ∀ s ∈ Icc sl 1, 0 < ell' a m sl M1 s)
    (hd : ∀ s ∈ Icc sl 1, 0 < dcont a m R sl M2 s) (hs : s ∈ Ioc (0:ℝ) 1) :
    pcReg' a m R sl M1 M2 s < 0 :=
  neg_lt_zero.mpr (div_pos (Dreg_pos hm hm1 hR hsl1 hd s hs)
    (lamLreg_pos hm ha hsl hsl1 hrawL hslope s hs))

/-- Below the junction the implied `p_c'` is the raw `(p_c^VGM)'`: for `s ≤ s_ℓ`,
`-D/λ_L = -(-λ_L p_c')/λ_L = p_c'` with `D = -λ_L p_c'` (`FlowCell.VGM.D`) and `λ_L > 0`. -/
theorem pcReg'_eq_pc'_of_le (hm : 0 < m) (hs0 : 0 < s) (hs1 : s < 1) (hle : s ≤ sl) :
    pcReg' a m R sl M1 M2 s = pc' R m s := by
  have hL : lamL a m s ≠ 0 := (lamL_pos hm ⟨hs0, hs1⟩).ne'
  unfold pcReg'
  rw [Dreg_of_le hle, lamLreg_of_le hle]
  unfold D
  rw [neg_div, neg_neg, mul_div_cancel_left₀ _ hL]

/-- Manuscript `sec:closures`: "Below `s_ℓ` [the implied `p_c`] differs from `p_c^VGM` only by an
additive constant, immaterial because only `p_c'` enters the model." On `(0, s_ℓ]` both
functions have the derivative `-D/λ_L = (p_c^VGM)'` (`pcReg'_eq_pc'_of_le`), so their difference
has zero derivative within the convex set `(0, s_ℓ]` and is constant there
(`Convex.is_const_of_fderivWithin_eq_zero`); the constant is the difference at `s_ℓ`. -/
theorem pcReg_eq_pc_add_const (hm : 0 < m) (ha : 0 < a) (hsl : 0 < sl) (hsl1 : sl < 1)
    (hrawL : ∀ s ∈ Ioo (0:ℝ) sl, 0 < lamL' a m s)
    (hslope : ∀ s ∈ Icc sl 1, 0 < ell' a m sl M1 s) :
    ∃ C, ∀ s ∈ Ioc (0:ℝ) sl, pcReg a m R sl M1 M2 s = pc R m s + C := by
  have hsub : Ioc (0:ℝ) sl ⊆ Ioc 0 1 := Ioc_subset_Ioc_right hsl1.le
  have hderiv : ∀ x ∈ Ioc (0:ℝ) sl,
      HasDerivWithinAt (fun s => pcReg a m R sl M1 M2 s - pc R m s) 0 (Ioc 0 sl) x := by
    intro x hx
    have hx1 : x < 1 := lt_of_le_of_lt hx.2 hsl1
    have h1 := (pcReg_hasDerivWithinAt (R := R) (M2 := M2) hm ha hsl hsl1 hrawL hslope
      (hsub hx)).mono hsub
    have h2 := (pc_hasDerivAt (R := R) hm ⟨hx.1, hx1⟩).hasDerivWithinAt (s := Ioc 0 sl)
    have h3 := h1.fun_sub h2
    rwa [pcReg'_eq_pc'_of_le hm hx.1 hx1 hx.2, sub_self] at h3
  have hdiff : DifferentiableOn ℝ (fun s => pcReg a m R sl M1 M2 s - pc R m s) (Ioc 0 sl) :=
    fun x hx => (hderiv x hx).differentiableWithinAt
  have hfd : ∀ x ∈ Ioc (0:ℝ) sl,
      fderivWithin ℝ (fun s => pcReg a m R sl M1 M2 s - pc R m s) (Ioc 0 sl) x = 0 := by
    intro x hx
    rw [(hderiv x hx).hasFDerivWithinAt.fderivWithin (uniqueDiffOn_Ioc 0 sl x hx)]
    ext
    simp
  refine ⟨pcReg a m R sl M1 M2 sl - pc R m sl, fun s hs => ?_⟩
  have key : pcReg a m R sl M1 M2 s - pc R m s = pcReg a m R sl M1 M2 sl - pc R m sl :=
    (convex_Ioc (0:ℝ) sl).is_const_of_fderivWithin_eq_zero hdiff hfd hs (right_mem_Ioc.mpr hsl)
  linarith

end CapillaryPressure

/-! ### The closure record of the computed model -/

/-- The closures of the computed model as an instance of Assumption 2 (manuscript `ass:closures`,
`sec:closures`): gas mobility `lamGcap` (dry-end cap, `FlowCell.VGM.Capped`), liquid mobility
`lamLreg` (wet-end regularization, `FlowCell.VGM.WetEnd`) and the implied capillary pressure
`pcReg`, with the closed-form derivatives `lamGcap'`, `lamGcap''`, `lamLreg'`, `lamLreg''`,
`pcReg'`, `pcReg''` as the derivative fields.

The hypotheses are the parameter ranges (`0 < m < 1`, `a > 0`, `R > 0`, `b + 2m > 0`,
`0 < s_c < 1`, `0 < s_ℓ < 1`, `P_G^w, ν > 0`), the cap amplitude `A > 0`, the sign of the raw gas
slope on `[s_c, 1)`, and the three numerically certified facts of the SI: `q > 0` on `[0, 1]`
(`sec:si-admissibility`, `hcert`), `ℓ' > 0` on `[s_ℓ, 1]` (`sec:si-continuation`, `hslope`) and
`d > 0` on `[s_ℓ, 1]` (`sec:si-continuation`, `hd`). The raw liquid slope below `s_ℓ` is
positive analytically (`lamL'_pos_below`). The gas and liquid fields are the components of the
bundles `lamGcap_closure` and `lamLreg_closure`; the capillary fields are `pcReg_one`,
`pcReg_hasDerivWithinAt`, `pcReg'_hasDerivWithinAt`, `pcReg''_continuousOn`, `pcReg'_neg`. -/
noncomputable def manuscriptClosure (a m R b sc sl M1 M2 PGw ν : ℝ) (hm : 0 < m) (hm1 : m < 1)
    (ha : 0 < a) (hR : 0 < R) (hb : 0 < b + 2*m) (hsc : 0 < sc) (hsc1 : sc < 1) (hsl : 0 < sl)
    (hsl1 : sl < 1) (hPGw : 0 < PGw) (hν : 0 < ν) (hA : 0 < capA b m sc)
    (hcert : ∀ x ∈ Icc (0:ℝ) 1, 0 < q b m sc x) (hraw : ∀ s ∈ Ico sc 1, lamG' b m s < 0)
    (hslope : ∀ s ∈ Icc sl 1, 0 < ell' a m sl M1 s)
    (hd : ∀ s ∈ Icc sl 1, 0 < dcont a m R sl M2 s) : ClosureAssumptions :=
  have hrawL : ∀ s ∈ Ioo (0:ℝ) sl, 0 < lamL' a m s := lamL'_pos_below hm hm1 ha hsl1
  -- `⟨cont, anti, zero, one, hasDeriv, hasDeriv', cont''⟩`
  have hG := lamGcap_closure hm hm1 hb hsc hsc1 hA hcert hraw
  -- `⟨cont, mono, zero, one, hasDeriv, hasDeriv', cont''⟩`
  have hL := lamLreg_closure hm ha hsl hsl1 hrawL hslope
  { lamG := lamGcap b m sc
    lamL := lamLreg a m sl M1
    pc := pcReg a m R sl M1 M2
    lamG' := lamGcap' b m sc
    lamG'' := lamGcap'' b m sc
    lamL' := lamLreg' a m sl M1
    lamL'' := lamLreg'' a m sl M1
    pc' := pcReg' a m R sl M1 M2
    pc'' := pcReg'' a m R sl M1 M2
    PGw := PGw
    ν := ν
    PGw_pos := hPGw
    ν_pos := hν
    lamG_cont := hG.1
    lamL_cont := hL.1
    lamG_hasDeriv := hG.2.2.2.2.1
    lamG'_hasDeriv := hG.2.2.2.2.2.1
    lamG''_cont := hG.2.2.2.2.2.2
    lamL_hasDeriv := hL.2.2.2.2.1
    lamL'_hasDeriv := hL.2.2.2.2.2.1
    lamL''_cont := hL.2.2.2.2.2.2
    lamG_anti := hG.2.1
    lamL_mono := hL.2.1
    lamG_zero := hG.2.2.1
    lamG_one := hG.2.2.2.1
    lamL_zero := hL.2.2.1
    lamL_one := hL.2.2.2.1
    pc_hasDeriv := fun _ hs => pcReg_hasDerivWithinAt hm ha hsl hsl1 hrawL hslope hs
    pc'_hasDeriv := fun _ hs => pcReg'_hasDerivWithinAt hm ha hsl hsl1 hrawL hslope hs
    pc''_cont := pcReg''_continuousOn hm ha hsl hsl1 hrawL hslope
    pc_one := pcReg_one
    pc'_neg := fun _ hs => pcReg'_neg hm hm1 ha hR hsl hsl1 hrawL hslope hd hs }

section Record

variable {a m R b sc sl M1 M2 PGw ν : ℝ} (hm : 0 < m) (hm1 : m < 1) (ha : 0 < a) (hR : 0 < R)
  (hb : 0 < b + 2*m) (hsc : 0 < sc) (hsc1 : sc < 1) (hsl : 0 < sl) (hsl1 : sl < 1)
  (hPGw : 0 < PGw) (hν : 0 < ν) (hA : 0 < capA b m sc)
  (hcert : ∀ x ∈ Icc (0:ℝ) 1, 0 < q b m sc x) (hraw : ∀ s ∈ Ico sc 1, lamG' b m s < 0)
  (hslope : ∀ s ∈ Icc sl 1, 0 < ell' a m sl M1 s)
  (hd : ∀ s ∈ Icc sl 1, 0 < dcont a m R sl M2 s)

/-- The gas mobility of `manuscriptClosure` is the capped law `lamGcap`. -/
@[simp] theorem manuscriptClosure_lamG :
    (manuscriptClosure a m R b sc sl M1 M2 PGw ν hm hm1 ha hR hb hsc hsc1 hsl hsl1 hPGw hν hA
      hcert hraw hslope hd).lamG = lamGcap b m sc := rfl

/-- The liquid mobility of `manuscriptClosure` is the regularized law `lamLreg`. -/
@[simp] theorem manuscriptClosure_lamL :
    (manuscriptClosure a m R b sc sl M1 M2 PGw ν hm hm1 ha hR hb hsc hsc1 hsl hsl1 hPGw hν hA
      hcert hraw hslope hd).lamL = lamLreg a m sl M1 := rfl

/-- The capillary pressure of `manuscriptClosure` is the implied `pcReg`. -/
@[simp] theorem manuscriptClosure_pc :
    (manuscriptClosure a m R b sc sl M1 M2 PGw ν hm hm1 ha hR hb hsc hsc1 hsl hsl1 hPGw hν hA
      hcert hraw hslope hd).pc = pcReg a m R sl M1 M2 := rfl

/-- The derivative field `p_c'` of `manuscriptClosure` is `pcReg' = -D/λ_L`. -/
@[simp] theorem manuscriptClosure_pc' :
    (manuscriptClosure a m R b sc sl M1 M2 PGw ν hm hm1 ha hR hb hsc hsc1 hsl hsl1 hPGw hν hA
      hcert hraw hslope hd).pc' = pcReg' a m R sl M1 M2 := rfl

/-- The constants of `manuscriptClosure` are the given `P_G^w` and `ν`. -/
@[simp] theorem manuscriptClosure_PGw :
    (manuscriptClosure a m R b sc sl M1 M2 PGw ν hm hm1 ha hR hb hsc hsc1 hsl hsl1 hPGw hν hA
      hcert hraw hslope hd).PGw = PGw := rfl

@[simp] theorem manuscriptClosure_ν :
    (manuscriptClosure a m R b sc sl M1 M2 PGw ν hm hm1 ha hR hb hsc hsc1 hsl hsl1 hPGw hν hA
      hcert hraw hslope hd).ν = ν := rfl

end Record

/-! ### The manuscript constants -/

/-- The closure record for the manuscript constants (`submission/manuscript_tipm.tex`, Table 1
and `sec:closures`; `src/flowcell_1d/flow_cell.py`, `Parameters.__init__` and
`Parameters.scale`): `m = 0.59`, `a = 1/2`, `b_G = 1 - 2m`, `s_c = 0.15`, `s_ℓ = 0.995`,
`M_1 = 5000`, `M_2 = 10000`, and `R = p_e/p_out = 0.0990 bar / 101325 Pa = 9900/101325`.

Every hypothesis of `manuscriptClosure` is discharged here: the parameter ranges by `norm_num`,
`A > 0` by `capA_pos_manuscript`, and the raw gas slope on `[s_c, 1)` by `lamG'_neg_of_sstar_lt`
with `sstar_lt_sc_manuscript` (`s* < s_c ≤ s`). The three remaining hypotheses are exactly the
facts the paper certifies numerically: `hcert` is `q > 0` on `[0, 1]`
(SI `sec:si-admissibility`, "the cap derivative `h'(x) = x²(3c₃ + 4c₄x + 5c₅x²)` has a strictly
positive quadratic factor for the computed coefficients"), `hslope` is `ℓ' > 0` on `[s_ℓ, 1]`
("its derivative exceeds `13` on `[s_ℓ, 1]`") and `hd` is `d > 0` on `[s_ℓ, 1]` ("`D` finite and
positive up to `s = 1`"), both from SI `sec:si-continuation`. They are checked by the
repository's Python tests and are slated for a Tier 2 Lean certificate. -/
noncomputable def manuscriptClosureInstance (PGw ν : ℝ) (hPGw : 0 < PGw) (hν : 0 < ν)
    (hcert : ∀ x ∈ Icc (0:ℝ) 1, 0 < q (1 - 2*(59/100)) (59/100) (3/20) x)
    (hslope : ∀ s ∈ Icc (199/200 : ℝ) 1, 0 < ell' (1/2) (59/100) (199/200) 5000 s)
    (hd : ∀ s ∈ Icc (199/200 : ℝ) 1, 0 < dcont (1/2) (59/100) (9900/101325) (199/200) 10000 s) :
    ClosureAssumptions :=
  manuscriptClosure (1/2) (59/100) (9900/101325) (1 - 2*(59/100)) (3/20) (199/200) 5000 10000
    PGw ν (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) hPGw hν capA_pos_manuscript hcert
    (fun _ hs => lamG'_neg_of_sstar_lt (by norm_num) (by norm_num)
      (lt_of_lt_of_le sstar_lt_sc_manuscript hs.1) hs.2)
    hslope hd

section Corollaries

variable (PGw ν : ℝ) (hPGw : 0 < PGw) (hν : 0 < ν)
  (hcert : ∀ x ∈ Icc (0:ℝ) 1, 0 < q (1 - 2*(59/100)) (59/100) (3/20) x)
  (hslope : ∀ s ∈ Icc (199/200 : ℝ) 1, 0 < ell' (1/2) (59/100) (199/200) 5000 s)
  (hd : ∀ s ∈ Icc (199/200 : ℝ) 1, 0 < dcont (1/2) (59/100) (9900/101325) (199/200) 10000 s)

include hPGw hν hcert hslope hd

/-- Manuscript `sec:closures`, "the capped `λ_G ∈ C²(0,1)`": the paper's `C²` wording for the gas
mobility of the manuscript's closure, via `ClosureAssumptions.lamG_contDiffOn`. -/
theorem manuscriptClosureInstance_lamG_contDiffOn :
    ContDiffOn ℝ 2 (lamGcap (1 - 2*(59/100)) (59/100) (3/20)) (Ioo 0 1) :=
  (manuscriptClosureInstance PGw ν hPGw hν hcert hslope hd).lamG_contDiffOn

/-- Manuscript `sec:closures`, "the resulting `λ_L ∈ C²(0,1)`", via
`ClosureAssumptions.lamL_contDiffOn`. -/
theorem manuscriptClosureInstance_lamL_contDiffOn :
    ContDiffOn ℝ 2 (lamLreg (1/2) (59/100) (199/200) 5000) (Ioo 0 1) :=
  (manuscriptClosureInstance PGw ν hPGw hν hcert hslope hd).lamL_contDiffOn

/-- Manuscript `sec:closures`, "`p_c ∈ C²((0,1])`" for the implied capillary pressure, via
`ClosureAssumptions.pc_contDiffOn`. -/
theorem manuscriptClosureInstance_pc_contDiffOn :
    ContDiffOn ℝ 2 (pcReg (1/2) (59/100) (9900/101325) (199/200) 5000 10000) (Ioc 0 1) :=
  (manuscriptClosureInstance PGw ν hPGw hν hcert hslope hd).pc_contDiffOn

/-- The water-balance weight `Λ^W = P_G^w λ_G + ν λ_L` of the manuscript's closure is positive on
`[0, 1]` (manuscript, after the definition of the Kirchhoff map `Φ`), via
`ClosureAssumptions.LamW_pos` of `FlowCell.Closures.Derived`. -/
theorem manuscriptClosureInstance_LamW_pos :
    ∀ s ∈ Icc (0:ℝ) 1, 0 < PGw * lamGcap (1 - 2*(59/100)) (59/100) (3/20) s
      + ν * lamLreg (1/2) (59/100) (199/200) 5000 s :=
  (manuscriptClosureInstance PGw ν hPGw hν hcert hslope hd).LamW_pos

/-- Manuscript `sec:closures`, "the water coefficient floor holds on all of `[0,1]` with an
explicit constant": `Λ^W` of the manuscript's closure is bounded below by a positive constant,
via `ClosureAssumptions.exists_LamW_floor`. -/
theorem manuscriptClosureInstance_exists_LamW_floor :
    ∃ c > 0, ∀ s ∈ Icc (0:ℝ) 1, c ≤ PGw * lamGcap (1 - 2*(59/100)) (59/100) (3/20) s
      + ν * lamLreg (1/2) (59/100) (199/200) 5000 s :=
  (manuscriptClosureInstance PGw ν hPGw hν hcert hslope hd).exists_LamW_floor

end Corollaries

end FlowCell.VGM
