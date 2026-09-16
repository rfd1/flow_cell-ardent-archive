import FlowCell.Closures.Assumptions

/-!
# Coefficient properties derived from Assumption 2

Consequences of `ass:closures` (`submission/manuscript_tipm.tex`) that the scaled model relies
on:

* pointwise bounds on `λ_G`, `λ_L` over `[0,1]`, and `λ_G(s) = 0 ↔ s = 1`;
* the water-balance weight `Λ^W(s) := P_G^w λ_G(s) + ν λ_L(s)` (defined right after the
  Kirchhoff map `Φ`) is continuous and positive on `[0,1]`, has the endpoint values
  `Λ^W(0) = P_G^w`, `Λ^W(1) = ν`, and is therefore bounded below by a positive constant;
* the nitrogen weight `Λ_G^N(P, s) := (P − P_G^w) λ_G(s)` (defined after `eq:20`) is positive
  when `P > P_G^w` (`eq:gas-mixture`) in the two-phase regime `0 < s < 1` (`ass:regime`);
* the outlet ratio `ρ` of `eq:rho-def` is finite iff the trace saturation is below one, and
  then positive (remark following `ass:reference`);
* the coefficient floor `K Λ_G^N ≥ c_G > 0` of `eq:ass2` forces the pressure gap
  `P − P_G^w ≥ c_G / K` (same remark, using `λ_G ≤ 1`);
* sign and continuity of the Kirchhoff integrand `ν λ_L p_c' / Λ^W` on `(0,1]`, i.e.
  `Φ' = −ν λ_L p_c' / Λ^W > 0`.
-/

namespace FlowCell

open Set

namespace ClosureAssumptions

variable (C : ClosureAssumptions)

/-! ### Definitions -/

/-- `Λ^W(s) := P_G^w λ_G(s) + ν λ_L(s)`, the water-balance weight (manuscript, immediately
after the definition of the Kirchhoff map `Φ`). -/
noncomputable def LamW (s : ℝ) : ℝ := C.PGw * C.lamG s + C.ν * C.lamL s

/-- `Λ_G^N(P, s) := (P − P_G^w) λ_G(s)`, the nitrogen weight (manuscript, after `eq:20`, where
the saturation argument is `s = Ψ(Π − P)`). -/
noncomputable def LamGN (P s : ℝ) : ℝ := (P - C.PGw) * C.lamG s

/-- The outlet ratio `ρ` of `eq:rho-def`, written as a function of the outlet pressure `P_out`
and the trace saturation `s_Θ = Ψ(ϑ − P_out)`:
`ρ = Λ^W(s_Θ) / Λ_G^N(P_out, s_Θ) = Λ^W(s_Θ) / ((P_out − P_G^w) λ_G(s_Θ))`. -/
noncomputable def rhoOfSat (Pout sΘ : ℝ) : ℝ :=
  C.LamW sΘ / ((Pout - C.PGw) * C.lamG sΘ)

/-- `eq:rho-def`: `ρ = Λ^W(s_Θ) / Λ_G^N(P_out, s_Θ)`. -/
theorem rhoOfSat_eq_div_LamGN (Pout sΘ : ℝ) :
    C.rhoOfSat Pout sΘ = C.LamW sΘ / C.LamGN Pout sΘ := rfl

/-! ### Bounds on the relative mobilities (`ass:closures`) -/

/-- `λ_G ≤ 1` on `[0,1]`: `λ_G` is decreasing with `λ_G(0) = 1` (`ass:closures`). -/
theorem lamG_le_one : ∀ s ∈ Icc (0:ℝ) 1, C.lamG s ≤ 1 := fun s hs => by
  have h := C.lamG_anti.antitoneOn (left_mem_Icc.2 zero_le_one) hs hs.1
  rwa [C.lamG_zero] at h

/-- `λ_G ≥ 0` on `[0,1]`: `λ_G` is decreasing with `λ_G(1) = 0` (`ass:closures`). -/
theorem lamG_nonneg : ∀ s ∈ Icc (0:ℝ) 1, 0 ≤ C.lamG s := fun s hs => by
  have h := C.lamG_anti.antitoneOn hs (right_mem_Icc.2 zero_le_one) hs.2
  rwa [C.lamG_one] at h

/-- `λ_G > 0` on `[0,1)`: `λ_G` is strictly decreasing with `λ_G(1) = 0` (`ass:closures`). -/
theorem lamG_pos_of_lt_one : ∀ s ∈ Ico (0:ℝ) 1, 0 < C.lamG s := fun s hs => by
  have h := C.lamG_anti (Ico_subset_Icc_self hs) (right_mem_Icc.2 zero_le_one) hs.2
  rwa [C.lamG_one] at h

/-- On `[0,1]`, `λ_G(s) > 0` iff `s < 1` (`ass:closures`; the finiteness criterion for `ρ`
in `eq:rho-def` and the remark after `ass:reference`). -/
theorem lamG_pos_iff : ∀ s ∈ Icc (0:ℝ) 1, (0 < C.lamG s ↔ s < 1) := fun s hs => by
  have h := C.lamG_anti.lt_iff_gt (right_mem_Icc.2 zero_le_one) hs
  rwa [C.lamG_one] at h

/-- On `[0,1]`, `λ_G(s) = 0` iff `s = 1` (`ass:closures`: strictly decreasing with
`λ_G(1) = 0`). -/
theorem lamG_eq_zero_iff : ∀ s ∈ Icc (0:ℝ) 1, (C.lamG s = 0 ↔ s = 1) := fun s hs => by
  have h := C.lamG_anti.eq_iff_eq hs (right_mem_Icc.2 zero_le_one)
  rw [C.lamG_one] at h
  exact h.trans eq_comm

/-- `λ_L ≥ 0` on `[0,1]`: `λ_L` is increasing with `λ_L(0) = 0` (`ass:closures`). -/
theorem lamL_nonneg : ∀ s ∈ Icc (0:ℝ) 1, 0 ≤ C.lamL s := fun s hs => by
  have h := C.lamL_mono.monotoneOn (left_mem_Icc.2 zero_le_one) hs hs.1
  rwa [C.lamL_zero] at h

/-- `λ_L ≤ 1` on `[0,1]`: `λ_L` is increasing with `λ_L(1) = 1` (`ass:closures`). -/
theorem lamL_le_one : ∀ s ∈ Icc (0:ℝ) 1, C.lamL s ≤ 1 := fun s hs => by
  have h := C.lamL_mono.monotoneOn hs (right_mem_Icc.2 zero_le_one) hs.2
  rwa [C.lamL_one] at h

/-- `λ_L > 0` on `(0,1]`: `λ_L` is strictly increasing with `λ_L(0) = 0` (`ass:closures`). -/
theorem lamL_pos_of_pos : ∀ s ∈ Ioc (0:ℝ) 1, 0 < C.lamL s := fun s hs => by
  have h := C.lamL_mono (left_mem_Icc.2 zero_le_one) (Ioc_subset_Icc_self hs) hs.1
  rwa [C.lamL_zero] at h

/-! ### The water-balance weight `Λ^W` -/

/-- `Λ^W` is continuous on `[0,1]` (manuscript: "`λ_G` and `λ_L` are continuous on `[0,1]`",
after the definition of `Φ`). -/
theorem LamW_continuousOn : ContinuousOn C.LamW (Icc 0 1) := by
  have hG := C.lamG_cont
  have hL := C.lamL_cont
  unfold LamW
  fun_prop

/-- Endpoint value `Λ^W(0) = P_G^w` (manuscript, after the definition of `Φ`). -/
@[simp] theorem LamW_zero : C.LamW 0 = C.PGw := by
  simp [LamW, C.lamG_zero, C.lamL_zero]

/-- Endpoint value `Λ^W(1) = ν` (manuscript, after the definition of `Φ`). -/
@[simp] theorem LamW_one : C.LamW 1 = C.ν := by
  simp [LamW, C.lamG_one, C.lamL_one]

/-- `Λ^W > 0` on `[0,1]` (manuscript, after the definition of `Φ`: `P_G^w, ν > 0` and
`λ_G`, `λ_L` are never simultaneously zero). For `s < 1` the term `P_G^w λ_G(s)` is positive;
at `s = 1` the value is `ν`. -/
theorem LamW_pos : ∀ s ∈ Icc (0:ℝ) 1, 0 < C.LamW s := fun s hs => by
  rcases lt_or_eq_of_le hs.2 with h1 | h1
  · have hG : 0 < C.PGw * C.lamG s := mul_pos C.PGw_pos (C.lamG_pos_of_lt_one s ⟨hs.1, h1⟩)
    have hL : 0 ≤ C.ν * C.lamL s := mul_nonneg C.ν_pos.le (C.lamL_nonneg s hs)
    unfold LamW
    exact add_pos_of_pos_of_nonneg hG hL
  · subst h1
    rw [C.LamW_one]
    exact C.ν_pos

/-- `Λ^W` is bounded below by a positive constant on `[0,1]` (manuscript, after the
definition of `Φ`): a continuous positive function on a compact interval attains a positive
minimum. -/
theorem exists_LamW_floor : ∃ c > 0, ∀ s ∈ Icc (0:ℝ) 1, c ≤ C.LamW s := by
  obtain ⟨x, hx, hmin⟩ :=
    isCompact_Icc.exists_isMinOn (nonempty_Icc.2 zero_le_one) C.LamW_continuousOn
  exact ⟨C.LamW x, C.LamW_pos x hx, fun s hs => hmin hs⟩

/-! ### The nitrogen weight `Λ_G^N` and the outlet ratio `ρ` -/

/-- `Λ_G^N(P, s) > 0` when `P > P_G^w` (`eq:gas-mixture` in scaled form) and `0 ≤ s < 1`
(manuscript, after `eq:20`; the two-phase regime of `ass:regime`). -/
theorem LamGN_pos {P s : ℝ} (hP : C.PGw < P) (hs : s ∈ Ico (0:ℝ) 1) : 0 < C.LamGN P s :=
  mul_pos (sub_pos.2 hP) (C.lamG_pos_of_lt_one s hs)

/-- The denominator of `ρ` in `eq:rho-def` is nonzero iff the trace saturation is below one:
finiteness of `ρ` is equivalent to `s_Θ < 1` (remark after `eq:rho-def` and after
`ass:reference`, since `λ_G(1) = 0` and `λ_G` is strictly decreasing). -/
theorem rho_denom_ne_zero_iff {Pout sΘ : ℝ} (hP : C.PGw < Pout) (hs : sΘ ∈ Icc (0:ℝ) 1) :
    (Pout - C.PGw) * C.lamG sΘ ≠ 0 ↔ sΘ < 1 := by
  rw [mul_ne_zero_iff, and_iff_right (sub_pos.2 hP).ne', ne_eq, C.lamG_eq_zero_iff sΘ hs]
  exact hs.2.lt_iff_ne.symm

/-- Restatement of `rho_denom_ne_zero_iff` for `Λ_G^N(P_out, s_Θ)`. -/
theorem LamGN_ne_zero_iff {Pout sΘ : ℝ} (hP : C.PGw < Pout) (hs : sΘ ∈ Icc (0:ℝ) 1) :
    C.LamGN Pout sΘ ≠ 0 ↔ sΘ < 1 :=
  C.rho_denom_ne_zero_iff hP hs

/-- `ρ > 0` when the trace saturation satisfies `s_Θ < 1` (remark after `ass:reference`:
`Λ^W > 0` on `[0,1]` and `Λ_G^N(P_out, s_Θ) > 0`). -/
theorem rho_pos {Pout sΘ : ℝ} (hP : C.PGw < Pout) (hs : sΘ ∈ Ico (0:ℝ) 1) :
    0 < C.rhoOfSat Pout sΘ :=
  div_pos (C.LamW_pos sΘ (Ico_subset_Icc_self hs))
    (mul_pos (sub_pos.2 hP) (C.lamG_pos_of_lt_one sΘ hs))

/-- The coefficient floor `K Λ_G^N(P, s) ≥ c_G > 0` of `eq:ass2` forces the pressure gap
`P − P_G^w ≥ c_G / K` (remark after `ass:reference`, using `λ_G ≤ 1`). The gap is first shown
nonnegative, since otherwise `λ_G ≥ 0` would make the product nonpositive. -/
theorem pressure_gap_of_floor {K cG P s : ℝ} (hK : 0 < K) (hs : s ∈ Icc (0:ℝ) 1)
    (hcG : 0 < cG) (h : cG ≤ K * C.LamGN P s) : cG / K ≤ P - C.PGw := by
  have h1 := C.lamG_le_one s hs
  have h0 := C.lamG_nonneg s hs
  unfold LamGN at h
  have hgap : 0 ≤ P - C.PGw := not_lt.mp fun hneg => by
    have : K * ((P - C.PGw) * C.lamG s) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos hK.le (mul_nonpos_of_nonpos_of_nonneg hneg.le h0)
    linarith
  rw [div_le_iff₀ hK]
  calc cG ≤ K * ((P - C.PGw) * C.lamG s) := h
    _ ≤ K * ((P - C.PGw) * 1) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h1 hgap) hK.le
    _ = (P - C.PGw) * K := by ring

/-- The floor of `eq:ass2` yields a strictly positive pressure gap, `P > P_G^w`
(`eq:gas-mixture` in scaled form). -/
theorem pressure_gap_pos {K cG P s : ℝ} (hK : 0 < K) (hs : s ∈ Icc (0:ℝ) 1)
    (hcG : 0 < cG) (h : cG ≤ K * C.LamGN P s) : C.PGw < P := by
  have hgap := C.pressure_gap_of_floor hK hs hcG h
  have hq : 0 < cG / K := div_pos hcG hK
  linarith

/-! ### The Kirchhoff integrand `ν λ_L p_c' / Λ^W` -/

/-- The Kirchhoff integrand `ν λ_L(s) p_c'(s) / Λ^W(s)` is negative on `(0,1]` (manuscript,
definition of `Φ` and the sign of `Φ'`): `ν λ_L > 0`, `p_c' < 0`, `Λ^W > 0`. -/
theorem Phi_integrand_neg :
    ∀ s ∈ Ioc (0:ℝ) 1, C.ν * C.lamL s * C.pc' s / C.LamW s < 0 := fun s hs =>
  div_neg_of_neg_of_pos
    (mul_neg_of_pos_of_neg (mul_pos C.ν_pos (C.lamL_pos_of_pos s hs)) (C.pc'_neg s hs))
    (C.LamW_pos s (Ioc_subset_Icc_self hs))

/-- `Φ'(s) = −ν λ_L(s) p_c'(s) / Λ^W(s) > 0` on `(0,1]` (manuscript, after the definition of
`Φ`). -/
theorem Phi_deriv_pos :
    ∀ s ∈ Ioc (0:ℝ) 1, 0 < -(C.ν * C.lamL s * C.pc' s) / C.LamW s := fun s hs =>
  div_pos
    (neg_pos.2
      (mul_neg_of_pos_of_neg (mul_pos C.ν_pos (C.lamL_pos_of_pos s hs)) (C.pc'_neg s hs)))
    (C.LamW_pos s (Ioc_subset_Icc_self hs))

/-- The Kirchhoff integrand `ν λ_L p_c' / Λ^W` is continuous on `(0,1]` (`λ_L` continuous,
`p_c'` continuous on `(0,1]`, `Λ^W` continuous and positive). -/
theorem Phi_integrand_continuousOn :
    ContinuousOn (fun s => C.ν * C.lamL s * C.pc' s / C.LamW s) (Ioc 0 1) := by
  have hL := C.lamL_cont.mono Ioc_subset_Icc_self
  have hpc := C.pc'_continuousOn
  have hW := C.LamW_continuousOn.mono Ioc_subset_Icc_self
  have hW0 : ∀ s ∈ Ioc (0:ℝ) 1, C.LamW s ≠ 0 := fun s hs =>
    (C.LamW_pos s (Ioc_subset_Icc_self hs)).ne'
  exact ((continuousOn_const.mul hL).mul hpc).div hW hW0

/-- `Φ' = −ν λ_L p_c' / Λ^W` is continuous on `(0,1]`. -/
theorem Phi_deriv_continuousOn :
    ContinuousOn (fun s => -(C.ν * C.lamL s * C.pc' s) / C.LamW s) (Ioc 0 1) := by
  have hL := C.lamL_cont.mono Ioc_subset_Icc_self
  have hpc := C.pc'_continuousOn
  have hW := C.LamW_continuousOn.mono Ioc_subset_Icc_self
  have hW0 : ∀ s ∈ Ioc (0:ℝ) 1, C.LamW s ≠ 0 := fun s hs =>
    (C.LamW_pos s (Ioc_subset_Icc_self hs)).ne'
  exact ((continuousOn_const.mul hL).mul hpc).neg.div hW hW0

end ClosureAssumptions

end FlowCell
