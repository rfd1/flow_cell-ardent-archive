# FlowCell: machine-checked proofs for the TIPM manuscript

This directory is a self-contained Lean 4 project (Mathlib `v4.34.0`, Lean `v4.34.0`)
that formalizes the mathematical results of `submission/manuscript_tipm.tex` and
`latex/supplementary_information.tex`. Nothing here is imported by the Python package;
the Lean development is checked by `.github/workflows/lean.yml`.

## Building

```bash
cd lean
lake exe cache get   # Mathlib oleans (several GB, once)
lake build           # builds FlowCell
lake env lean FlowCell/Audit.lean   # prints the axioms the main theorems depend on
```

Toolchain: install `elan`, which reads `lean-toolchain`.

## Ground truth

The repository's truth-source order (code, artifacts, notes, prose) applies. Definitions
mirror the implementation: the cap polynomial and its coefficients follow
`src/flowcell_1d/constitutive_variants.py`, the wet-end continuations follow
`src/flowcell_1d/van_genuchten_m.py`, and every theorem statement cites the manuscript or
SI label (or line range) it renders.

## Traceability

Statuses: done (proved, standard axioms only); hypothesis (a fact the paper checks
numerically and the Lean statement takes as a named hypothesis).

| Paper label (file, lines) | Statement | Lean declaration | Status |
|---|---|---|---|
| `ass:closures` (manuscript 257-272) | Assumption 2 on the closures | `FlowCell.ClosureAssumptions` (explicit-derivative form), `ClosureAssumptions.ofContDiff` (from the paper's `C^2` wording), `lamG_contDiffOn`, `lamL_contDiffOn`, `pc_contDiffOn` | done |
| manuscript 462-471 | `Λ^W` continuous, positive on `[0,1]`, endpoint values, positive floor | `ClosureAssumptions.LamW_continuousOn`, `LamW_zero`, `LamW_one`, `LamW_pos`, `exists_LamW_floor` | done |
| manuscript 471-477 | `Φ' = -ν λ_L P_c'/Λ^W > 0`; `Φ` strictly increasing with derivative bounded away from zero on compact `I_s` | `ClosureAssumptions.Phi_deriv_pos`; `Kirchhoff.Phi_hasDerivWithinAt`, `Kirchhoff.Phi_strictMonoOn`, `Kirchhoff.exists_deriv_floor`; specialized to Assumption 2 in `ClosureAssumptions.admissibleInterval`, `ClosureAssumptions.Phi_strictMonoOn`, `Phi_strictMonoOn_Ioc`, `exists_Phi_deriv_floor` | done |
| manuscript 478-487 | inverse `Ψ`, `Ψ' = 1/(Φ'∘Ψ)`, `Ψ`, `Ψ'` bounded, `Ψ(0) = 1` | `Kirchhoff.Psi_Phi`, `Phi_Psi`, `Psi_hasDerivAt`, `Psi_lipschitzOnWith`, `Psi_zero`; for Assumption 2: `ClosureAssumptions.Psi_hasDerivAt`, `Psi_lipschitzOnWith`, `Psi_zero` | done |
| Kirchhoff note Prop. "Inverse tangent" (= manuscript 1214-1228) | `Ψ'(z) = Λ^W/(-ν λ_L p_c')` at `Ψ(z)` | `Kirchhoff.Psi_deriv_formula` | done |
| manuscript 503-512 | `Λ_G^N > 0` when `P > P_G^w` in the two-phase regime | `ClosureAssumptions.LamGN_pos` | done |
| `eq:rho-def` (manuscript 541-557) | `ρ` finite iff trace saturation `< 1`, then positive | `ClosureAssumptions.rho_denom_ne_zero_iff`, `rho_pos` | done |
| `ass:reference` remark (manuscript 924-932) | coefficient floor forces `P - P_G^w ≥ c_G/K` | `ClosureAssumptions.pressure_gap_of_floor`, `pressure_gap_pos` | done |
| SI `lem:dyadic-density` | `𝒟` dense in `[0, β]` | `Symmetry.dyadicSet_dense`, `Symmetry.closure_dyadicSet` | done |
| `lem:symmetry`, SI proof (SI 948-1031) | reflection induction: horizontal flux vanishes on `𝒟_i × (0,1)`, then on `Ω` | abstract principle `Symmetry.ReflectionData` (flux valued in `ℝ × ℝ` so both phases are tracked), `ReflectionData.midline_flux_zero`, `flux_zero_on_dyadicLevel`, `flux_zero`; concrete class `Symmetry.IsSol2D` (eqs 20-23 on a slab, Lemma 1's regularity class without the weak-divergence clause), covariance `reflect2D_isSol`, `pullback_isSol`, `restrict_isSol`, slab uniqueness `slab_unique` from `UniqueSol`; Lemma 1 as stated: `Symmetry.lemma_symmetry` | done |
| manuscript 614-648 | `∂_X P = ∂_X Π = 0`, `X`-independence, vertical fluxes independent of `X`, the 1D system eqs 33-34 | `Symmetry.dX_eq_zero`, `P_indep_X`, `flux_indep_X`, `oneD_system` | done |
| manuscript 698-728 | graded mesh: `eq:66a`, `eq:66b`, `eq:67`, `γ > 1 ⟺ φ < 1/2` | `Mesh.ell1_first_half`, `ell1_total`, `gamma_pow_eq`, `gamma_eq`, `one_lt_gamma_iff`, `exists_unique_gamma`, `mesh_wellDefined` | done |
| manuscript 730-880 | discrete spaces, norms, forms `b`, `b_c`, `a_0` | `SaddlePoint.MixedFESpaces` (abstract; concrete piecewise polynomials are Tier 2), `Qh`, `Wh` (`WithLp 2` products with the paper's norms), `bForm`, `bcForm`, `FrozenWeights`, `a0Form`, `MixedFESpaces.exists_L2_riesz` | done |
| SI `lem:discrete-b-infsup` | inf-sup for `b` and `b_c` with constant `≥ 1`, uniform in `c` | `SaddlePoint.bForm_infSup`, `bcForm_infSup` (witnesses `qb`, `qc`), displayed forms `bForm_infSup_iInf_iSup`, `bcForm_infSup_iInf_iSup`, injectivity `bForm_left_injective`, `bcForm_left_injective` | done |
| SI `lem:discrete-kernel-stability` | trivial left kernel, kernel dimensions, positive inf-sup constant | `SaddlePoint.a0Form_kernel_condition` (the SI's three-step kernel computation), `a0Form_kernel_infsup` (positive constant via `kernel_infsup`), `finrank_kerB_bForm`, `finrank_kerC_bcForm`, `finrank_kerB_bForm_eq_finrank_kerC_bcForm` | done |
| manuscript 1004-1013 | invertibility on the kernels is equivalent to a positive inf-sup constant | `SaddlePoint.exists_infSup_const_of_left_kernel_trivial`, `infSup_ge_of_forall_exists` | done |
| generalized saddle-point theorem (cited, Nicolaides 1982; Boffi, Brezzi, Fortin 2013) | unique solvability and stability of the block system | `SaddlePoint.saddle_point_solvable` | done |
| SI 1215-1235 | continuity constants of `a_0`, `b`, `b_c` (automatic in finite dimension) | `SaddlePoint.a0Form_continuity`, `bForm_continuity`, `bcForm_continuity` | done |
| `thm:discrete-frozen-linearization` | Theorem 1: unique solvability of the frozen problem for every `(L_h, R_h)` and the stability bound `eq:discrete-linearized-stability` | `SaddlePoint.discrete_frozen_linearization`, `discrete_frozen_linearization_existsUnique`, `discrete_frozen_linearization_stability` (for any `MixedFESpaces`, `FrozenWeights`, and coupling constant `c`; the frozen problem is `c = ρ̄`) | done |
| `eq:frozen-error-map` (manuscript 1041-1049) | frozen iteration propagates the error as `-A_0^{-1} E` to first order | `Newton.frozenMap_hasFDerivAt`, `frozen_error_map_isLittleO` | done |
| SI 344-348 | Weyl-type bound `σ_min(A_0 + E) ≥ σ_min(A_0) - ‖E‖` | `Newton.sigmaMin_add_ge`, `sigmaMin_pos_of_injective` (minimum-modulus `sigmaMin`) | done |
| SI 348-352 | Banach lemma: `‖A_0^{-1}E‖ < 1` gives invertibility with an explicit bound | `Newton.banach_lemma` | done |
| manuscript 1079-1110, SI 585-676 | raw VGM closures, closed-form derivatives, endpoint behaviour | `VGM.lamL`, `VGM.lamG`, `VGM.pc`, `VGM.D` with closed-form first and second derivatives (`lamL_hasDerivAt`, `pc_hasDerivAt`, `lamG_hasDerivAt`, `D_hasDerivAt`, ...), endpoint values, signs, the Bernoulli bounds `A_le`, `lamG_le`, and continuity at `s = 1` for `q_G > 0` (`lamG_continuousOn`) | done |
| SI `prop:admissible-exponents` (i) monotonicity, (iii) | `λ_L` strictly increasing for `a > -2/m` (concavity inequality from Bernoulli); `λ_G` nonincreasing on `[0,1]` iff `b ≥ 0`, dry-end overshoot for `b < 0` | `VGM.one_sub_rpow_le`, `lamL'_pos`, `lamL_strictMonoOn_Ioc`, `lamL_strictMonoOn`, `lamG_strictAntiOn_of_nonneg`, `exists_lamG_gt_one`, `lamG_antitoneOn_iff` | done |
| SI `prop:admissible-exponents` (i) asymptotics, (ii); SI 585-676 | `λ_L ~ m² s^{a+2/m}` at `0⁺` and the extension criterion `a > -2/m`; `A = θ/m + O(θ²)`; `λ_G ~ m^{-2m} θ^{q_G}` at `1⁻` and the criterion `q_G > 0`; `λ_G' = O(θ^{q_G-1})`, `λ_G'' = O(θ^{q_G-2})`; curvature dichotomy corrected to `q_G ≥ 2` or `q_G = 1` | `VGM.lamL_isEquivalent`, `lamL_tendsto_zero_iff`, `A_sub_theta_div_m_isBigO`, `lamG_isEquivalent`, `lamG_tendsto_zero_iff`, `lamG'_isBigO`, `lamG''_isBigO`, `lamG''_bounded_of_two_le`, `lamG''_bounded_of_q_eq_one`, `lamG''_unbounded_of_lt_two`, `lamG_curvature_bounded_iff` | done (statement corrected, see findings) |
| manuscript 1111-1120, SI 760-790 | capped gas mobility: coefficients as in `constitutive_variants.py`, `C^2` gluing at `s_c`, strict monotonicity, normalization; raw law strictly decreasing beyond `s_* = (1-1/(2m))^{m/(1-m)}`; `s_* < s_c` and `λ_G^{VGM}(s_c) < 1` for the manuscript constants by exact rational arithmetic | `VGM.lamGcap`, `cap_value`, `cap_deriv`, `cap_deriv2`, `lamGcap_hasDerivAt`, `q_pos_on_Icc` (the code's vertex certificate), `lamG'_neg_of_sstar_lt`, `sstar_lt_sc_manuscript`, `capA_pos_manuscript`, `lamGcap_strictAntiOn`, bundles `lamGcap_closure`, `lamGcap_closure_manuscript` | done; `q > 0` on `[0,1]` for the computed coefficients is the named hypothesis `hcert` (hypothesis) |
| manuscript 1143-1166 | the implied `p_c := ∫_s^1 D/λ_L` satisfies the capillary clause (`p_c(1) = 0`, `p_c' = -D/λ_L < 0`, `C^2` on `(0,1]`), differs from `p_c^{VGM}` by a constant below `s_ℓ`; the manuscript's closure satisfies Assumption 2 | `VGM.pcReg`, `pcReg_hasDerivWithinAt`, `pcReg'_neg`, `pcReg''_continuousOn`, `pcReg_eq_pc_add_const`, `VGM.manuscriptClosure` (parametric), `VGM.manuscriptClosureInstance` (the manuscript constants; remaining hypotheses `hcert`, `hslope`, `hd`), corollaries `manuscriptClosureInstance_lamG_contDiffOn`, `_pc_contDiffOn`, `_LamW_pos` | done (three named numeric hypotheses) |
| manuscript 1122-1159, SI 824-870 | wet-end quartic and cubic continuations (shifted Hermite form), `C^2` gluing at `s_ℓ`, `ℓ(1) = 1`, `ℓ''(1) = M_1`, `d''(1) = M_2`, strict monotonicity of the glued `λ_L`, positivity of the glued `D` | `VGM.ell`, `dcont`, `lamLreg`, `Dreg`, `ell_one`, `ell''_one`, `dcont''_one`, `lamLreg_hasDerivAt`, `Dreg_hasDerivAt`, `lamLreg_strictMonoOn`, `Dreg_pos`, bundles `lamLreg_closure`, `Dreg_closure` | done; `ℓ' > 0` and `d > 0` on `[s_ℓ, 1]` are the named hypotheses `hslope`, `hd` (hypothesis) |

## Status summary

Every theorem, lemma, proposition and derivation of the manuscript and SI listed above is
formalized and builds without `sorry`; the axiom audit reports only `propext`,
`Classical.choice`, and `Quot.sound`. Three facts remain named hypotheses because the paper
itself certifies them numerically rather than proving them: positivity of the cap's
quadratic factor `q` on `[0,1]` for the computed coefficients (`hcert`), `ℓ' > 0` on
`[s_ℓ, 1]` (`hslope`), and `d > 0` on `[s_ℓ, 1]` (`hd`). They are checked in double precision
by `tests/unit/test_constitutive_variants.py` and `tests/unit/test_vgm.py`, and a certified
Lean verification by rational-power bracketing is the planned Tier 2 module `VGM/Numerics`
(see `tasks/todo-lean-proofs.md`).

## Formalization notes and findings

- Assumption 2 is stated in explicit-derivative form (fields `lamG'`, `lamG''`, `pc'`, `pc''`
  with `HasDerivAt`/`HasDerivWithinAt`), and `ClosureAssumptions.ofContDiff` builds it from the
  paper's `C^2` wording. This avoids `derivWithin` bookkeeping downstream.
- The Kirchhoff module is parametrized by functions and an `AdmissibleInterval` hypothesis
  (integrand continuous on `[s₋, 1]`, `Φ' > 0`), which the closure module discharges. `Ψ` is
  `Function.invFunOn Φ I_s`, and "Ψ' bounded" is rendered as `LipschitzOnWith` on the closed
  image, matching the paper's "by continuous extension" at the endpoints.
- Lemma 1 is split into an abstract reflection principle (`ReflectionData`) whose fields are
  exactly the PDE facts the SI proof uses (restriction, slab uniqueness, reflection
  covariance, wall condition) and the concrete instantiation `Symmetry.Problem2D`, whose
  `IsSol2D` class writes the equations with slice derivatives. The induction carries
  two invariants: the field solves every level-`i` slab problem, and the flux vanishes on
  `𝒟_i × (0,1)`.
- The generalized saddle-point theorem needs only the inf-sup condition for `b_c` and the
  kernel condition; the inf-sup condition for `b` enters only the dimension count
  `dim K_b = dim K_c`. Continuity of the forms is automatic in finite dimension and is not a
  hypothesis anywhere.
- `Newton.sigmaMin` is the minimum modulus `inf_{‖x‖=1} ‖A x‖`, the operational meaning of the
  measured `σ_min`; equality with the smallest singular value is not needed.
- `frozenMap A0 F q := (A0 q)⁻¹ (A0 q q - F q)` makes "to first order" precise: its Fréchet
  derivative at a solution is `-A_0^{-1} E` with `E = A_1 - A_0`.
- SI Proposition S1(ii) claims `λ_G''` is bounded at `s = 1` iff `q_G ≥ 2`; this fails at
  `q_G = 1` (the manuscript's own choice `b_G = 1 - 2m`), where the second derivative is
  bounded because the leading coefficient `q_G(q_G - 1)` vanishes. The Lean theorem
  `VGM.lamG_curvature_bounded_iff` carries the corrected condition (`q_G ≥ 2` or `q_G = 1`),
  and `VGM.lamG''_unbounded_of_lt_two` shows the paper's claim holds for every other
  `q_G ∈ (0, 2)`. None of the SI's practical conclusions change: within `b ≥ 0` one has
  `q_G ≥ 2m > 1`, so the smallest bounded-curvature choice there is still `b = 2 - 2m`.
