import FlowCell

/-!
# Axiom audit

The main theorems of the development are listed here. Running
`lake env lean FlowCell/Audit.lean` prints the axioms each depends on; the only
acceptable ones are `propext`, `Classical.choice`, and `Quot.sound`. CI additionally runs
`leanprover-community/axiom-audit` over the whole `FlowCell` namespace.
-/

-- Closures (Assumption 2 and its consequences)
#print axioms FlowCell.ClosureAssumptions.lamG_contDiffOn
#print axioms FlowCell.ClosureAssumptions.pc_contDiffOn
#print axioms FlowCell.ClosureAssumptions.LamW_pos
#print axioms FlowCell.ClosureAssumptions.exists_LamW_floor
#print axioms FlowCell.ClosureAssumptions.LamGN_pos
#print axioms FlowCell.ClosureAssumptions.rho_denom_ne_zero_iff
#print axioms FlowCell.ClosureAssumptions.rho_pos
#print axioms FlowCell.ClosureAssumptions.pressure_gap_of_floor
#print axioms FlowCell.ClosureAssumptions.Phi_deriv_pos

-- Kirchhoff transform
#print axioms FlowCell.Kirchhoff.Phi_hasDerivWithinAt
#print axioms FlowCell.Kirchhoff.Phi_strictMonoOn
#print axioms FlowCell.Kirchhoff.exists_deriv_floor
#print axioms FlowCell.Kirchhoff.Psi_hasDerivAt
#print axioms FlowCell.Kirchhoff.Psi_deriv_formula
#print axioms FlowCell.Kirchhoff.Psi_lipschitzOnWith
#print axioms FlowCell.Kirchhoff.Psi_zero

-- Kirchhoff transform specialized to Assumption 2
#print axioms FlowCell.ClosureAssumptions.admissibleInterval
#print axioms FlowCell.ClosureAssumptions.Phi_strictMonoOn_Ioc
#print axioms FlowCell.ClosureAssumptions.Psi_deriv_formula
#print axioms FlowCell.ClosureAssumptions.Psi_lipschitzOnWith

-- Mixed spaces: test-element identities of SI Lemma S2 and the Riesz lift
#print axioms FlowCell.SaddlePoint.bForm_qb
#print axioms FlowCell.SaddlePoint.bcForm_qc
#print axioms FlowCell.SaddlePoint.MixedFESpaces.exists_L2_riesz

-- SI Lemma S2, SI Lemma S3, continuity constants, and Theorem 1
#print axioms FlowCell.SaddlePoint.bForm_infSup
#print axioms FlowCell.SaddlePoint.bcForm_infSup
#print axioms FlowCell.SaddlePoint.bForm_infSup_iInf_iSup
#print axioms FlowCell.SaddlePoint.bcForm_infSup_iInf_iSup
#print axioms FlowCell.SaddlePoint.finrank_kerB_bForm_eq_finrank_kerC_bcForm
#print axioms FlowCell.SaddlePoint.a0Form_continuity
#print axioms FlowCell.SaddlePoint.a0Form_kernel_condition
#print axioms FlowCell.SaddlePoint.a0Form_kernel_infsup
#print axioms FlowCell.SaddlePoint.discrete_frozen_linearization
#print axioms FlowCell.SaddlePoint.discrete_frozen_linearization_existsUnique
#print axioms FlowCell.SaddlePoint.discrete_frozen_linearization_stability

-- Raw VGM closures
#print axioms FlowCell.VGM.lamL_hasDerivAt
#print axioms FlowCell.VGM.pc_hasDerivAt
#print axioms FlowCell.VGM.lamG_hasDerivAt
#print axioms FlowCell.VGM.D'_hasDerivAt
#print axioms FlowCell.VGM.lamG_le
#print axioms FlowCell.VGM.lamG_continuousOn

-- SI Proposition S1 (i) monotonicity and (iii)
#print axioms FlowCell.VGM.lamL_strictMonoOn_Ioc
#print axioms FlowCell.VGM.lamL_strictMonoOn
#print axioms FlowCell.VGM.lamG_strictAntiOn_of_nonneg
#print axioms FlowCell.VGM.exists_lamG_gt_one
#print axioms FlowCell.VGM.lamG_antitoneOn_iff

-- SI Proposition S1 (i) asymptotics and (ii), with the corrected curvature dichotomy
#print axioms FlowCell.VGM.lamL_isEquivalent
#print axioms FlowCell.VGM.lamL_tendsto_zero_iff
#print axioms FlowCell.VGM.lamG_isEquivalent
#print axioms FlowCell.VGM.lamG_tendsto_zero_iff
#print axioms FlowCell.VGM.lamG'_isBigO
#print axioms FlowCell.VGM.lamG''_isBigO
#print axioms FlowCell.VGM.lamG''_bounded_of_two_le
#print axioms FlowCell.VGM.lamG''_bounded_of_q_eq_one
#print axioms FlowCell.VGM.lamG''_unbounded_of_lt_two
#print axioms FlowCell.VGM.lamG_curvature_bounded_iff

-- Assumption 2 for the manuscript's closure (three named numeric hypotheses remain)
#print axioms FlowCell.VGM.pcReg_hasDerivWithinAt
#print axioms FlowCell.VGM.pcReg_eq_pc_add_const
#print axioms FlowCell.VGM.manuscriptClosure
#print axioms FlowCell.VGM.manuscriptClosureInstance
#print axioms FlowCell.VGM.manuscriptClosureInstance_lamG_contDiffOn
#print axioms FlowCell.VGM.manuscriptClosureInstance_pc_contDiffOn
#print axioms FlowCell.VGM.manuscriptClosureInstance_LamW_pos

-- Graded mesh
#print axioms FlowCell.Mesh.gamma_eq
#print axioms FlowCell.Mesh.one_lt_gamma_iff
#print axioms FlowCell.Mesh.exists_unique_gamma
#print axioms FlowCell.Mesh.mesh_wellDefined

-- Perturbation bounds and the frozen error map
#print axioms FlowCell.Newton.sigmaMin_add_ge
#print axioms FlowCell.Newton.sigmaMin_pos_of_injective
#print axioms FlowCell.Newton.banach_lemma
#print axioms FlowCell.Newton.frozenMap_hasFDerivAt
#print axioms FlowCell.Newton.frozen_error_map_isLittleO

-- Generalized saddle-point theorem and bridge lemmas
#print axioms FlowCell.SaddlePoint.saddle_point_solvable
#print axioms FlowCell.SaddlePoint.exists_infSup_const_of_left_kernel_trivial
#print axioms FlowCell.SaddlePoint.kernel_infsup
#print axioms FlowCell.SaddlePoint.infSup_ge_of_forall_exists
#print axioms FlowCell.SaddlePoint.finrank_kerB
#print axioms FlowCell.SaddlePoint.finrank_kerC

-- Dyadic density and the abstract reflection principle
#print axioms FlowCell.Symmetry.dyadicSet_dense
#print axioms FlowCell.Symmetry.closure_dyadicSet
#print axioms FlowCell.Symmetry.ReflectionData.flux_zero_on_dyadicLevel
#print axioms FlowCell.Symmetry.ReflectionData.flux_zero

-- Lemma 1 for the concrete two-dimensional problem class and the 1D reduction
#print axioms FlowCell.Symmetry.reflect2D_isSol
#print axioms FlowCell.Symmetry.pullback_isSol
#print axioms FlowCell.Symmetry.slab_unique
#print axioms FlowCell.Symmetry.restrict_isSol
#print axioms FlowCell.Symmetry.lemma_symmetry
#print axioms FlowCell.Symmetry.dX_eq_zero
#print axioms FlowCell.Symmetry.P_indep_X
#print axioms FlowCell.Symmetry.flux_indep_X
#print axioms FlowCell.Symmetry.oneD_system

-- Capped gas mobility
#print axioms FlowCell.VGM.hasDerivAt_piecewise
#print axioms FlowCell.VGM.q_pos_on_Icc
#print axioms FlowCell.VGM.lamG'_neg_of_sstar_lt
#print axioms FlowCell.VGM.sstar_lt_sc_manuscript
#print axioms FlowCell.VGM.capA_pos_manuscript
#print axioms FlowCell.VGM.lamGcap_closure
#print axioms FlowCell.VGM.lamGcap_closure_manuscript

-- Wet-end continuations
#print axioms FlowCell.VGM.ell_one
#print axioms FlowCell.VGM.ell''_one
#print axioms FlowCell.VGM.dcont''_one
#print axioms FlowCell.VGM.lamLreg_closure
#print axioms FlowCell.VGM.Dreg_closure
