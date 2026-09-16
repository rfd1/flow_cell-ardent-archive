import FlowCell.SaddlePoint.KernelStability
import FlowCell.SaddlePoint.InfSup

/-!
# Theorem 1: discrete solvability of the frozen linearization

This file assembles Theorem 1 of the manuscript (`thm:discrete-frozen-linearization`,
`submission/manuscript_tipm.tex`) from its three ingredients:

* the finite-dimensional generalized saddle-point theorem `saddle_point_solvable`
  (`FlowCell.SaddlePoint.Abstract`, Nicolaides 1982; Boffi, Brezzi, Fortin 2013);
* the inf-sup condition for the coupling family `b_c` (SI Lemma S2, `lem:discrete-b-infsup`),
  consumed here in the form "`b_c(w, ·) = 0` forces `w = 0`" (`bcForm_left_injective` of
  `InfSup`, proved from the SI test element `q_{c,h}(w_h)` of `MixedSpaces`);
* the kernel stability of the frozen Kirchhoff block `a_{0,h}` on `K_b × K_c` (SI Lemma S3,
  `lem:discrete-kernel-stability`, `a0Form_kernel_condition` of `KernelStability`).

The frozen linear problem `eqs:discrete-linearized` reads: given `L_h ∈ Q_h'` and
`R_h ∈ W_h'`, find `(q_h, w_h) ∈ Q_h × W_h` with

* `eq:discrete-linearized-a`: `a_{0,h}(q_h, q̂_h) + b_{ρ̄}(w_h, q̂_h) = L_h(q̂_h)` for all
  `q̂_h ∈ Q_h`, and
* `eq:discrete-linearized-b`: `b(q_h, ŵ_h) = R_h(ŵ_h)` for all `ŵ_h ∈ W_h`,

where `b_{ρ̄}` is the member `c = ρ̄` of the family `b_c` (`eq:bc-form`), `ρ̄` being the frozen
outlet ratio, finite and positive under the admissibility assumptions of the main text.  In
Lean the two equations are exactly the two conjuncts
`∀ q', a0Form M Wt p.1 q' + bcForm M c p.2 q' = Lh q'` and `∀ w', bForm M p.1 w' = Rh w'` of
the statements below, with `p = (q_h, w_h)`; the constant `c` is left free, so the theorem
holds for every member of the `b_c` family and in particular for `c = ρ̄`.
-/

namespace FlowCell.SaddlePoint

open scoped InnerProductSpace

variable {L S : Type*} [NormedAddCommGroup L] [InnerProductSpace ℝ L]
  [NormedAddCommGroup S] [InnerProductSpace ℝ S] [FiniteDimensional ℝ S]

/-! ### Theorem 1 -/

/-- **Theorem 1 (`thm:discrete-frozen-linearization`, discrete solvability of the frozen
linearization).** For the mixed spaces `M`, frozen weights `Wt` bounded below by positive
constants (Assumptions `ass:closures` and `ass:reference` of the main text enter only through
`FrozenWeights`), and any coupling constant `c` (the frozen problem is the member `c = ρ̄`):
there is a constant `C_h(q̄_h) ≥ 0` such that for every `L_h ∈ Q_h'` and `R_h ∈ W_h'` the
frozen linear problem `eqs:discrete-linearized`,

  `a_{0,h}(q_h, q̂_h) + b_c(w_h, q̂_h) = L_h(q̂_h)  ∀ q̂_h`  (`eq:discrete-linearized-a`),
  `b(q_h, ŵ_h) = R_h(ŵ_h)  ∀ ŵ_h`  (`eq:discrete-linearized-b`),

has exactly one solution `p = (q_h, w_h) ∈ Q_h × W_h`, and every solution obeys the stability
bound `eq:discrete-linearized-stability`
`‖q_h‖_{Q_h} + ‖w_h‖_{W_h} ≤ C_h(q̄_h) (‖L_h‖_{Q_h'} + ‖R_h‖_{W_h'})`.

This is `saddle_point_solvable` applied to `a_{0,h}`, `b`, `b_c` with the inf-sup condition
for `b_c` (SI Lemma S2) and the kernel condition (SI Lemma S3). -/
theorem discrete_frozen_linearization (M : MixedFESpaces L S) (Wt : FrozenWeights M) (c : ℝ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (Lh : Qh M →L[ℝ] ℝ) (Rh : Wh S →L[ℝ] ℝ),
      (∃! p : Qh M × Wh S, (∀ q', a0Form M Wt p.1 q' + bcForm M c p.2 q' = Lh q') ∧
        ∀ w', bForm M p.1 w' = Rh w') ∧
      ∀ p : Qh M × Wh S, (∀ q', a0Form M Wt p.1 q' + bcForm M c p.2 q' = Lh q') →
        (∀ w', bForm M p.1 w' = Rh w') → ‖p.1‖ + ‖p.2‖ ≤ C * (‖Lh‖ + ‖Rh‖) :=
  saddle_point_solvable (a0Form M Wt) (bForm M) (bcForm M c)
    (bcForm_left_injective M c) (a0Form_kernel_condition M Wt c)

/-- **Theorem 1, existence and uniqueness clause**: for every `L_h ∈ Q_h'` and `R_h ∈ W_h'`
the frozen linear problem `eqs:discrete-linearized` (`eq:discrete-linearized-a` and
`eq:discrete-linearized-b`, the two conjuncts) admits a unique solution
`(q_h, w_h) ∈ Q_h × W_h`. -/
theorem discrete_frozen_linearization_existsUnique (M : MixedFESpaces L S)
    (Wt : FrozenWeights M) (c : ℝ) (Lh : Qh M →L[ℝ] ℝ) (Rh : Wh S →L[ℝ] ℝ) :
    ∃! p : Qh M × Wh S, (∀ q', a0Form M Wt p.1 q' + bcForm M c p.2 q' = Lh q') ∧
      ∀ w', bForm M p.1 w' = Rh w' := by
  obtain ⟨C, -, h⟩ := discrete_frozen_linearization M Wt c
  exact (h Lh Rh).1

/-- **Theorem 1, stability clause** (`eq:discrete-linearized-stability`): there is
`C_h(q̄_h) ≥ 0`, independent of the data, such that every solution `(q_h, w_h)` of
`eqs:discrete-linearized` with data `(L_h, R_h)` satisfies
`‖q_h‖_{Q_h} + ‖w_h‖_{W_h} ≤ C_h(q̄_h) (‖L_h‖_{Q_h'} + ‖R_h‖_{W_h'})`. -/
theorem discrete_frozen_linearization_stability (M : MixedFESpaces L S) (Wt : FrozenWeights M)
    (c : ℝ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (Lh : Qh M →L[ℝ] ℝ) (Rh : Wh S →L[ℝ] ℝ) (p : Qh M × Wh S),
      (∀ q', a0Form M Wt p.1 q' + bcForm M c p.2 q' = Lh q') →
        (∀ w', bForm M p.1 w' = Rh w') → ‖p.1‖ + ‖p.2‖ ≤ C * (‖Lh‖ + ‖Rh‖) := by
  obtain ⟨C, hC, h⟩ := discrete_frozen_linearization M Wt c
  exact ⟨C, hC, fun Lh Rh p h1 h2 => (h Lh Rh).2 p h1 h2⟩

end FlowCell.SaddlePoint
