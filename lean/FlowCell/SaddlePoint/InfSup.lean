import FlowCell.SaddlePoint.MixedSpaces
import FlowCell.SaddlePoint.Abstract

/-!
# The discrete coupling inf-sup conditions (SI Lemma S2, `lem:discrete-b-infsup`)

This file proves Lemma S2 of `latex/supplementary_information.tex` (`lem:discrete-b-infsup`,
SI lines 1037-1092) for the abstract mixed spaces of `MixedSpaces.lean`: for every `c ∈ ℝ`,

  `inf_{w_h ≠ 0} sup_{q_h ≠ 0} b(q_h, w_h) / (‖q_h‖ ‖w_h‖) ≥ 1`,
  `inf_{w_h ≠ 0} sup_{q̂_h ≠ 0} b_c(w_h, q̂_h) / (‖q̂_h‖ ‖w_h‖) ≥ 1`.

The proof is the SI's: the test elements `q_h^b(w_h)` and `q_{c,h}(w_h)` (`qb`, `qc`) satisfy
`b(q_h^b(w_h), w_h) = ‖q_h^b(w_h)‖² ≥ ‖q_h^b(w_h)‖ ‖w_h‖` (`bForm_qb`, `norm_sq_qb`) and
likewise for `b_c` (`bcForm_qc`, `norm_sq_qc`), so the supremum is at least `1` for every
nonzero `w_h`, uniformly in `c`.

The lemma is stated in three forms:

* the `∀∃` form consumed by the abstract saddle-point theorem (`bForm_infSup`,
  `bcForm_infSup`);
* the displayed `sup` and `inf sup` forms (`bForm_infSup_iSup`, `bForm_infSup_iInf_iSup`, and
  the `bcForm` analogues), obtained through `infSup_ge_of_forall_exists` of `Abstract.lean`;
* the injectivity of the constraint maps (`bForm_left_injective`, `bcForm_left_injective`),
  the hypothesis `hbc` of `saddle_point_solvable`.

Finally the dimension count of SI line 1135, `dim K_b = dim K_c = dim Q_h - dim W_h`, follows
from `finrank_kerB` and `finrank_kerC` (`finrank_kerB_bForm`, `finrank_kerC_bcForm`).
-/

namespace FlowCell.SaddlePoint

open scoped InnerProductSpace

variable {L S : Type*} [NormedAddCommGroup L] [InnerProductSpace ℝ L]
  [NormedAddCommGroup S] [InnerProductSpace ℝ S] [FiniteDimensional ℝ S]
  (M : MixedFESpaces L S)

/-! ### Norm bounds for the SI test elements -/

/-- SI, proof of `lem:discrete-b-infsup`: `‖w_h‖² ≤ ‖q_h^b(w_h)‖²`, since
`‖q_h^b(w_h)‖² = ‖w_h‖² + |N^W(1)|²`. -/
theorem norm_qb_sq_ge (w : Wh S) : ‖w‖ ^ 2 ≤ ‖qb M w‖ ^ 2 := by
  rw [norm_sq_qb]
  exact le_add_of_nonneg_right (sq_nonneg _)

/-- SI, proof of `lem:discrete-b-infsup`: `‖w_h‖ ≤ ‖q_h^b(w_h)‖`. -/
theorem norm_le_norm_qb (w : Wh S) : ‖w‖ ≤ ‖qb M w‖ :=
  (pow_le_pow_iff_left₀ (norm_nonneg _) (norm_nonneg _) two_ne_zero).mp (norm_qb_sq_ge M w)

/-- SI, proof of `lem:discrete-b-infsup`: `‖w_h‖² ≤ ‖q_{c,h}(w_h)‖²`, since
`‖q_{c,h}(w_h)‖² = ‖w_h‖² + |c N^N(1) - N^W(1)|²`. -/
theorem norm_qc_sq_ge (c : ℝ) (w : Wh S) : ‖w‖ ^ 2 ≤ ‖qc M c w‖ ^ 2 := by
  rw [norm_sq_qc]
  exact le_add_of_nonneg_right (sq_nonneg _)

/-- SI, proof of `lem:discrete-b-infsup`: `‖w_h‖ ≤ ‖q_{c,h}(w_h)‖`. -/
theorem norm_le_norm_qc (c : ℝ) (w : Wh S) : ‖w‖ ≤ ‖qc M c w‖ :=
  (pow_le_pow_iff_left₀ (norm_nonneg _) (norm_nonneg _) two_ne_zero).mp (norm_qc_sq_ge M c w)

/-- The test element `q_h^b(w_h)` is nonzero for nonzero `w_h`. -/
theorem qb_ne_zero {w : Wh S} (hw : w ≠ 0) : qb M w ≠ 0 := by
  intro h
  have hle := norm_le_norm_qb M w
  rw [h, norm_zero] at hle
  exact hw (norm_le_zero_iff.mp hle)

/-- The test element `q_{c,h}(w_h)` is nonzero for nonzero `w_h`. -/
theorem qc_ne_zero (c : ℝ) {w : Wh S} (hw : w ≠ 0) : qc M c w ≠ 0 := by
  intro h
  have hle := norm_le_norm_qc M c w
  rw [h, norm_zero] at hle
  exact hw (norm_le_zero_iff.mp hle)

/-! ### Lemma S2 in `∀∃` form -/

/-- **Lemma S2, first bound** (`lem:discrete-b-infsup`), in `∀∃` form with constant `1`: every
nonzero `w_h ∈ W_h` admits a nonzero `q_h ∈ Q_h` (namely `q_h^b(w_h)`) with
`1 · ‖q_h‖ ‖w_h‖ ≤ b(q_h, w_h)`. Proof: `b(q_h^b(w_h), w_h) = ‖q_h^b(w_h)‖² ≥ ‖q_h^b(w_h)‖ ‖w_h‖`. -/
theorem bForm_infSup (w : Wh S) (hw : w ≠ 0) :
    ∃ q : Qh M, q ≠ 0 ∧ 1 * ‖q‖ * ‖w‖ ≤ bForm M q w := by
  refine ⟨qb M w, qb_ne_zero M hw, ?_⟩
  calc 1 * ‖qb M w‖ * ‖w‖ = ‖qb M w‖ * ‖w‖ := by ring
    _ ≤ ‖qb M w‖ * ‖qb M w‖ :=
        mul_le_mul_of_nonneg_left (norm_le_norm_qb M w) (norm_nonneg _)
    _ = ‖qb M w‖ ^ 2 := by ring
    _ = bForm M (qb M w) w := by rw [norm_sq_qb, bForm_qb]

/-- **Lemma S2, second bound** (`lem:discrete-b-infsup`), in `∀∃` form with constant `1`,
uniformly in `c ∈ ℝ`: every nonzero `w_h ∈ W_h` admits a nonzero `q̂_h ∈ Q_h` (namely
`q_{c,h}(w_h)`) with `1 · ‖q̂_h‖ ‖w_h‖ ≤ b_c(w_h, q̂_h)`. Proof:
`b_c(w_h, q_{c,h}(w_h)) = ‖q_{c,h}(w_h)‖² ≥ ‖q_{c,h}(w_h)‖ ‖w_h‖`. -/
theorem bcForm_infSup (c : ℝ) (w : Wh S) (hw : w ≠ 0) :
    ∃ q : Qh M, q ≠ 0 ∧ 1 * ‖q‖ * ‖w‖ ≤ bcForm M c w q := by
  refine ⟨qc M c w, qc_ne_zero M c hw, ?_⟩
  calc 1 * ‖qc M c w‖ * ‖w‖ = ‖qc M c w‖ * ‖w‖ := by ring
    _ ≤ ‖qc M c w‖ * ‖qc M c w‖ :=
        mul_le_mul_of_nonneg_left (norm_le_norm_qc M c w) (norm_nonneg _)
    _ = ‖qc M c w‖ ^ 2 := by ring
    _ = bcForm M c w (qc M c w) := by rw [norm_sq_qc, bcForm_qc]

/-! ### Lemma S2 in the displayed `inf sup` form -/

/-- **Lemma S2, first bound, displayed form**: for every nonzero `w_h`,
`sup_{q_h ≠ 0} b(q_h, w_h) / (‖q_h‖ ‖w_h‖) ≥ 1`. -/
theorem bForm_infSup_iSup (w : Wh S) (hw : w ≠ 0) :
    1 ≤ ⨆ q : {q : Qh M // q ≠ 0}, bForm M q w / (‖(q : Qh M)‖ * ‖w‖) :=
  infSup_ge_of_forall_exists (bForm M) (bForm_infSup M) w hw

/-- **Lemma S2, second bound, displayed form**: for every `c ∈ ℝ` and nonzero `w_h`,
`sup_{q̂_h ≠ 0} b_c(w_h, q̂_h) / (‖q̂_h‖ ‖w_h‖) ≥ 1`. This is `infSup_ge_of_forall_exists`
applied to the flipped form `(q̂, w) ↦ b_c(w, q̂)`. -/
theorem bcForm_infSup_iSup (c : ℝ) (w : Wh S) (hw : w ≠ 0) :
    1 ≤ ⨆ q : {q : Qh M // q ≠ 0}, bcForm M c w q / (‖(q : Qh M)‖ * ‖w‖) :=
  infSup_ge_of_forall_exists (bcForm M c).flip (fun w hw => bcForm_infSup M c w hw) w hw

/-- The constant function `1 ∈ S_h^d` is nonzero, because its outlet trace is `1`. -/
theorem MixedFESpaces.one_ne_zero : M.one ≠ 0 := fun h => by
  have h1 := M.tr1_one
  rw [h, map_zero] at h1
  exact zero_ne_one h1

include M in
/-- `S_h^d` is nontrivial (it contains the constant function `1`). -/
theorem MixedFESpaces.nontrivial : Nontrivial S := ⟨⟨M.one, 0, M.one_ne_zero⟩⟩

include M in
/-- `W_h` has a nonzero element, `(1, 0)`, so the infimum over `w_h ≠ 0` in
`lem:discrete-b-infsup` is taken over a nonempty set. -/
theorem Wh.nonempty_ne_zero : Nonempty {w : Wh S // w ≠ 0} :=
  ⟨⟨Wh.mk M.one 0, fun h => M.one_ne_zero (congrArg Wh.NN h)⟩⟩

/-- **Lemma S2, first bound, as displayed** (`lem:discrete-b-infsup`):
`inf_{w_h ≠ 0} sup_{q_h ≠ 0} b(q_h, w_h) / (‖q_h‖ ‖w_h‖) ≥ 1`. -/
theorem bForm_infSup_iInf_iSup :
    1 ≤ ⨅ w : {w : Wh S // w ≠ 0}, ⨆ q : {q : Qh M // q ≠ 0},
      bForm M q w / (‖(q : Qh M)‖ * ‖(w : Wh S)‖) :=
  haveI := Wh.nonempty_ne_zero M
  le_ciInf fun w => bForm_infSup_iSup M w w.2

/-- **Lemma S2, second bound, as displayed** (`lem:discrete-b-infsup`): for every `c ∈ ℝ`,
`inf_{w_h ≠ 0} sup_{q̂_h ≠ 0} b_c(w_h, q̂_h) / (‖q̂_h‖ ‖w_h‖) ≥ 1`. -/
theorem bcForm_infSup_iInf_iSup (c : ℝ) :
    1 ≤ ⨅ w : {w : Wh S // w ≠ 0}, ⨆ q : {q : Qh M // q ≠ 0},
      bcForm M c w q / (‖(q : Qh M)‖ * ‖(w : Wh S)‖) :=
  haveI := Wh.nonempty_ne_zero M
  le_ciInf fun w => bcForm_infSup_iSup M c w w.2

/-! ### Injectivity of the constraint maps -/

/-- The constraint map of `b` has trivial left kernel in `W_h`: if `b(q_h, w_h) = 0` for all
`q_h` then `w_h = 0` (the form of the inf-sup condition for `b` consumed by `finrank_kerB`).
Proof: `0 = b(q_h^b(w_h), w_h) = ‖w_h‖² + |N^W(1)|²` forces `‖w_h‖ = 0`. -/
theorem bForm_left_injective : ∀ w : Wh S, (∀ q : Qh M, bForm M q w = 0) → w = 0 := by
  intro w hw
  have h := bForm_qb M w
  rw [hw] at h
  have h2 : ‖w‖ ^ 2 = 0 :=
    le_antisymm (by linarith [sq_nonneg (M.tr1 w.NW)]) (sq_nonneg _)
  exact norm_eq_zero.mp ((pow_eq_zero_iff two_ne_zero).mp h2)

/-- The constraint map of `b_c` has trivial left kernel in `W_h`: if `b_c(w_h, q̂_h) = 0` for
all `q̂_h` then `w_h = 0` (the hypothesis `hbc` of `saddle_point_solvable`, the inf-sup
condition for `b_c`). Proof: `0 = b_c(w_h, q_{c,h}(w_h)) = ‖w_h‖² + |c N^N(1) - N^W(1)|²`
forces `‖w_h‖ = 0`. -/
theorem bcForm_left_injective (c : ℝ) :
    ∀ w : Wh S, (∀ q : Qh M, bcForm M c w q = 0) → w = 0 := by
  intro w hw
  have h := bcForm_qc M c w
  rw [hw] at h
  have h2 : ‖w‖ ^ 2 = 0 :=
    le_antisymm (by linarith [sq_nonneg (c * M.tr1 w.NN - M.tr1 w.NW)]) (sq_nonneg _)
  exact norm_eq_zero.mp ((pow_eq_zero_iff two_ne_zero).mp h2)

/-! ### The kernel dimensions (SI line 1135) -/

/-- **Dimension of `K_b`** (SI line 1135): `dim K_b + dim W_h = dim Q_h`, from the inf-sup
condition for `b` (`bForm_left_injective`) and `finrank_kerB`. -/
theorem finrank_kerB_bForm :
    Module.finrank ℝ (kerB (bForm M)) + Module.finrank ℝ (Wh S) = Module.finrank ℝ (Qh M) :=
  finrank_kerB (bForm M) (bForm_left_injective M)

/-- **Dimension of `K_c`** (SI line 1135): `dim K_c + dim W_h = dim Q_h` for every `c ∈ ℝ`,
from the inf-sup condition for `b_c` (`bcForm_left_injective`) and `finrank_kerC`. -/
theorem finrank_kerC_bcForm (c : ℝ) :
    Module.finrank ℝ (kerC (bcForm M c)) + Module.finrank ℝ (Wh S) =
      Module.finrank ℝ (Qh M) :=
  finrank_kerC (bcForm M c) (bcForm_left_injective M c)

/-- SI line 1135, `dim K_b = dim Q_h - dim W_h`. -/
theorem finrank_kerB_bForm_eq_sub :
    Module.finrank ℝ (kerB (bForm M)) = Module.finrank ℝ (Qh M) - Module.finrank ℝ (Wh S) :=
  Nat.eq_sub_of_add_eq (finrank_kerB_bForm M)

/-- SI line 1135, `dim K_c = dim Q_h - dim W_h`. -/
theorem finrank_kerC_bcForm_eq_sub (c : ℝ) :
    Module.finrank ℝ (kerC (bcForm M c)) =
      Module.finrank ℝ (Qh M) - Module.finrank ℝ (Wh S) :=
  Nat.eq_sub_of_add_eq (finrank_kerC_bcForm M c)

/-- SI line 1135, `dim K_b = dim K_c` for every `c ∈ ℝ`. -/
theorem finrank_kerB_bForm_eq_finrank_kerC_bcForm (c : ℝ) :
    Module.finrank ℝ (kerB (bForm M)) = Module.finrank ℝ (kerC (bcForm M c)) :=
  finrank_kerB_eq_finrank_kerC (bForm M) (bcForm M c) (bForm_left_injective M)
    (bcForm_left_injective M c)

end FlowCell.SaddlePoint
