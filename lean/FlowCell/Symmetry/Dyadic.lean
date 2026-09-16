import Mathlib

/-!
# Dyadic points of `[0, β]`

The dyadic levels `𝒟_i = {β j / 2^i : j = 0, …, 2^i}` and their union `𝒟 = ⋃ᵢ 𝒟_i`
from Lemma 1 (`lem:symmetry`) of `submission/manuscript_tipm.tex`, together with
SI Lemma S1 (`lem:dyadic-density`, `latex/supplementary_information.tex`): `𝒟` is dense
in `[0, β]`.

Level `i` is the set of endpoints of the `2^i` slabs
`(β j / 2^i, β (j+1) / 2^i)`, `j < 2^i`; level `i + 1` adds the midpoints of those slabs.
These are the combinatorial facts behind the induction in the proof of Lemma 1
(SI Section S3), formalized in `FlowCell.Symmetry.ReflectionPrinciple`.
-/

namespace FlowCell.Symmetry

/-- Level-`i` dyadic points of `[0, β]`:
`𝒟_i = {β j / 2^i : j = 0, 1, …, 2^i}` (manuscript Lemma 1, `lem:symmetry`). -/
def dyadicLevel (β : ℝ) (i : ℕ) : Set ℝ :=
  {x | ∃ j : ℕ, j ≤ 2 ^ i ∧ x = β * j / 2 ^ i}

/-- The dyadic set `𝒟 = ⋃ᵢ 𝒟_i` (manuscript Lemma 1, `lem:symmetry`;
SI Lemma S1, `lem:dyadic-density`). -/
def dyadicSet (β : ℝ) : Set ℝ :=
  ⋃ i, dyadicLevel β i

/-- `0 = β · 0 / 2^i` is a level-`i` point. -/
theorem zero_mem_dyadicLevel (β : ℝ) (i : ℕ) : (0 : ℝ) ∈ dyadicLevel β i :=
  ⟨0, Nat.zero_le _, by simp⟩

/-- `β = β · 2^i / 2^i` is a level-`i` point. -/
theorem right_mem_dyadicLevel (β : ℝ) (i : ℕ) : β ∈ dyadicLevel β i :=
  ⟨2 ^ i, le_rfl, by push_cast; field_simp⟩

/-- The levels are nested: `𝒟_i ⊆ 𝒟_{i+1}` (take `j ↦ 2 j`). -/
theorem dyadicLevel_subset_succ (β : ℝ) (i : ℕ) :
    dyadicLevel β i ⊆ dyadicLevel β (i + 1) := by
  rintro x ⟨j, hj, rfl⟩
  refine ⟨2 * j, ?_, ?_⟩
  · rw [pow_succ]; omega
  · push_cast; ring

/-- Every level-`i` point lies in `[0, β]`. -/
theorem dyadicLevel_subset_Icc {β : ℝ} (hβ : 0 ≤ β) (i : ℕ) :
    dyadicLevel β i ⊆ Set.Icc 0 β := by
  rintro x ⟨j, hj, rfl⟩
  have h2 : (0 : ℝ) < 2 ^ i := by positivity
  have hj' : (j : ℝ) ≤ 2 ^ i := by exact_mod_cast hj
  refine ⟨div_nonneg (mul_nonneg hβ (Nat.cast_nonneg j)) h2.le, ?_⟩
  rw [div_le_iff₀ h2]
  exact mul_le_mul_of_nonneg_left hj' hβ

/-- Each level is contained in the dyadic set. -/
theorem dyadicLevel_subset_dyadicSet (β : ℝ) (i : ℕ) : dyadicLevel β i ⊆ dyadicSet β :=
  Set.subset_iUnion (fun i => dyadicLevel β i) i

/-- The dyadic set lies in `[0, β]`. -/
theorem dyadicSet_subset_Icc {β : ℝ} (hβ : 0 ≤ β) : dyadicSet β ⊆ Set.Icc 0 β :=
  Set.iUnion_subset fun i => dyadicLevel_subset_Icc hβ i

/-- The left endpoint `a_{i,j} = β j / 2^i` of the `j`-th level-`i` slab is a level-`i`
point (SI, proof of Lemma 1). -/
theorem left_endpoint_mem (β : ℝ) {i j : ℕ} (hj : j < 2 ^ i) :
    β * j / 2 ^ i ∈ dyadicLevel β i :=
  ⟨j, hj.le, rfl⟩

/-- The right endpoint `b_{i,j} = β (j+1) / 2^i` of the `j`-th level-`i` slab is a
level-`i` point (SI, proof of Lemma 1). -/
theorem right_endpoint_mem (β : ℝ) {i j : ℕ} (hj : j < 2 ^ i) :
    β * (j + 1) / 2 ^ i ∈ dyadicLevel β i :=
  ⟨j + 1, hj, by simp⟩

/-- The midpoint `m_{i,j} = β (2j+1) / 2^{i+1}` of the `j`-th level-`i` slab is a
level-`(i+1)` point (SI, proof of Lemma 1). -/
theorem midpoint_mem_dyadicLevel_succ (β : ℝ) {i j : ℕ} (hj : j < 2 ^ i) :
    (β * j / 2 ^ i + β * (j + 1) / 2 ^ i) / 2 ∈ dyadicLevel β (i + 1) :=
  ⟨2 * j + 1, by rw [pow_succ]; omega, by push_cast; ring⟩

/-- Level `i + 1` consists of level `i` together with the midpoints of the level-`i`
slabs: `𝒟_{i+1} = 𝒟_i ∪ {m_{i,j} : j < 2^i}` (case on the parity of `j`;
SI, proof of Lemma 1, the set `𝒟_{i+1} ∖ 𝒟_i`). -/
theorem dyadicLevel_succ_eq (β : ℝ) (i : ℕ) :
    dyadicLevel β (i + 1) =
      dyadicLevel β i ∪
        {x | ∃ j : ℕ, j < 2 ^ i ∧ x = (β * j / 2 ^ i + β * (j + 1) / 2 ^ i) / 2} := by
  ext x
  constructor
  · rintro ⟨j, hj, rfl⟩
    rw [pow_succ] at hj
    obtain ⟨k, rfl | rfl⟩ := Nat.even_or_odd' j
    · exact Or.inl ⟨k, by omega, by push_cast; ring⟩
    · exact Or.inr ⟨k, by omega, by push_cast; ring⟩
  · rintro (h | ⟨j, hj, rfl⟩)
    · exact dyadicLevel_subset_succ β i h
    · exact midpoint_mem_dyadicLevel_succ β hj

/-- Elimination form of `dyadicLevel_succ_eq`: a level-`(i+1)` point is a level-`i` point
or the midpoint of a level-`i` slab. -/
theorem mem_dyadicLevel_succ_cases {β x : ℝ} {i : ℕ} (hx : x ∈ dyadicLevel β (i + 1)) :
    x ∈ dyadicLevel β i ∨
      ∃ j : ℕ, j < 2 ^ i ∧ x = (β * j / 2 ^ i + β * (j + 1) / 2 ^ i) / 2 := by
  rw [dyadicLevel_succ_eq] at hx
  exact hx

/-- SI Lemma S1 (`lem:dyadic-density`): `𝒟` is dense in `[0, β]`, i.e.
`[0, β] ⊆ closure 𝒟`. The proof is the one in the SI: given `x ∈ [0, β]` and `ε > 0`,
pick a level `i` with `β / 2^i < ε` and `j = ⌊2^i x / β⌋`; then
`β j / 2^i ≤ x < β (j+1) / 2^i`, so `β j / 2^i ∈ 𝒟_i` lies within `ε` of `x`. -/
theorem dyadicSet_dense {β : ℝ} (hβ : 0 < β) : Set.Icc 0 β ⊆ closure (dyadicSet β) := by
  rintro x ⟨hx0, hxβ⟩
  rw [Metric.mem_closure_iff]
  intro ε hε
  -- a level fine enough that the mesh `β / 2^i` is below `ε`
  obtain ⟨i, hi⟩ : ∃ i : ℕ, (1 / 2 : ℝ) ^ i < ε / β :=
    exists_pow_lt_of_lt_one (div_pos hε hβ) (by norm_num)
  have h2 : (0 : ℝ) < 2 ^ i := by positivity
  have hstep : β / 2 ^ i < ε := by
    calc β / 2 ^ i = (1 / 2 : ℝ) ^ i * β := by rw [one_div_pow]; ring
      _ < ε := (lt_div_iff₀ hβ).mp hi
  -- the floor index `j = ⌊2^i x / β⌋`, which satisfies `j ≤ 2^i` and `j ≤ 2^i x / β < j + 1`
  obtain ⟨j, hj, hjt, htj⟩ :
      ∃ j : ℕ, j ≤ 2 ^ i ∧ (j : ℝ) ≤ 2 ^ i * x / β ∧ 2 ^ i * x / β < j + 1 := by
    refine ⟨⌊2 ^ i * x / β⌋₊, Nat.floor_le_of_le ?_, Nat.floor_le (by positivity),
      Nat.lt_floor_add_one _⟩
    push_cast
    rw [div_le_iff₀ hβ]
    exact mul_le_mul_of_nonneg_left hxβ h2.le
  have hlo : β * j / 2 ^ i ≤ x := by
    rw [div_le_iff₀ h2]
    have := (le_div_iff₀ hβ).mp hjt
    linarith
  have hhi : x < β * (j + 1) / 2 ^ i := by
    rw [lt_div_iff₀ h2]
    have := (div_lt_iff₀ hβ).mp htj
    linarith
  refine ⟨β * j / 2 ^ i, dyadicLevel_subset_dyadicSet β i ⟨j, hj, rfl⟩, ?_⟩
  have hsplit : β * (j + 1) / 2 ^ i = β * j / 2 ^ i + β / 2 ^ i := by ring
  rw [Real.dist_eq, abs_lt]
  constructor <;> linarith

/-- SI Lemma S1 (`lem:dyadic-density`) in closure form: `closure 𝒟 = [0, β]`. -/
theorem closure_dyadicSet {β : ℝ} (hβ : 0 < β) : closure (dyadicSet β) = Set.Icc 0 β :=
  Set.Subset.antisymm (closure_minimal (dyadicSet_subset_Icc hβ.le) isClosed_Icc)
    (dyadicSet_dense hβ)

end FlowCell.Symmetry
