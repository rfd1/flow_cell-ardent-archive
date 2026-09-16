import FlowCell.Symmetry.Dyadic

/-!
# The reflection principle behind Lemma 1 (`lem:symmetry`)

Lemma 1 of `submission/manuscript_tipm.tex` (`lem:symmetry`, conclusion `eq:26`) states
that the horizontal flux components vanish on `𝒟_i × (0,1)` for every `i`, hence on all
of `Ω = (0,β) × (0,1)`. Its proof (SI Section S3, identity `eq:si-symmetry-identity`) is an
induction on `i` that uses only five properties of the slab problems: the reflection
`eq:si-slab-reflection` negates the horizontal flux (`eq:si-reflected-fluxes`), reflection
maps solutions to solutions, solutions satisfy the wall condition (`eq:22`) on the slab's
vertical sides, a solution restricts to a solution on each sub-slab cut along a line of
vanishing horizontal flux, and slab problems are unique (for every `K_xx > 0`).

This file packages those properties as the hypotheses of `ReflectionData` and derives the
lemma from them; all PDE content lives in the hypotheses. The tracked horizontal flux takes
values in an arbitrary real normed space `V`, so that `FlowCell.Symmetry.Problem2D` can
instantiate it with `V = ℝ × ℝ` (nitrogen and water components together).
-/

namespace FlowCell.Symmetry

/-- Abstract data for the reflection argument in the proof of Lemma 1 (SI Section S3).
`IsSol a b K u` means: `u` solves the slab problem on `(a,b) × (0,1)` with horizontal
permeability `K` and homogeneous lateral (normal-flux) conditions; `Nx u (x, y) : V` collects
the horizontal flux components of interest in a real normed space `V`; `reflect a b u` is
the field reflected across the slab's vertical midline (with the horizontal flux negated).
The target `V` is a vector space rather than `ℝ` so that the concrete problem can track the
nitrogen and water components at once (restricting to a sub-slab needs both wall
conditions). -/
structure ReflectionData (Fields : Type*) (V : Type*) [NormedAddCommGroup V]
    [NormedSpace ℝ V] where
  /-- `IsSol a b K u`: `u` solves the slab problem on `(a,b) × (0,1)` with horizontal
  permeability `K` and homogeneous normal-flux conditions on the vertical sides. -/
  IsSol : ℝ → ℝ → ℝ → Fields → Prop
  /-- `Nx u (x, y)`: the horizontal flux components `N ⋅ n_X` of `u` at `(x, y)`, collected in
  the real normed space `V` (for the concrete problem `V = ℝ × ℝ` holds the nitrogen and
  water components together). -/
  Nx : Fields → ℝ × ℝ → V
  /-- `reflect a b u`: the fields reflected across the midline of `(a,b)`
  (`eq:si-slab-reflection`, `eq:si-reflected-scalars`, `eq:si-reflected-fluxes`). -/
  reflect : ℝ → ℝ → Fields → Fields
  /-- The reflected horizontal flux is the negated flux at the mirror point
  (`eq:si-reflected-fluxes`). -/
  Nx_reflect : ∀ a b u x y, Nx (reflect a b u) (x, y) = -(Nx u (a + b - x, y))
  /-- Reflection maps slab solutions to slab solutions (the data are `X`-independent and
  `K` is diagonal). -/
  reflect_sol : ∀ a b K u, IsSol a b K u → IsSol a b K (reflect a b u)
  /-- The wall condition (`eq:22`) on the vertical sides of the slab. -/
  wall : ∀ a b K u, IsSol a b K u → ∀ y ∈ Set.Ioo (0:ℝ) 1, Nx u (a, y) = 0 ∧ Nx u (b, y) = 0
  /-- A slab solution whose horizontal flux vanishes on an interior vertical line `x = c`
  restricts to a slab solution on each side of that line. -/
  restrict : ∀ a b c K u, a < c → c < b → IsSol a b K u →
    (∀ y ∈ Set.Ioo (0:ℝ) 1, Nx u (c, y) = 0) → IsSol a c K u ∧ IsSol c b K u
  /-- Uniqueness of the slab problem (the manuscript's uniqueness assumption for every
  `K_xx > 0`, transported to the slab by rescaling): two solutions have the same horizontal
  flux on the closed slab. -/
  unique : ∀ a b K u v, a < b → 0 < K → IsSol a b K u → IsSol a b K v →
    ∀ x ∈ Set.Icc a b, ∀ y ∈ Set.Ioo (0:ℝ) 1, Nx u (x, y) = Nx v (x, y)

namespace ReflectionData

variable {Fields V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
  (R : ReflectionData Fields V)

/-- The reflection step of the proof of Lemma 1 (SI Section S3): on a slab `(a,b)` the
solution coincides with its reflection, and the reflection fixes the midline `x = (a+b)/2`
where it negates the horizontal flux, so that flux vanishes on the midline. -/
theorem midline_flux_zero {a b K : ℝ} {u : Fields} (hab : a < b) (hK : 0 < K)
    (hu : R.IsSol a b K u) :
    ∀ y ∈ Set.Ioo (0 : ℝ) 1, R.Nx u ((a + b) / 2, y) = 0 := by
  intro y hy
  have hmid : (a + b) / 2 ∈ Set.Icc a b := ⟨by linarith, by linarith⟩
  have h := R.unique a b K u (R.reflect a b u) hab hK hu (R.reflect_sol a b K u hu)
    _ hmid y hy
  rw [R.Nx_reflect, show a + b - (a + b) / 2 = (a + b) / 2 by ring] at h
  -- `v = -v` forces `2 • v = 0`, hence `v = 0` in the real vector space `V`
  have h2 : (2 : ℝ) • R.Nx u ((a + b) / 2, y) = 0 := by
    rw [two_smul]
    exact eq_neg_iff_add_eq_zero.mp h
  rcases smul_eq_zero.mp h2 with h0 | h0
  · exact absurd h0 two_ne_zero
  · exact h0

/-- The inductive core of the proof of Lemma 1 (SI Section S3): a solution on
`(0,β) × (0,1)` is a slab solution on every level-`i` slab
`Ω_{i,j} = (β j / 2^i, β (j+1) / 2^i) × (0,1)`, `j < 2^i`. The step from `i` to `i + 1`
cuts each level-`i` slab along its midline, where `midline_flux_zero` gives vanishing
horizontal flux, and restricts. -/
theorem isSol_dyadicSlabs {β K : ℝ} {u : Fields} (hβ : 0 < β) (hK : 0 < K)
    (hu : R.IsSol 0 β K u) (i : ℕ) :
    ∀ j : ℕ, j < 2 ^ i → R.IsSol (β * j / 2 ^ i) (β * (j + 1) / 2 ^ i) K u := by
  induction i with
  | zero =>
    intro j hj
    obtain rfl : j = 0 := by omega
    simpa using hu
  | succ i ih =>
    intro j hj
    rw [pow_succ] at hj
    obtain ⟨k, hk⟩ := Nat.even_or_odd' j
    have hk' : k < 2 ^ i := by omega
    have hsol := ih k hk'
    have h2 : (0 : ℝ) < 2 ^ i := by positivity
    have hab : β * k / 2 ^ i < β * (k + 1) / 2 ^ i := by
      rw [div_lt_div_iff_of_pos_right h2]
      linarith
    have hmid := R.midline_flux_zero hab hK hsol
    have hres := R.restrict _ _ _ K u (by linarith) (by linarith) hsol hmid
    rcases hk with rfl | rfl
    · -- left half of the parent slab
      have e1 : β * ((2 * k : ℕ) : ℝ) / 2 ^ (i + 1) = β * k / 2 ^ i := by
        push_cast; ring
      have e2 : β * (((2 * k : ℕ) : ℝ) + 1) / 2 ^ (i + 1) =
          (β * k / 2 ^ i + β * (k + 1) / 2 ^ i) / 2 := by
        push_cast; ring
      rw [e1, e2]
      exact hres.1
    · -- right half of the parent slab
      have e1 : β * ((2 * k + 1 : ℕ) : ℝ) / 2 ^ (i + 1) =
          (β * k / 2 ^ i + β * (k + 1) / 2 ^ i) / 2 := by
        push_cast; ring
      have e2 : β * (((2 * k + 1 : ℕ) : ℝ) + 1) / 2 ^ (i + 1) = β * (k + 1) / 2 ^ i := by
        push_cast; ring
      rw [e1, e2]
      exact hres.2

/-- Lemma 1 (`lem:symmetry`) at level `i`, identity `eq:26` / `eq:si-symmetry-identity`:
the horizontal flux vanishes on `𝒟_i × (0,1)`. Every level-`i` point is an endpoint of a
level-`i` slab (the point `β · 2^i / 2^i = β` is the right endpoint of the last slab), and
`wall` applies to that slab. -/
theorem flux_zero_on_dyadicLevel {β K : ℝ} {u : Fields} (hβ : 0 < β) (hK : 0 < K)
    (hu : R.IsSol 0 β K u) (i : ℕ) :
    ∀ x ∈ dyadicLevel β i, ∀ y ∈ Set.Ioo (0 : ℝ) 1, R.Nx u (x, y) = 0 := by
  rintro x ⟨j, hj, rfl⟩ y hy
  rcases lt_or_eq_of_le hj with hlt | heq
  · exact (R.wall _ _ _ _ (R.isSol_dyadicSlabs hβ hK hu i j hlt) y hy).1
  · -- `j = 2^i`: the point is `β`, the right endpoint of the last slab `j' = 2^i - 1`
    obtain ⟨k, hk⟩ : ∃ k : ℕ, 2 ^ i = k + 1 :=
      ⟨2 ^ i - 1, by have := Nat.two_pow_pos i; omega⟩
    have hklt : k < 2 ^ i := by omega
    have h := (R.wall _ _ _ _ (R.isSol_dyadicSlabs hβ hK hu i k hklt) y hy).2
    have e : (k : ℝ) + 1 = (j : ℝ) := by rw [heq, hk]; norm_cast
    rwa [e] at h

/-- Lemma 1 (`lem:symmetry`) on the whole dyadic set: the horizontal flux vanishes on
`𝒟 × (0,1)`. -/
theorem flux_zero_on_dyadicSet {β K : ℝ} {u : Fields} (hβ : 0 < β) (hK : 0 < K)
    (hu : R.IsSol 0 β K u) :
    ∀ x ∈ dyadicSet β, ∀ y ∈ Set.Ioo (0 : ℝ) 1, R.Nx u (x, y) = 0 := by
  intro x hx
  obtain ⟨i, hi⟩ := Set.mem_iUnion.mp hx
  exact R.flux_zero_on_dyadicLevel hβ hK hu i x hi

/-- Lemma 1 (`lem:symmetry`), final conclusion: if the horizontal flux is continuous in
`x` on `[0, β]` (the manuscript's `N ∈ C(Ω̄)` assumption), then it vanishes on all of
`[0, β] × (0,1)`, by density of `𝒟` in `[0, β]` (SI Lemma S1, `lem:dyadic-density`). -/
theorem flux_zero {β K : ℝ} {u : Fields} (hβ : 0 < β) (hK : 0 < K) (hu : R.IsSol 0 β K u)
    (hcont : ∀ y ∈ Set.Ioo (0 : ℝ) 1, ContinuousOn (fun x => R.Nx u (x, y)) (Set.Icc 0 β)) :
    ∀ x ∈ Set.Icc 0 β, ∀ y ∈ Set.Ioo (0 : ℝ) 1, R.Nx u (x, y) = 0 := by
  intro x hx y hy
  have hEq : Set.EqOn (fun x => R.Nx u (x, y)) (fun _ => (0 : V)) (dyadicSet β) :=
    fun z hz => R.flux_zero_on_dyadicSet hβ hK hu z hz y hy
  exact hEq.of_subset_closure (hcont y hy) continuousOn_const (dyadicSet_subset_Icc hβ.le)
    (dyadicSet_dense hβ) hx

end ReflectionData

end FlowCell.Symmetry
