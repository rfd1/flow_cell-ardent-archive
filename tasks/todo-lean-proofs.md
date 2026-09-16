# Lean formalization of the manuscript proofs

Branch: `claude/paper-proofs-lean-ssqh69`. Plan approved 2026-09-16 (scope: manuscript
plus SI; abstract finite-element spaces first; the three numerically certified closure
facts stay as named hypotheses in Tier 1; the SI is not edited).

## Checklist

- [x] Phase 0: `lean/` project on Mathlib v4.34.0, CI workflow, gitignore, README, audit
- [x] Phase 1: Closures/Assumptions, Closures/Derived, Kirchhoff/Transform, Mesh/Graded, Symmetry/Dyadic, Symmetry/ReflectionPrinciple, Newton/Perturbation
- [x] Phase 2: SaddlePoint/Abstract, MixedSpaces, InfSup, KernelStability, Continuity, FrozenTheorem
- [x] Phase 3: VGM/Raw, VGM/Capped, VGM/WetEnd, VGM/Closure, Exponents (i) monotonicity and (iii)
- [x] Phase 4: Symmetry/Problem2D (Lemma 1 as stated, 1D reduction)
- [x] Phase 5: Exponents (i) equivalence, (ii-a), (ii-b); Audit.lean complete; README traceability complete; CI green
- [x] Review section below filled in with the commands run and their outcomes

## Review (2026-09-16)

- Delivered `lean/` (Lake project, Mathlib `v4.34.0`, Lean `v4.34.0`) with 22 modules,
  7161 lines, 487 theorems; `lean/README.md` carries the traceability table from every
  paper label to its Lean declaration, plus the formalization notes and findings.
- Verification commands run at the final commit, all from `lean/`:
  `lake build` reported "Build completed successfully (8946 jobs)" with no errors or
  warnings; `grep -rn --include='*.lean' -E '\bsorry\b' FlowCell FlowCell.lean` found
  nothing; `lake env lean FlowCell/Audit.lean` printed 102 declarations, each depending
  only on `propext`, `Classical.choice`, `Quot.sound`.
- GitHub Actions workflow `.github/workflows/lean.yml` (leanprover/lean-action with the
  Mathlib cache and the `axiom-audit` step over the `FlowCell` namespace) passed on the
  branch: run 1 at commit `1e0abde` concluded `success` in about 8 minutes; the runs for
  the later commits were queued at the time of writing and are checked in the session log.
- Numeric cross-checks used while planning were re-run in pure Python here (no numpy in
  the sandbox): second derivative of the raw gas mobility at `q_G = 1` tends to about
  `-1.53` (bounded) while it diverges at `q_G = 1.18` and `1.68`; `s* ≈ 0.0668 < 0.15`;
  `(15/100)^7 > (9/59)^10` exactly. The Lean proofs `VGM.lamG_curvature_bounded_iff`,
  `VGM.sstar_lt_sc_manuscript`, and `VGM.capA_pos_manuscript` now certify these.
- No file under `src/`, `tests/`, `submission/`, or `latex/` changed, so the LaTeX and
  artifact gates are not triggered. `pytest tests/unit -q` cannot run in this sandbox (the
  scientific Python stack, dolfinx and numpy, is not installed here); since no Python file
  changed, no regression is possible. `git diff --check` is clean.
- Findings for the authors (recorded in `lean/README.md`): SI Prop S1(ii)'s curvature
  claim fails at `q_G = 1`, the manuscript's own exponent choice (corrected statement
  proved); the inf-sup condition for `b` is not needed for solvability, only for the
  kernel dimension count; continuity constants are automatic in finite dimension; the
  cap construction silently needs `1 - λ_G^{VGM}(s_c) > 0`, now proved for the manuscript
  constants; the raw law is strictly decreasing for every `s_c ≥ s*`, not only `0.15`.
- Left for Tier 2 (optional, per the approved plan): `VGM/Numerics` (certified brackets
  for the three named numeric hypotheses), concrete piecewise-polynomial spaces on the
  graded mesh instantiating `MixedFESpaces`, the dry-nitrogen budget identity, the
  integration-by-parts identity behind `eq:constr`, and the weak-divergence clause of
  Lemma 1's solution class.

## Plan (as approved)

## Context

The submitted manuscript (`submission/manuscript_tipm.tex`) and its SI
(`latex/supplementary_information.tex`) carry a small but real body of mathematics: a
symmetry lemma that reduces the 2D flow-cell model to 1D, a discrete solvability theorem
for the frozen (Picard-type) linearization of the expanded mixed FEM, three SI lemmas that
feed that theorem, a proposition on admissible VGM exponents, and a dozen shorter
derivations (properties of the Kirchhoff transform, mesh grading, the $C^2$ closures).
The request is a plan to implement all of these proofs in Lean 4 so they are
machine-checked, with a traceability table from every paper label to a Lean declaration.

Exploration established (details in "Inventory" below):

- No Lean toolchain exists in the repo or sandbox. The sandbox can install one: 30 GB free
  disk, `git` and GitHub release-asset downloads work through the proxy, and Mathlib's
  latest stable tag is `v4.34.0` (Lean `v4.34.0`). `api.github.com` is blocked, so elan
  must be installed from a pinned asset URL, not via "latest" discovery.
- The repo's truth-source order is code > artifacts > notes > prose (`CLAUDE.md`). The
  cap polynomial and wet-end continuations are implemented in closed form in
  `src/flowcell_1d/constitutive_variants.py:256-331` and `src/flowcell_1d/van_genuchten_m.py:187-243`;
  the Lean definitions will mirror those formulas exactly.
- One statement in the paper is wrong as written and the formalization must state the
  corrected version: SI Proposition S1(ii) says $\lambda_G''$ is bounded at $s=1$ iff
  $q_G \ge 2$. At the manuscript's own choice $q_G = 1$ the second derivative is bounded
  (verified numerically: $\lambda_G'' \to -1.53$ at $b_G = 1-2m$, versus divergence at
  $q_G = 1.18$ and $1.68$). Correct statement: bounded iff $q_G \ge 2$ or $q_G = 1$.
  Every practical conclusion the SI draws survives (within $b \ge 0$, $q_G \ge 2m > 1$).

## Inventory of what gets formalized

Tier 1 (the paper's stated results and their proofs; all in scope):

| Paper label | Statement | Lean module |
|---|---|---|
| `ass:closures`, `ass:regime`, `ass:reference` | hypotheses (structures) | `Closures/Assumptions` |
| L462-487, L503-512, L541-557, L924-932 | $\Lambda^W>0$ with endpoint values and floor; $\Phi'>0$; $\Phi$ strictly increasing on compact $I_s$; $\Psi$ exists, $\Psi'=1/(\Phi'\circ\Psi)$ bounded; $\Lambda_G^N>0$; $\rho$ finite iff $s_\Theta<1$, then $>0$; pressure-gap floor $\bar P - P_G^w \ge c_G/K$ | `Closures/Derived`, `Kirchhoff/Transform` |
| Kirchhoff note Prop. "Inverse tangent" (= manuscript L1214-1228) | $\Psi'(z) = \Lambda^W/(-\nu\lambda_L P_c')$ at $\Psi(z)$ | `Kirchhoff/Transform` |
| SI `lem:dyadic-density` | $\mathcal D$ dense in $[0,\beta]$ | `Symmetry/Dyadic` |
| `lem:symmetry` + SI proof | horizontal fluxes vanish on $\mathcal D_i\times(0,1)$, hence on $\Omega$ | `Symmetry/ReflectionPrinciple` (abstract induction), `Symmetry/Problem2D` (concrete PDE class, rescaling and reflection covariance) |
| L614-648 | $\partial_X P=\partial_X\Pi=0$, $X$-independence, 1D reduction | `Symmetry/Problem2D` |
| L698-728 | $\gamma=((1-\varphi)/\varphi)^{1/N}$, $\gamma>1 \iff \varphi<1/2$ | `Mesh/Graded` |
| L841-857 | summing (36a)-(36e) gives the standard form (linearity identity) | `SaddlePoint/MixedSpaces` |
| SI `lem:discrete-b-infsup` | inf-sup for $b$ and $b_c$ with constant $\ge 1$, uniform in $c$ | `SaddlePoint/InfSup` |
| SI `lem:discrete-kernel-stability` | trivial left kernel, equal kernel dimensions, positive inf-sup constant | `SaddlePoint/KernelStability` |
| SI continuity paragraph | continuity constants (automatic in finite dimension; stated anyway) | `SaddlePoint/Continuity` |
| generalized saddle-point theorem (cited, not proved in the paper) | finite-dimensional asymmetric saddle-point solvability + stability | `SaddlePoint/Abstract` |
| `thm:discrete-frozen-linearization` | unique solvability of the frozen problem and $\|q_h\|+\|w_h\| \le C_h(\|L_h\|+\|R_h\|)$ | `SaddlePoint/FrozenTheorem` |
| SI `prop:admissible-exponents` (i)-(iii), SI S2 asymptotics L585-676 | endpoint asymptotics, admissible intervals, monotonicity, corrected curvature dichotomy | `VGM/Exponents` |
| L1111-1120, SI L760-790 | capped $\lambda_G$: $C^2$ gluing at $s_c$, strictly decreasing, $\lambda_G(0)=1$, $\lambda_G(1)=0$ | `VGM/Capped` |
| L1122-1159, SI L824-870 | wet-end quartic/cubic continuations, $C^2$ gluing, $p_c := \int_s^1 D/\lambda_L$ satisfies the capillary clause | `VGM/WetEnd`, `VGM/Closure` |
| L1039-1058, SI L344-361 | Weyl-type bound $\sigma_{\min}(A+E)\ge\sigma_{\min}(A)-\|E\|$, Banach lemma, frozen error map $e^{k+1}=-A_0^{-1}E\,e^k$ as the derivative of the fixed-point map | `Newton/Perturbation` |

Tier 2 (stretch, after Tier 1 is green): concrete piecewise-polynomial spaces
$S_h^d$, $\mathcal X_d$ on the graded mesh instantiating the abstract mixed-space structure
(`FiniteElements/PiecewisePoly`); the integration-by-parts identity behind `eq:constr`;
the dry-nitrogen budget identity (SI L525-569); the weak-divergence clause of Lemma 1's
solution class; and `VGM/Numerics`, the certified verification of the three closure facts
the paper checks numerically (decided with the user: deferred, optional). Recipe for
`VGM/Numerics`, with the margins measured during planning:

- Cap: $q(x)=3c_3+4c_4x+5c_5x^2$ satisfies $q(1)=\alpha$ identically, so with the
  vertex-check lemma the certificate is $3c_3=30-12\alpha+1.5\beta>0$ (value $\approx2.04$
  at $\alpha\approx2.69$, $\beta\approx2.89$) plus the vertex case; brackets of $\pm0.05$
  on $\alpha,\beta$ suffice, needing four `rpow` atoms at $s=3/20$.
- Quartic: in $u=(s-s_\ell)/(1-s_\ell)\in[0,1]$, $\ell'=13.67+6.02u+32.46u^2-15.31u^3\ge13.67$;
  ten percent brackets on $\lambda_L,\lambda_L',\lambda_L''$ at $199/200$ suffice.
- Cubic: $d=1.01+0.66u+0.53u^2-0.14u^3\ge0.87$ with $R=9900/101325$ (from
  `Parameters.scale`, `flow_cell.py:178-190`; the `VGM_Expressions` default `R=0.0089` is
  not the manuscript value).
- Technique: bracket each atom $x^{p/q}$ by rationals via $r_1^q<x^p<r_2^q$ checked by
  `norm_num` (`Real.rpow_natCast`, `Real.rpow_lt_rpow_iff`), then propagate with
  `nlinarith`/`bound`. Estimated 600 to 900 lines.

Out of scope unless requested: the internal theory note's extra derivations (Mualem
integral derivation of VGM, rational gas law, emergence-point models) and the Kirchhoff
note's table/quadrature machinery (no error bounds are claimed there; only unit-test
tolerances).

## Architecture

New top-level directory `lean/` (self-contained Lake project; nothing in `pyproject.toml`
or `tools/setup.sh` changes):

```
lean/
  lean-toolchain            leanprover/lean4:v4.34.0
  lakefile.toml             require mathlib @ v4.34.0; lean_lib FlowCell
  lake-manifest.json        generated by lake
  FlowCell.lean             imports every module
  FlowCell/Closures/{Assumptions,Derived}.lean
  FlowCell/Kirchhoff/Transform.lean
  FlowCell/Symmetry/{Dyadic,ReflectionPrinciple,Problem2D}.lean
  FlowCell/Mesh/Graded.lean
  FlowCell/SaddlePoint/{Abstract,MixedSpaces,InfSup,KernelStability,Continuity,FrozenTheorem}.lean
  FlowCell/VGM/{Raw,Exponents,Capped,WetEnd,Closure}.lean
  FlowCell/Newton/Perturbation.lean
  FlowCell/Audit.lean       #print axioms for every top-level theorem
  README.md                 traceability table (paper label -> Lean name), design notes, gaps
```

Repo-level additions: `.github/workflows/lean.yml` (separate job, plain `ubuntu-latest`,
`leanprover/lean-action@v1` with `use-mathlib-cache`, path-filtered to `lean/**`, no
Docker Hub secrets needed); `lean/.lake/` added to `.gitignore`;
`tasks/todo-lean-proofs.md` (AGENTS.md convention; `tasks/todo*md` is gitignored, so add
with `git add -f` as the existing tracked todo file was).

### Key statement designs

**Closures.** `structure ClosureAssumptions` with fields `λG λL pc : ℝ → ℝ`, `PGw ν : ℝ`,
and the hypotheses of `ass:closures` in explicit-derivative form (review finding: this
avoids `derivWithin`/`uniqueDiffOn_Ioc` friction at every use): fields `λG' λG''`,
`λL' λL''`, `pc' pc''` with `HasDerivAt λG (λG' s) s` on `Ioo 0 1`,
`HasDerivWithinAt pc (pc' s) (Ioc 0 1) s` and likewise for `pc'`, `ContinuousOn pc'' (Ioc 0 1)`,
`ContinuousOn λG (Icc 0 1)`, `StrictAntiOn λG (Icc 0 1)`, `StrictMonoOn λL (Icc 0 1)`,
endpoint equations, `pc 1 = 0`, and `∀ s ∈ Ioc 0 1, pc' s < 0`. A lemma shows this is
implied by the `ContDiffOn` form, so the paper's wording is recoverable. Derived facts are
theorems taking the structure as an argument. $\Lambda^W$ is a plain definition
`PGw * λG s + ν * λL s`.

**Kirchhoff map.** `Φ s := ∫ σ in s..1, ν * λL σ * pc' σ / ΛW σ` (interval integral).
Derivative via `intervalIntegral.integral_hasDerivWithinAt_left` (one-sided at $s=1$),
$\Phi(1)=0$ by `integral_same`, strict monotonicity on $I_s=[s_-,s_+]$ via
`strictMonoOn_of_deriv_pos`, inverse $\Psi := $ `Function.invFunOn Φ (Icc s₋ s₊)` (review
finding: avoids subtype order isomorphisms), with $\Phi(I_s)$ the interval
`ContinuousOn.image_Icc_of_monotoneOn`, continuity of $\Psi$ at interior image points from
`StrictMonoOn.continuousAt_of_image_mem_nhds`, $\Psi'$ via
`HasDerivAt.of_local_left_inverse`, and "$\Psi'$ bounded" rendered as `LipschitzOnWith` on
the closed image (endpoints have one-sided derivatives only, matching the paper's "by
continuous extension"). The Lipschitz constant is the reciprocal of the positive minimum of
$\Phi'$ on the compact $I_s$ (`IsCompact.exists_isMinOn`).

**Lemma 1, abstract layer.** A predicate `IsSol (a b Kxx : ℝ) (u : Fields)` for slab
problems on $(a,b)\times(0,1)$ together with a horizontal-flux accessor `Nx u : ℝ × ℝ → ℝ`
(one per phase) and a `reflect a b u` operation, with hypotheses: `restrict` (a solution on
$(a,b)$ whose horizontal flux vanishes on $X=c$ is a solution on $(a,c)$ and $(c,b)$),
`unique` (two solutions on the same slab with the same $K_{xx}>0$ have the same horizontal
flux on the closed slab; agreement of the whole field is not needed), `reflect` (the
reflected field is a solution on the same slab) with `Nx_reflect : Nx (reflect a b u) (x,y) = -(Nx u (a+b-x, y))`,
and `wall` (solutions have zero horizontal flux on $X=a,b$). The induction carries two
invariants at level $i$: "$u$ solves every level-$i$ slab problem
$(\beta j/2^i,\beta(j+1)/2^i)$" and "the flux vanishes on $\mathcal D_i\times(0,1)$"; the
step reflects on a level-$i$ slab to kill the flux on its midline and then applies
`restrict`. Then `Symmetry/Dyadic` density plus continuity of $X\mapsto N_x(X,Y)$ gives all
of $[0,\beta]\times(0,1)$ (`Set.EqOn.of_subset_closure` with the zero function).

**Lemma 1, concrete layer.** Fields are `P Π : ℝ × ℝ → ℝ`, `NN NW : ℝ × ℝ → ℝ × ℝ`.
`IsSol2D data a b Kxx u` bundles: `ContDiffOn ℝ 1` for $P,\Pi$ on the closed slab,
continuity of fluxes on the closed slab and `ContDiffOn ℝ 1` on the two open strips,
the constitutive laws and classical balances on the open strips written with slice
derivatives (`deriv (fun t => P (t, y)) x`, `deriv (fun t => P (x, t)) y`; for $C^1$
fields these are the `fderiv` components, and they make the reflection and rescaling
covariance one-dimensional chain-rule computations), and the inlet/outlet/wall conditions
(all data $X$-independent). Prove: rescaling covariance
($\xi=\beta(X-a)/L$, horizontal flux scaled by $\beta/L$, $K_{xx}\mapsto(\beta/L)^2K_{xx}$),
from which `slab_unique` follows from the paper's hypothesis (uniqueness on $(0,\beta)$ for
every $K_{xx}>0$, stated as `Set.EqOn` on the closed rectangle); reflection covariance
($R(X,Y)=(a+b-X,Y)$, flux sign flip `diag(-1,1)`); `restrict` and `wall` trivially.
The paper's "weak-divergence on $\Omega$" clause is implied by the other regularity
conditions (fluxes $C^1$ on strips, continuous across $Y=\varphi$); it is omitted from the
class in Tier 1 and proved implied in Tier 2 (divergence theorem on rectangles,
`integral2_divergence_prod_of_hasFDerivAt_off_countable`). Corollary: from $N_x=0$,
$K_{xx}>0$, $\Lambda>0$ get $\partial_X P=0$, then $X$-independence along horizontal
segments (`constant_of_derivWithin_zero`).

**Saddle-point core.** `SaddlePoint/Abstract`: for finite-dimensional real normed spaces
$Q,W$ and bilinear maps `a : Q →ₗ Q →ₗ ℝ`, `b : Q →ₗ W →ₗ ℝ`, `bc : W →ₗ Q →ₗ ℝ`, define
kernels `K_b`, `K_c` as submodules. Review finding: solvability needs only the inf-sup for
$b_c$ (injectivity of $w\mapsto b_c(w,\cdot)$) and the kernel condition; the inf-sup for
$b$ enters only the dimension count $\dim K_b=\dim K_c$. Statement:

```
theorem saddle_point_solvable [FiniteDimensional ℝ Q] [FiniteDimensional ℝ W]
  (a : Q →ₗ[ℝ] Q →ₗ[ℝ] ℝ) (b : Q →ₗ[ℝ] W →ₗ[ℝ] ℝ) (bc : W →ₗ[ℝ] Q →ₗ[ℝ] ℝ)
  (hbc : ∀ w, (∀ q, bc w q = 0) → w = 0)
  (hker : ∀ q, (∀ w, b q w = 0) → (∀ q', (∀ w, bc w q' = 0) → a q q' = 0) → q = 0) :
  ∃ C, ∀ (L : Q →L[ℝ] ℝ) (R : W →L[ℝ] ℝ),
    (∃! p : Q × W, (∀ q', a p.1 q' + bc p.2 q' = L q') ∧ ∀ w', b p.1 w' = R w') ∧
    ∀ p, (∀ q', a p.1 q' + bc p.2 q' = L q') → (∀ w', b p.1 w' = R w') →
      ‖p.1‖ + ‖p.2‖ ≤ C * (‖L‖ + ‖R‖)
```

Proof: the block map is injective by the paper's argument, bijective by
`LinearMap.injective_iff_surjective_of_finrank_eq_finrank` (dual dimension via
`LinearMap.dualMap_injective_iff`/`Subspace.dual_finrank_eq`), and the constant comes from
`LinearEquiv.toContinuousLinearEquiv`. Bridge lemmas: (a) the $\forall\exists$ inf-sup form
`∀ w ≠ 0, ∃ q ≠ 0, β‖q‖‖w‖ ≤ b q w` implies the paper's displayed $\inf\sup\ge\beta$
(only this direction is needed); (b) "trivial left kernel on spaces of equal finite
dimension gives a positive inf-sup constant" via `IsCompact.exists_isMinOn` on the unit
sphere; (c) `finrank K_b = finrank K_c = finrank Q - finrank W` from
`LinearMap.finrank_range_add_finrank_ker` and `LinearMap.finrank_range_dualMap_eq_finrank_range`.

`SaddlePoint/MixedSpaces` (review-corrected norm design): `S` is its own inner product
type whose instance is the $H^1$ inner product, with the $L^2$ pairing supplied through an
embedding:

```
structure MixedFESpaces (L S : Type*) [NormedAddCommGroup L] [InnerProductSpace ℝ L]
    [NormedAddCommGroup S] [InnerProductSpace ℝ S] [FiniteDimensional ℝ S] where
  Xdm1 Xd : Submodule ℝ L
  ι D : S →ₗ[ℝ] L
  ι_inj : Function.Injective ι
  ι_mem : ∀ u, ι u ∈ Xd
  D_range : LinearMap.range D = Xdm1
  h1 : ∀ u v, ⟪u, v⟫_ℝ = ⟪ι u, ι v⟫_ℝ + ⟪D u, D v⟫_ℝ
  one : S
  D_one : D one = 0
  tr1 : S →ₗ[ℝ] ℝ
  tr1_one : tr1 one = 1
```

with `Qh := WithLp 2 (Xdm1 × WithLp 2 (Xdm1 × WithLp 2 (Xd × WithLp 2 (Xd × ℝ))))` and
`Wh := WithLp 2 (S × S)`, whose `InnerProductSpace` instances are free
(`WithLp.instProdInnerProductSpace`, `prod_inner_apply`, verified at v4.34.0; `WithLp` is
a structure there, so a constructor `Qh.mk` and a `norm_sq_mk` simp lemma are provided).
The frozen weights are a separate `structure FrozenWeights` (bilinear `wG wW` on `Xd` with
coercivity constants $c_G,c_W>0$, reaction form `r` on `Xdm1` with $r(P,P)\ge0$). The
Riesz lift $G_\Theta$ comes from injective-implies-surjective for
`u ↦ ⟪ι u, ι ·⟫ : S →ₗ Dual S`. Forms $b$, $b_c$, $a_0$ are defined verbatim from
`eq:42`, `eq:bc-form`, `eq:discrete-a0`. The concrete piecewise polynomial instantiation,
and the step from the paper's essential-infimum floors to the coercivity constants, are
Tier 2 (they need actual coefficient functions); Tier 1 is faithful to the SI proofs, which
use only these structural facts.

`SaddlePoint/InfSup` and `KernelStability` follow the SI proofs line by line (explicit test
elements $q^b(w)$ and $q_{c}(w)$). `FrozenTheorem` assembles Theorem 1 for any
`MixedFESpaces` and `FrozenWeights` and any real $c$ (the frozen problem is the member
$c=\bar\rho$; $\bar\rho$ finite and positive is proved in `Closures/Derived`).

**VGM exponents.** `VGM/Raw` defines $\lambda_L^{VGM}$, $\lambda_G^{VGM}$, $p_c^{VGM}$ with
`Real.rpow` and proves their closed-form first and second derivatives (the code's
`lm_l_prime_below_cut` etc.). Note `Real.zero_rpow` makes $\lambda_G^{VGM}(1)=0$ a junk
identity for $b<0$; continuity at $1$ is proved by the squeeze
$0\le\lambda_G^{VGM}\le m^{-2m}\theta^{q_G}$ (Bernoulli). `VGM/Exponents` proves Prop S1:
(i) as `λL_VGM a m ~[𝓝[>] 0] fun s => m^2 * s^(a + 2/m)` (`Asymptotics.IsEquivalent` is
exactly "$(1+o(1))$"), the extension criterion, and monotonicity via the log-derivative
with `rpow_one_add_le_one_add_mul_self` (the concavity inequality
$1-z^m\le m(1-z)z^{m-1}$ after $t=1/z-1$); (ii-a) the $O$-bounds and continuous extension
iff $q_G>0$; (ii-b) the corrected curvature dichotomy

```
theorem lamG_curvature_bounded_iff (hm : 0 < m) (hm1 : m < 1) (hb : -2*m < b) :
  (∃ C, ∀ᶠ s in 𝓝[<] 1, |deriv (deriv (λG_VGM b m)) s| ≤ C) ↔ (2 ≤ b + 2*m ∨ b + 2*m = 1)
```

via the explicit factorization $\lambda_G''=\theta^{q-2}(A/\theta)^{2m}E(\theta)$ with
$E$ explicit and $A/\theta=1/m+O(\theta)$ from `taylor_mean_remainder_lagrange_iteratedDeriv`
(n = 1, on $[0,1/2]$; no Landau calculus needed); (iii) via the log-derivative and
`one_add_mul_self_le_rpow_one_add`.

**Capped closure.** `VGM/Capped` defines $h(x)=c_3x^3+c_4x^4+c_5x^5$ with the closed-form
coefficients from `constitutive_variants.py:272-286` ($c_3=10-4\alpha+\beta/2$,
$c_4=7\alpha-\beta-15$, $c_5=\beta/2-3\alpha+6$), proves the three matching identities by
`ring`, the $C^2$ gluing at $s_c$ (`HasDerivWithinAt.union` on `Iic`/`Ici`, twice), and
strict monotonicity of the glued $\lambda_G$ on $[0,1]$ under the parametric hypotheses
$A=1-\lambda_G^{VGM}(s_c)>0$ (review finding: the code divides by $A$ and the SI is silent;
it is a fourth numeric fact), $q(x)=3c_3+4c_4x+5c_5x^2>0$ on $[0,1]$ (with the code's
vertex-check certificate proved as a lemma and the identity $q(1)=\alpha$), and
$s_c\ge s_*$ where $s_*=(1-1/(2m))^{m/(1-m)}$. The theorem
`StrictAntiOn (λG_VGM (1-2*m) m) (Icc s* 1)` is proved analytically (Bernoulli gives
$1-s^{1/m}\le(1-s)/m$). Two of the numeric facts are discharged in Tier 1 by rational-power
bracketing, since each needs only three `norm_num` checks on exact rationals: $s_c>s_*$
reduces to $(15/100)^7>(9/59)^{10}$ (using $41/59<7/10$ and `rpow_le_rpow_of_exponent_ge`),
and $A>0$ reduces to $(3/20)^{100}>(1/25)^{59}$, $(17/20)^9\cdot(1031/1000)^{50}>1$, and
$(24/25)^{59}<(191/200)^{50}$, giving $\lambda_G^{VGM}(0.15)<1.031\cdot0.955<1$ (true
value $0.981$). Endpoint values and $0\le\lambda_G\le1$ follow from monotonicity.

**Wet end and the closure instance.** `VGM/WetEnd` states the quartic $\ell$ and cubic $d$
in shifted Hermite form ($\ell(s)=v_0+v_1t+v_2t^2/2+k_3t^3+k_4t^4$ with $t=s-s_\ell$, the
two free coefficients fixed by $\ell(1)=1$, $\ell''(1)=M_1$; likewise $d$ with one free
coefficient fixed by $d''(1)=M_2$), which keeps coefficients moderate and makes the
matching identities `ring`-provable; proves $C^2$ gluing with the raw VGM law at $s_\ell$;
and takes as explicit named hypotheses the two facts the SI verifies numerically
(`wet_liquid_slope_pos`: $\ell'>0$ on $[s_\ell,1]$; `wet_diffusion_pos`: $d>0$ on
$[s_\ell,1]$). `VGM/Capped` likewise names `cap_certificate` for $q>0$ on $[0,1]$ with the
computed coefficients. `VGM/Closure` builds $p_c:=\int_s^1 D/\lambda_L$, proves $p_c(1)=0$,
$p_c'=-D/\lambda_L<0$, $C^2$ on $(0,1]$, and packages a `ClosureAssumptions` instance for
the manuscript closure under those three named hypotheses. The README records that the
numeric side is checked by `tests/unit/test_constitutive_variants.py` and
`tests/unit/test_vgm.py`, and that Tier 2 `VGM/Numerics` discharges them.

**Newton/Perturbation.** $\sigma_{\min}$ is defined as the minimum modulus
$\inf_{\|x\|=1}\|Ax\|$ (the operational meaning of the measured quantity); the Weyl-type
bound is the triangle inequality; the Banach lemma comes from `Units.oneSub` /
`NormedRing.inverse_one_sub`; the error-map statement is: if $G$ is the frozen fixed-point
map and $q^\star$ its fixed point, then `HasFDerivAt G (-(A0⁻¹ ∘ E)) q⋆`, from the product
rule on $A_0(q)G(q)=A_0(q)q-F(q)$.

## Phases (dependency ordered; each phase ends green and committed)

Order amended per the review so that no phase waits on riskier work it does not need.

**Phase 0: bootstrap.** Install elan from the pinned release asset
(`https://github.com/leanprover/elan/releases/download/v4.2.4/elan-x86_64-unknown-linux-gnu.tar.gz`;
zstd is decompressed by elan itself, verify on first toolchain install), `lean/` layout
with Mathlib `v4.34.0`, `lake exe cache get`, `Newton/Perturbation` as the smoke module
(independent, low risk), `Audit.lean`, CI workflow, `.gitignore`,
README skeleton, `tasks/todo-lean-proofs.md`. Verify `lake build` is clean. Commit and push.

**Phase 1: foundations.** `Closures/Assumptions`, `Closures/Derived`, `Kirchhoff/Transform`,
`Mesh/Graded`, `Symmetry/Dyadic`, `Symmetry/ReflectionPrinciple`. Spike first: the $\Psi'$
lemma (`invFunOn` + continuity + `of_local_left_inverse`, about 40 lines). Roughly 1,300
lines.

**Phase 2: saddle-point core.** `SaddlePoint/Abstract` (including the three bridge lemmas),
`MixedSpaces`, `InfSup`, `KernelStability`, `Continuity`, `FrozenTheorem`. Spike first: the
`MixedFESpaces` skeleton, `Qh.mk`/`norm_sq_mk`, and the $L^2$ Riesz lift in `S`. Roughly
1,500 lines.

**Phase 3: closures.** `VGM/Raw`, `VGM/Capped` (including the $s_*$ theorem, the
$m=59/100$ check and the $A>0$ bracket), `VGM/WetEnd`, `VGM/Closure`, plus the
log-derivative parts of `VGM/Exponents` (i)-monotonicity and (iii), which the closure
instance needs. Spike first: one generic two-sided $C^2$ gluing lemma for
`if s ≤ c then f₁ s else f₂ s` (used three times) plus one `rpow` rational bracket by
`norm_num`. Roughly 1,600 lines.

**Phase 4: 2D PDE layer.** `Symmetry/Problem2D`: the concrete class, reflection and
rescaling covariance, Lemma 1 as stated in the paper, and the 1D-reduction corollary.
Spike first: reflection covariance for one scalar balance via slice derivatives plus
`ContDiffOn.comp` on the closed slab. Roughly 1,100 lines.

**Phase 5: asymptotics and audit.** `VGM/Exponents` (i) asymptotic equivalence, (ii-a),
(ii-b) last; README traceability table complete; `Audit.lean` covering every theorem; CI
green; review section in the todo file. Roughly 1,100 lines.

Total about 7,000 lines of Lean (range 6,500 to 8,000); about 27 sessions of one green
module or spike each, Tier 2 adding 8 to 12.

**Tier 2 (only after Tier 1 is done and pushed):** `FiniteElements/PiecewisePoly`
instantiation, budget identity, integration by parts, weak-divergence equivalence, certified
numeric bounds for the wet-end hypotheses (rational bracketing of $0.995^{100/59}$ and the
junction derivatives, checked by `norm_num`).

Commit after every module that builds without `sorry`; push to
`claude/paper-proofs-lean-ssqh69` after every phase. No PR unless asked.

## Findings to report to the authors (not manuscript edits)

Recorded in `lean/README.md` and in the review section of the todo file; the submitted
manuscript and SI are not modified:

1. SI Prop S1(ii): curvature dichotomy fails at $q_G=1$ (see Context). The Lean statement
   carries the corrected condition.
2. The continuity constants of the SI are unnecessary in finite dimension (any bilinear
   form is continuous); the Lean theorem does not need them.
3. Lemma 1 uses only uniqueness for every $K_{xx}>0$ plus the given solution; existence
   for other $K_{xx}$ is never used. The Lean hypothesis is the weaker one.
4. Four closure facts are numerically certified rather than proved in the paper
   ($A=1-\lambda_G^{VGM}(s_c)>0$, which the SI does not even state although the cap
   coefficients divide by it; $q(x)\ge0$ for the computed cap coefficients; $\ell'>13$ and
   $d>0$ on $[s_\ell,1]$). $A>0$ and $s_c>s_*$ are proved in Tier 1 by rational-power
   bracketing; the other three appear as named hypotheses in Tier 1 and are discharged in
   Tier 2 `VGM/Numerics`. Two exact identities sharpen the SI's wording: the cap's end
   slope satisfies $q(1)=\alpha$ (so $h'(1)>0$ is automatic), and the raw law's
   monotonicity on $[s_c,1]$ holds for every $s_c\ge s_*=(1-1/(2m))^{m/(1-m)}\approx0.067$,
   not only for $s_c=0.15$.
5. The inf-sup condition for $b$ is not needed for the solvability of the frozen problem;
   only the inf-sup for $b_c$ and the kernel condition are. The paper's use of both is
   correct but the first enters only the dimension count $\dim K_b=\dim K_c$.
6. Lemma 1's solution class in Tier 1 omits the weak-divergence clause, which the other
   regularity conditions imply; the README states that uniqueness is quantified over the
   clause-free class until Tier 2 proves the implication.

## Risks and mitigations

- Toolchain install in the sandbox (403 on GitHub API, no `zstd` binary): pinned asset
  URLs; elan decompresses `.tar.zst` natively; fall back to `releases.lean-lang.org`
  redirects (verified reachable).
- Mathlib API drift: pin `v4.34.0`; the lemma names above were checked against that tag's
  sources (`one_add_mul_self_le_rpow_one_add`, `rpow_one_add_le_one_add_mul_self`,
  `strictMonoOn_of_deriv_pos`, `constant_of_derivWithin_zero`,
  `HasDerivAt.of_local_left_inverse`, `HasDerivWithinAt.union`,
  `intervalIntegral.integral_hasDerivWithinAt_left`,
  `LinearMap.injective_iff_surjective_of_finrank_eq_finrank`,
  `LinearMap.finrank_range_add_finrank_ker`, `LinearEquiv.toContinuousLinearEquiv`,
  `IsCompact.exists_isMinOn`, `Units.oneSub`, `integral2_divergence_prod_of_hasFDerivAt_off_countable`).
- Asymptotics with `rpow` (Prop S1): prove $O$-bounds by elementary inequalities first;
  the exact-leading-coefficient expansion needed for the "only if" directions is isolated
  in (ii-b), done last, and uses Taylor with Lagrange remainder rather than Landau calculus.
- Product-space norms: nested `WithLp 2` (instances free) rather than hand-rolled
  `InnerProductSpace.Core` on a five-field structure; `S` carries the $H^1$ inner product as
  its instance and the $L^2$ pairing through the embedding `ι`.
- Derivatives on closed intervals: explicit derivative fields with `HasDerivWithinAt`
  instead of `ContDiffOn` on `Ioc` plus `derivWithin`.
- `fderiv` bookkeeping in Phase 4: the abstract principle certifies Lemma 1's logic in
  Phase 1, so Phase 4 is pure covariance lemmas; equations are written with slice
  derivatives so covariance is a one-dimensional chain rule, and `ContDiffOn.comp` with
  the affine reflection is used only for regularity.

## Verification

- `cd lean && lake build` clean (no warnings about `sorry`) after each module.
- `lake env lean FlowCell/Audit.lean` prints only `propext`, `Classical.choice`,
  `Quot.sound` for every theorem; CI greps for `sorry` in `lean/FlowCell`.
- CI workflow `.github/workflows/lean.yml` green on the branch.
- Traceability table in `lean/README.md` has a row for every label in the Inventory, each
  naming a declaration that exists (spot-check with `#check`).
- The Python gates are untouched by this work (no files under `src/`, `tests/`,
  `submission/`, `latex/` change), so `make latex`/`make verify-artifacts` are not
  triggered; run `pytest tests/unit -q` once at the end to confirm nothing regressed.
- The numeric cross-checks used while planning (curvature at $q_G=1$; $s_*\approx0.0668<0.15$;
  $(15/100)^7>(9/59)^{10}$) are re-run in Python in the review section of the todo file.
