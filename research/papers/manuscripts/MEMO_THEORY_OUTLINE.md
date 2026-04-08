# Theoretical Development Outline — `memo-new-linearization.tex`

This outline maps the dependency structure of the key results in the
memo.  Results introduced or substantially modified in this PR are marked
with **★ NEW**.

---

## 1. Foundations (§ Problem Setup, § Mixed Finite Element Method)

- **Assumption (Constitutive data)** — boundedness, positivity,
  smoothness of permeability tensors, mobilities, capillary pressure.
- **Assumption (Mesh family)** — shape-regular simplicial family with RT
  spaces $\mathrm{RT}_{k-1}$ for fluxes, $\mathcal{X}_{k-1}$ for
  scalars, wall-constrained subspaces.

## 2. Variational Forms & Linearization (§ Iterative Solution)

- Defines the frozen Newton bilinear form $a^n(q,\hat{q})$, the
  regularized form $a_{\nu_h}^n = a^n + \nu_h^n\langle\cdot,\cdot\rangle_{\Gamma_\mathrm{out}}$,
  the mixed constraint $b(q,w)$, and the linearized subproblem.
- **Assumption (Iterate coefficient regime)** `ass:memo-coefficient-regime`
  — $h$-uniform bounds on iterate-dependent constants (coercivities,
  coupling norms). Required only by the supplementary mesh-uniform
  theorem, not by the headline certificate route.

## 3. Headline Well-Posedness (§ Iterative Solution)

### ★ Theorem (Iterate-local assembled discrete well-posedness) `thm:memo-local-discrete-wellposed`

> If the computable certificate
> $\alpha_{h,\Gamma}^{n,\mathrm{loc}} > 0$ (smallest generalized eigenvalue of
> the symmetrized $q$-block on $\ker B$), then the frozen Newton subproblem
> has a unique discrete solution with a stability bound controlled by
> $\alpha_{h,\Gamma}^{n,\mathrm{loc}}$, $C_{\nu,\Gamma}^n$, and
> $\beta_{h,\Gamma}$.

- **Depends on:**
  - Lemma (Discrete inf-sup) `lem:memo-infsup-trace` — provides $\beta_{h,\Gamma}$
  - Lemma (Continuity of regularized $q$-block) `lem:memo-a-nu-trace-cont` — provides $C_{\nu,\Gamma}^n$
  - Finite-dimensional Brezzi theorem (standard)

## 4. Mixed-Constraint Infrastructure (§ 4.2)

These lemmas feed both the headline theorem and the supplementary
mesh-uniform route.

- **Lemma (Kernel characterization)** `lem:memo-kernel-B` — concrete
  form of $Z_h = \ker(B)$.
- **Lemma (RT control)** `lem:memo-rt-control` — $H(\mathrm{div})$
  bound via local RT DOFs.
  - Depends on: **Lemma (Local RT DOFs)** `lem:app-rt-dofs` (Appendix)
- **Lemma (Discrete inf-sup in $\|\cdot\|_{Q_{h,\Gamma}}$)**
  `lem:memo-infsup-trace` — mesh-uniform $\beta_{h,\Gamma} > 0$.
  - Depends on: `lem:memo-rt-control`, Lemma (Continuity of $b$)
    `lem:app-b-cont` (Appendix)

## 5. Kernel Coercivity — Conservative Sufficient Route (§ 4.3–4.4)

These results provide an alternative pathway proving
$\alpha_{h,\Gamma}^{n,\mathrm{loc}} > 0$ via scalar margins.  On the
active flow-cell studies the margins fail; this route is therefore
recorded as a sufficient condition rather than the headline hypothesis.

- **Lemma (Continuity of $a_L^n$)** `lem:memo-aL-cont`
- **Lemma (Continuity of $a_N^n$)** `lem:memo-aN-trace-cont`
- **Lemma (Kernel reduced-norm estimate)** `lem:memo-Zh-reduced-norm`
  - Depends on: `lem:memo-kernel-B`
- **Proposition (Outlet negativity bound)** `prop:memo-outlet-negative`
  - Depends on: `lem:memo-Zh-reduced-norm`
- **Lemma (Trace-strengthened kernel estimate)** `lem:memo-Zh-trace`
  - Depends on: `lem:memo-Zh-reduced-norm`
- **Proposition (Coercivity criterion via margins)**
  `prop:memo-regularized-newton-coercive` — proves kernel coercivity
  when $\delta_G^n > 0$ and $\tilde\delta_{S,\nu}^n > 0$.
  - Depends on: `lem:memo-aL-cont`, `lem:memo-aN-trace-cont`,
    `lem:memo-Zh-trace`, `prop:memo-outlet-negative`

## 6. Supplementary Mesh-Uniform Theorem (§ Supplementary)

- **Theorem (Mesh-uniform well-posedness under iterate-coefficient
  regime)** `thm:memo-linearized-wellposed` — when the conservative
  scalar margins hold $h$-uniformly, one gets $h$-independent stability
  constants.
  - Depends on: `ass:memo-coefficient-regime`,
    `prop:memo-regularized-newton-coercive`, `lem:memo-a-nu-trace-cont`,
    `lem:memo-infsup-trace`

## 7. ★ A Priori Error Estimate (§ A Priori Error Estimate — NEW subsection)

### ★ Theorem (A priori error estimate) `thm:memo-apriori-error`

> Strang-type bound: discrete error ≤ best-approximation terms +
> regularization pollution $\nu_h^n / \alpha_{h,\Gamma}^{n,\mathrm{loc}}$.
> The estimate is conditional on a prescribed sufficiently regular exact
> pair $(q,w)$ used to define the manufactured sources; it does not by
> itself establish existence/uniqueness of an abstract continuous problem.

- **Depends on:**
  - Theorem `thm:memo-local-discrete-wellposed` (provides
    $\alpha_{h,\Gamma}^{n,\mathrm{loc}}$ coercivity on $Z_h$)
  - Lemma `lem:memo-a-nu-trace-cont` (provides continuity $C_{\nu,\Gamma}^n$)
  - Lemma `lem:memo-infsup-trace` (provides inf-sup $\beta_{h,\Gamma}$
    for the multiplier estimate)
  - Fortin interpolation operator (standard, from Brezzi theory)

### ★ Corollary (Expected convergence rates) `cor:memo-convergence-rates`

> Under $H^k$ regularity: $O(h^k) + O(\nu_h^n / \alpha_{h,\Gamma}^{n,\mathrm{loc}})$.

- **Depends on:**
  - Theorem `thm:memo-apriori-error`
  - Standard $\mathrm{RT}_{k-1}$ and $\mathcal{X}_{k-1}$ interpolation estimates

### ★ Remark (Relation to the manufactured benchmark) `rem:memo-manufactured-interpretation`

> The manufactured benchmark generates sources from the unregularized
> operator, so the consistency defect is the quantitative price of $\nu_h^n$.
> Also clarifies that the estimate is conditional on a prescribed exact pair.

### ★ Remark (Role of the trace-strengthened norm) `rem:memo-trace-norm-role`

> $\|\cdot\|_{Q_{h,\Gamma}}$ is essential for both stability (regularization
> provides outlet control) and accuracy (pollution scales with
> $\nu_h^n / \alpha_{h,\Gamma}^{n,\mathrm{loc}}$).

## 8. Algorithmic Companion Results (§ Algorithmic Companion)

Not part of the headline well-posedness or error theory; these describe
the damped Newton iteration.

- **Proposition (Local admissible backtracking)** `prop:memo-line-search`
  — geometric backtracking finds a positive admissible Armijo step.
- **Proposition (Exact full-Newton descent)** `prop:memo-full-newton-descent`
  — the Newton correction is a strict descent direction for the merit
  functional $\Psi_h$.
  - Combined with `prop:memo-line-search`, yields the admissible
    damped-Newton consequence (Remark).

## 9. Appendix (Appendix A)

- **Lemma (Local RT DOFs)** `lem:app-rt-dofs` — supports `lem:memo-rt-control`
- **Lemma (Continuity of $b$)** `lem:app-b-cont` — supports
  `lem:memo-infsup-trace`
- **Lemma (Functional $\ell \in W_h^*$)** `lem:app-ell-bound`

---

## Dependency Graph (headline chain only)

```
lem:app-rt-dofs ──► lem:memo-rt-control ──► lem:memo-infsup-trace ──┐
                                                                     │
lem:memo-a-nu-trace-cont ───────────────────────────────────────────┐│
                                                                    ││
                              ┌─ thm:memo-local-discrete-wellposed ◄┘│
                              │        (★ headline well-posedness)   │
                              │                                      │
                              ▼                                      ▼
                     thm:memo-apriori-error (★ a priori error estimate)
                              │
                              ▼
                     cor:memo-convergence-rates (★ O(h^k) + pollution floor)
```
