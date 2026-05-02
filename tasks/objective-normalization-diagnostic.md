# Objective normalization diagnostic (`err_gas` / `err_water`)

Read-only diagnostic following up on `tasks/gas-weight-10-refit.md`. The
hypothesis under test: that `err_gas` is normalized by something which
scales with the *simulated* gas flow, so a model that over-predicts gas
flow gets a larger denominator and thus a deceptively small dimensionless
residual.

**Verdict (one paragraph, see §6 for full discussion).** The hypothesis
is **refuted**. The denominator in both `fit_legacy_1d_results.py` and
`evaluate_three_norms.py` is `Π = π · Π_scale · p_f · ℓ_x · ℓ_y`, which
depends only on a fitted parameter (`pi_scale`) and fixed physical
constants — *not* on the simulated outflow `solver.Ug_out`. The code
matches manuscript eq. 60/eq. 81 (`label{eq:81}`, line 2098–2103 of
`flow-cell-1D.tex`) verbatim. The two scripts agree on the formula. The
reported `err_gas` values reproduce to four significant figures from the
dimensional flow rates (§3). The synthetic 2× scaling test (§4) shows
`err_gas` grows substantially when the simulated flux is doubled
(3.4× for VGM-w10 exp 1; 1326× for Corey-w10 exp 1 because Corey’s fit
is already near-perfect). The objective is **not** rewarding gas
mis-prediction in either direction. The actual reason VGM-w10’s 70–94 %
dimensional gas over-prediction maps to `err_gas ≈ 0.034` is that
**both numerator and denominator are scaled by the same fitted Π**, and
VGM’s optimum sits at Π ≈ 1.7× Corey’s — so the entire dimensionless
gas axis is 1.7× more compressed for VGM. The 0.0229 dimensionless miss
on exp 1 *is* the 70 % over-prediction faithfully encoded
(`0.0229 / 0.0330 = 0.69`).

---

## 1. Where the residual is computed

### 1a. `fit_legacy_1d_results.py`

[research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py:177-183](research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py#L177-L183):

```python
pi = params.pi * pi_scale
characteristic_flux = pi * params.p_f * params.l_x * params.l_y
u_water_dimensionless = u_w / characteristic_flux
u_gas_dimensionless = u_g / characteristic_flux
solver.compute_dimensionless_outlet_velocities(ug, ul)
err_gas_values.append(abs(u_gas_dimensionless - solver.Ug_out))
err_water_values.append(abs(u_water_dimensionless - solver.Ul_out))
```

with `params.pi = GPU_to_SI(131.3)` (a fixed constant) at
[src/flowcell/flow_cell.py:105](src/flowcell/flow_cell.py#L105) and
`pi_scale = x[1]` (the second optimization variable) at
[research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py:132](research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py#L132).

### 1b. `evaluate_three_norms.py`

[research/experiments/compare_to_flow_cell/evaluate_three_norms.py:75-99](research/experiments/compare_to_flow_cell/evaluate_three_norms.py#L75-L99):

```python
params = Parameters(p_f__psig=p_fin, p_w__psig=float(entry["Pw_psig_avg"]))
params.scale()
params.K_yy *= float(fit["k_yy_scale"])
pi = params.pi * float(fit["pi_scale"])
characteristic_flux = pi * params.p_f * params.l_x * params.l_y
...
solver.compute_dimensionless_outlet_velocities(ug, ul)
u_g_dim = entry["Vgas_mol_per_s"] / characteristic_flux
u_l_dim = entry["Vwater_mol_per_min"] / characteristic_flux
err_gas.append(abs(u_g_dim - solver.Ug_out))
err_water.append(abs(u_l_dim - solver.Ul_out))
```

The two scripts compute residuals **identically**. There is no second
formulation lurking in `evaluate_three_norms.py`; if the fit script has a
bug the cross-tabulation reproduces it.

### 1c. Simulator-side dimensionless outflow

[src/flowcell/flow_cell.py:1654-1660](src/flowcell/flow_cell.py#L1654-L1660):

```python
def compute_dimensionless_outlet_velocities(self, Ug, Ul):
    self.Ug_out = assemble_scalar(form(
        (self.P_atm/(self.P_atm - self.P_gw))*Ug*self.dGt
    ))
    self.Ul_out = assemble_scalar(form(
        (Ul - self.P_gw/(self.P_atm - self.P_gw)*Ug)*self.dGt
    ))
```

`solver.Ug_out` is the **dimensionless** simulated outflow integrated
over the outlet boundary. It does not appear in the denominator of the
residual.

### 1d. Manuscript eq. 60/81

[research/papers/manuscripts/flow-cell-1D.tex:2076-2102](research/papers/manuscripts/flow-cell-1D.tex#L2076-L2102):

> To convert the outlet flowrates measured experimentally in units of
> mol/s, $\widetilde{Q}_\alpha$ for each phase $\alpha=\text{L, g}$, to
> dimensionless units, they must be divided by
> $\Pi\coloneqq \pi p_\mathrm{F}\ell_\text{x}\ell_\text{y}$ […]
>
> $$
> \min_{K, \Pi} \left\{
>   \max_i \left| \frac{\widetilde{Q}_L(i)}{\Pi} - Q_L^{mod}(K, i)\right|
>   + 10 \max_i \left| \frac{\widetilde{Q}_g(i)}{\Pi} - Q_g^{mod}(K, i)\right|
> \right\}.
> $$

Manuscript symbol mapping to the code:

| manuscript | code |
| --- | --- |
| $\Pi$ | `pi * pi_scale * params.p_f * params.l_x * params.l_y` |
| $\widetilde{Q}_g(i)$ | `u_g` (averaged over 3 replicates of experiment $i$) |
| $\widetilde{Q}_L(i)$ | `u_w` |
| $Q_g^{mod}(K, i)$ | `solver.Ug_out` |
| $Q_L^{mod}(K, i)$ | `solver.Ul_out` |
| $K$ | `params.K_yy` (after `*= k_yy_scale`) |

The code's `pi_scale` is the optimization variable that parameterizes
the dimensional $\Pi$; multiplying by `params.p_f * l_x * l_y` produces
the same $\Pi$ defined in the manuscript text. **Code matches manuscript
eq. 60.**

## 2. Mathematical residual formulas

Let $C_2 \coloneqq \pi_0 \cdot p_f \cdot \ell_x \cdot \ell_y$ (fixed
constants for a given experiment row, where $\pi_0$ = `GPU_to_SI(131.3)`
≈ $4.399\times10^{-8}$ mol/(Pa·m²·s)). With $S \coloneqq$ `pi_scale`, the
characteristic flux is $\Pi = S \cdot C_2$.

Both scripts compute, for each experiment $i$:

$$
\mathrm{err\_gas}_i =
\left|\frac{\widetilde{Q}_g(i)}{S\, C_2} - U^g_\mathrm{out}(K, i)\right|,
\qquad
\mathrm{err\_water}_i =
\left|\frac{\widetilde{Q}_L(i)}{S\, C_2} - U^\ell_\mathrm{out}(K, i)\right|.
$$

- **Numerator content:** the dimensional experimental outflow
  $\widetilde{Q}_\alpha(i)$ minus the simulated dimensionless outflow
  $U^\alpha_\mathrm{out}(K,i) \cdot \Pi$ (after multiplying through by
  $\Pi$).
- **Denominator content:** $\Pi = S \cdot C_2$. **Depends on:**
  the *fitted* $\pi$-scale $S$ and fixed geometry/permeance constants
  $C_2$. **Does not depend on:** $\widetilde{Q}_\alpha(i)$ (experimental
  measurement) or $U^\alpha_\mathrm{out}(K,i)$ (simulated output).

The denominator is identical for the gas and water residuals of a given
experiment; both terms get the same dimensional rescaling.

A subtlety worth surfacing (does **not** change the verdict). The
optimizer's `pi_scale` enters only via the rescaling of experimental
data inside the residual; `params.K_yy *= k_yy_scale` is the only
parameter passed to the solver
([fit_legacy_1d_results.py:153](research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py#L153)),
so `solver.Ug_out` does *not* depend on `pi_scale`. The dimensional
reconstruction in `w10_per_experiment.py:69` and elsewhere multiplies
`solver.Ug_out` by `characteristic_flux`, so the *dimensional* simulated
flux does scale linearly with `pi_scale`. This is internally consistent:
the simulator's dimensionless $K$ was defined against a reference flux
$\Pi$, and the optimizer is choosing what $\Pi$ to call physical.

## 3. Numerical verification by hand

Constants from the dataset (sept3.csv has $p_\mathrm{fin}=147$ psig):

- $\pi_0 = 131.3 \cdot 3.35\!\times\!10^{-10} = 4.39855\!\times\!10^{-8}$ mol/(Pa·m²·s)
- $p_f = (147 + 14.696)\cdot 10^5 / 14.5038 = 1.11485\!\times\!10^6$ Pa
- $\ell_x = 3 \cdot 0.0254 = 0.0762$ m, $\ell_y = 30 \cdot 0.0254 = 0.762$ m
- $C_2 = \pi_0 \cdot p_f \cdot \ell_x \cdot \ell_y = 2.84736\!\times\!10^{-3}$ mol/s

### 3a. Corey-w10, experiment 1

$S = 0.7659014717698450$, so $\Pi = 0.7659 \cdot C_2 = 2.18077\!\times\!10^{-3}$ mol/s.

- $\widetilde{Q}_g/\Pi = 1.21815\!\times\!10^{-4} / 2.18077\!\times\!10^{-3} = 0.05586$
- $Q_g^\mathrm{mod}/\Pi = 1.21907\!\times\!10^{-4} / 2.18077\!\times\!10^{-3} = 0.05590$
- $\mathrm{err\_gas}_1 = |0.05586 - 0.05590| = 4.22\!\times\!10^{-5}$

Reported value in `tasks/gas-weight-10-refit.md` §2 table:
$4.25\!\times\!10^{-5}$. Match to ~1 % (table values rounded to 6 s.f.
on the dimensional flows).

### 3b. VGM-w10, experiment 1

$S = 1.2953173301790355$, so $\Pi = 1.2953 \cdot C_2 = 3.68819\!\times\!10^{-3}$ mol/s.

- $\widetilde{Q}_g/\Pi = 1.21815\!\times\!10^{-4} / 3.68819\!\times\!10^{-3} = 0.03303$
- $Q_g^\mathrm{mod}/\Pi = 2.06301\!\times\!10^{-4} / 3.68819\!\times\!10^{-3} = 0.05594$
- $\mathrm{err\_gas}_1 = |0.03303 - 0.05594| = 0.02291$

Reported value: $2.29\!\times\!10^{-2}$. **Exact match to 4 s.f.**

The arithmetic confirms: `err_gas` is computed by dividing each
dimensional flow rate (experimental and simulated) by the *same*
characteristic flux. The denominator does not depend on the simulated
output. The 0.0229 residual is exactly the dimensional miss
$8.45\!\times\!10^{-5}$ mol/s normalized by the fitted $\Pi$
$= 3.69\!\times\!10^{-3}$ mol/s.

## 4. Synthetic scaling test

Take each experiment-1 fit's $(K^*, \Pi^*)$ and the experimental
data; compute `err_gas` under the code's formula with the
real `solver.Ug_out`, then artificially multiply *only* the simulator
output by 2× and recompute (no reoptimization, no other changes):

| fit       | $\widetilde{Q}_g/\Pi$ | $Q_g^\mathrm{mod}/\Pi$ | err_gas (orig) | err_gas (2×) | ratio |
| --------- | -----: | -----: | -----: | -----: | -----: |
| Corey-w10 | 0.05586 | 0.05590 | $4.22\!\times\!10^{-5}$ | $5.59\!\times\!10^{-2}$ | **1326×** |
| VGM-w10   | 0.03303 | 0.05594 | $2.29\!\times\!10^{-2}$ | $7.88\!\times\!10^{-2}$ | **3.44×** |

For comparison, the 0.5× test on VGM-w10 exp 1: err_gas = $5.06\!\times\!10^{-3}$
(0.22× original) — `err_gas` *shrinks* when the simulated flux is
halved, because halving brings $Q_g^\mathrm{mod}/\Pi = 0.0280$ closer to
$\widetilde{Q}_g/\Pi = 0.0330$.

The Corey ratio is huge (1326×) only because Corey’s gas residual at the
optimum is near machine-zero; doubling a simulated flux that *was*
matching the data necessarily produces an error roughly equal to that
flux itself. The VGM ratio (3.4×) is the more informative number: the
absolute miss grows from $|0.0330 - 0.0559| = 0.0229$ to
$|0.0330 - 0.1118| = 0.0788$, i.e., roughly $0.5 \cdot Q_g^\mathrm{mod}$
plus the original miss.

What the 2× test would show **if the hypothesis were correct** (err_gas
divided by the simulated flux, e.g. denominator $= Q_g^\mathrm{mod}$):
err_gas would be roughly preserved or grow much less than 2×. We see
no such signal in either fit. The residual *is* sensitive to absolute
mis-prediction in dimensionless space, exactly as the formula says.

## 5. Stop-and-surface checklist

The task lists four conditions that should halt the diagnostic and
flag a bug. None hold:

- ❌ **Code disagrees with manuscript eq. 60.** Code matches eq. 60/81
  symbol-for-symbol (§1d).
- ❌ **Denominator depends on simulated output.** Denominator is
  $\Pi = S \cdot \pi_0 \cdot p_f \cdot \ell_x \cdot \ell_y$ — fitted
  $\pi$-scale and fixed constants only (§2).
- ❌ **2× sim-flux preserves err_gas.** Doubling `solver.Ug_out`
  multiplies err_gas by 3.44× for VGM-w10 exp 1 and 1326× for the
  near-perfect Corey-w10 fit (§4).
- ❌ **The two scripts use different formulas.** They are
  byte-for-byte equivalent on the residual computation (§1a,
  §1b).

No bug is surfaced. The objective is well-defined and matches the
manuscript.

## 6. Why the dimensionless residual *looks* small relative to a 70 %
dimensional miss

The puzzle the task starts with is genuine and worth answering directly:
how can VGM be 70–94 % over the experimental gas flux yet report
`err_gas ≈ 0.034`?

The answer is that the dimensionless residual is **not** a relative
error; it is the absolute miss in a dimensionless system whose own
scale shrinks as $\Pi$ grows. For VGM-w10 the optimizer chose
$\Pi^*_\mathrm{VGM} \approx 1.7\,\Pi^*_\mathrm{Corey}$, so the entire
gas axis is 1.7× more compressed under VGM:

|  | Corey-w10 | VGM-w10 |
| --- | -----: | -----: |
| $\widetilde{Q}_g(1)/\Pi$ (dimensionless experimental) | 0.0559 | 0.0330 |
| $Q_g^\mathrm{mod}(1)/\Pi$ (dimensionless simulated) | 0.0559 | 0.0559 |
| err_gas | $4.2\!\times\!10^{-5}$ | $2.29\!\times\!10^{-2}$ |
| err_gas / $\widetilde{Q}_g/\Pi$ (relative miss) | $\sim 0\,\%$ | **69 %** |

The 0.0229 residual is *exactly* the 69 % dimensional over-prediction;
it just looks small in absolute units because $\widetilde{Q}_g/\Pi$ is
itself only 0.033. The 10× weighting in eq. 60 is intended to
compensate, but at $\Pi^*_\mathrm{VGM}$ the gas axis is small enough
that even $10 \cdot 0.0345 = 0.345$ is comparable to but does not
dominate the much larger water residual ($\approx 0.55$). That is the
real reason VGM-w10’s objective ends up only 1.4 % worse than
Corey-w10’s despite the visually obvious gas mis-prediction in
Figure 10.

If the manuscript intends the dimensionless objective to track relative
gas-flux errors uniformly across competing fits, the fact that $\Pi$ is
itself a fitted parameter means **the gas-axis scale is fit-dependent**.
A model that fits poorly on gas can partially absorb that miss by
choosing a larger $\Pi$ (which compresses the dimensionless gas axis,
shrinking absolute residuals while keeping relative residuals
unchanged). That is a legitimate critique of the eq. 60 formulation,
but it is a *modeling-choice* concern, not a coding bug. It is also why
re-fitting both models under $w=10$ did not move VGM’s optimum (per
`tasks/gas-weight-10-refit.md` §1): increasing the gas-residual weight
did not pull $\Pi^*_\mathrm{VGM}$ down because along the
(K, $\Pi$) valley a smaller $\Pi$ would *grow* the dimensionless
residuals faster than the 10× weight could compensate via the K
direction.

## 7. Summary

- The denominator of `err_gas` and `err_water` is
  $\Pi = $ `pi_scale` $\cdot \pi_0 \cdot p_f \cdot \ell_x \cdot \ell_y$,
  a function of a fitted parameter and fixed constants. It does **not**
  depend on the simulated outflow.
- Both scripts (`fit_legacy_1d_results.py` and `evaluate_three_norms.py`)
  use this formula identically and match manuscript eq. 60/eq. 81.
- The numbers in `tasks/gas-weight-10-refit.md` §2 reproduce to four
  significant figures from the dimensional flows under this formula.
- A synthetic 2× scaling of `solver.Ug_out` increases `err_gas`
  substantially in both fits, refuting the symmetric-mis-prediction
  hypothesis.
- The reason a 70 % dimensional gas miss maps to `err_gas ≈ 0.034` is
  that VGM-w10’s fitted $\Pi$ is 1.7× Corey’s, compressing the
  dimensionless gas axis. The 0.034 residual *is* the 70 % relative
  miss, faithfully encoded.
- The objective is **not** rewarding gas mis-prediction in either
  direction. There is no bug. The divergence between the visual
  Figure-10 disagreement and the close objective values is a
  consequence of the eq. 60 formulation putting the fitted $\Pi$ in
  both numerator and denominator of the gas residual — a
  formulation-design observation, not a code defect.
