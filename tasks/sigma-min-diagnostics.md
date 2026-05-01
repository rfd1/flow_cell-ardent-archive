# Sigma-Min Diagnostics

Source CSV: `artifacts/simulations/flow-cell-1d/sigma-min-summary-flowcell-phi=0.10-N=8-label=sigmaA.csv`  
Scaling figure: `artifacts/simulations/flow-cell-1d/sigma-min-scaling-vs-h.png`

## 1. Log-Log Scaling Of $\sigma_{\min}^\star$

The fitted model is $\log_2 \sigma_{\min}^\star = b_d + m_d r$. Since the mesh spacing halves with refinement, the corresponding empirical power in $h$ is reported as $p_d=-m_d$.

| $d$ | fit range $r$ | intercept $b_d$ | slope in $r$ $m_d$ | $p_d=-m_d$ | SE($m_d$) | $R^2$ | caveat |
|---:|:---:|---:|---:|---:|---:|---:|:---|
| 1 | 3-9 | -16.562945 | -1.878125 | 1.878125 | 0.022448 | 0.999286 | Full range used; mild early steepening in adjacent slopes. |
| 2 | 3-9 | -19.341426 | -1.948563 | 1.948563 | 0.011134 | 0.999837 | Full range used; mild early steepening in adjacent slopes. |
| 3 | 3-9 | -20.597334 | -1.954301 | 1.954301 | 0.008867 | 0.999897 | Full range used; mild early steepening in adjacent slopes. |
| 4 | 3-9 | -21.525080 | -1.968097 | 1.968097 | 0.006114 | 0.999952 | Full range used; mild early steepening in adjacent slopes. |

All four full-range fits have $R^2 > 0.999$, so none cross the `0.95` warning level. The traces do show a mild early steepening toward an approximately two-power decay rather than a late kink or flattening: $d=1$ adjacent slopes range from -1.676 to -1.974 as $r$ increases. $d=2$ adjacent slopes range from -1.846 to -1.990 as $r$ increases. $d=3$ adjacent slopes range from -1.869 to -1.984 as $r$ increases. $d=4$ adjacent slopes range from -1.906 to -1.988 as $r$ increases. Because the residuals remain small and no high-refinement bend is visible, the table keeps the full $r \in \{3,\ldots,9\}$ range.

## 2. Ratio $\min_k \sigma_{\min}^k / \sigma_{\min}^\star$

The summary CSV now includes `ratio_min_to_star` for all 28 rows. The global minimum is `0.880055` at `(d,r)=(1,3)`, and the median ratio is `1.000000`. No rows have `ratio_min_to_star < 0.1`.

## 3. Interpretation

The $(d,r)=(4,9)$ value, $1.5138569045425853\times 10^{-12}$, sits on the same monotone log-linear trend as the other high-refinement points rather than appearing as an isolated drop. Across all four degrees, $\log_2 \sigma_{\min}^\star$ decreases almost linearly with $r$ over $r=3,\ldots,9$, with empirical powers from `1.878` to `1.968` and $R^2$ values above `0.999`. The only visible deviation from a perfect single line is the mild early steepening from $r=3$ to the finer refinements, most pronounced for $d=1$; there is no separate high-$d$ or large-$r$ anomaly in this dataset. The Newton-iterate ratio diagnostic is also quiet: the worst iterate is never more than about `12%` below the converged value, and 24 of 28 rows have ratio exactly `1.0` to the recorded precision.
