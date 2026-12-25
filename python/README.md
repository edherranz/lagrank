# lagrank: unit-root tests from lag pairs and for series with breaks

Python implementation of the lagged-series unit-root test (Herranz, 2016), its combination with
the tests of Elliott, Rothenberg and Stock, versions for several series, and related tests for series
with breaks. A package with the
same functions, tables and numerical results exists for R. Version 0.8.6. The guide, the theory notes, the proofs and the
simulations are at https://github.com/edherranz/lagrank and are archived at
https://doi.org/10.5281/zenodo.25612583.

## The test

A series with a unit root is cointegrated with its own lag: x_t − x_{t-k} is a sum of k stationary
increments. The test applies Johansen's rank test to the pair (x_t, x_{t-k}) and reads the statistic
for "one stationary combination" against "two":

    statistic = −T log(1 − λ₂),

λ₂ being the smallest squared canonical correlation between the differences and the lagged levels of
the pair, after regression on a constant and p lagged differences. Under a unit root with
independent increments the statistic differs from the square of the Dickey–Fuller t-ratio by a term
that vanishes in probability, so its critical values are quantiles of the squared Dickey–Fuller
law and the test is two-sided: it rejects for autoregressive roots below one and above one.

## Which test should I use?

The package holds a family of unit-root tests, not one test in several forms. The tests differ in what they
take as the null hypothesis and in what a rejection points to, so two of them can disagree on the same series without
either being wrong.

| Your question | Function | Null hypothesis | A rejection points to | Source |
|---|---|---|---|---|
| Does one series have a unit root? No break is suspected. | `lagged_series_test` | unit root, no break | a root below one or above one | Herranz (2016) |
| The same, with more power against roots below one | `ers_lagged_test` | unit root, no break | a root below one or above one; the tail is named | Elliott, Rothenberg and Stock (1996) with Herranz (2016) |
| The same, against roots below one only | `ers_test` | unit root, no break | a root below one | Elliott, Rothenberg and Stock (1996) |
| The level or slope may have changed once, at an unknown date | `break_test` | unit root, **with or without** a break | stationarity around a trend that may have a break | known ingredients, combined here |
| The same, and a unit root **with** a break can be excluded beforehand | `za_test` | unit root, **no** break | stationarity around a broken trend, or a unit root with a break | Zivot and Andrews (1992) |
| Reproduce the break procedures of the thesis and the 2017 paper | `za_lagged_test`, `hbpza_test`, `segment_adf_test` | see the guide | see the guide | Herranz (2016); Herranz, Gentle and Wang (2017) |
| Is the series pulled back only when it is far from its centre? | `threshold_test` | random walk without drift, independent symmetric increments | reversion outside a band, or another departure from that null | known ingredients, combined here |
| Are several series all random walks, without cointegration? | `joint_unit_root_test` | random walks, no cointegration (`rank = 0`) | a root below one, a root above one, or cointegration | combined here |
| How many stationary combinations do several series have? | `stacked_rank_test` | at most r of them | more than r | Johansen (1995), applied to lag pairs |

- **"The lagged-series test"** means `lagged_series_test`. The break tests, the ERS tests and `threshold_test` are different
  tests; please cite each by its own source.
- **Choose the test before looking at the results.** Running several tests and reporting the one that rejects gives a
  false-rejection rate above the stated level. If you run more than one, report them all.
- **The package is not a complete collection.** It has no KPSS and no Phillips-Perron test, for example.

## Functions

| Function | Purpose |
|---|---|
| `lagged_series_test` | the unit-root test for one series |
| `ers_lagged_test` | ERS test for the lower tail joined with the signed lagged-series statistic for the upper tail (calibrated rule, and the fixed-cutoff rule of the 2016 thesis) |
| `ers_test`, `gls_detrend`, `ers_critical_values` | point-optimal P-test and DF-GLS test of Elliott, Rothenberg and Stock |
| `signed_root` | the statistic with the sign of an augmented Dickey–Fuller t-ratio |
| `stacked_rank_test` | rank test for several series stacked with their lags |
| `joint_unit_root_test` | one two-sided test about several series: random walks without cointegration (`rank = 0`, calibrated by common sign flips) or a stated number of stationary combinations (`rank = r`, bootstrap from the fitted null model); adjusted p-values for single series; weights for the three departures |
| `break_test` | unit-root test that allows one break in level, or level and slope, under the null and the alternative; also for several series with a common date |
| `za_test`, `za_lagged_test`, `hbpza_test`, `segment_adf_test`, `bai_perron` | Zivot–Andrews test and the break procedures of Herranz (2016) and Herranz, Gentle and Wang (2017) |
| `threshold_test` | random walk without drift against reversion outside a band (SETAR) |
| `partner_test`, `first_eigenvalue_test`, `rolling_lagged_test`, `alternating_root_test` | extensions; their properties rest on simulation |
| `johansen_eigen`, `adf_tau`, `critical_values`, `pvalue_from_table`, `simulate_null` | building blocks |

## Use

```python
from lagrank import lagged_series_test, ers_lagged_test, stacked_rank_test, joint_unit_root_test

r = lagged_series_test(x)             # x: one-dimensional array of levels; k = 3, p = 1, constant
print(r)
r.statistic, r.pvalue, r.direction, r.reject(0.05)
lagged_series_test(x, k=3, p="max")                       # an augmented Dickey-Fuller test with 5 lags, in another form
lagged_series_test(x, pvalue="simulate", nsim=5000, seed=1)   # finite-sample p-value

r = ers_lagged_test(x)                # ERS P-test (lower tail) + signed lagged-series statistic (upper tail)
r.decision, r.tail, r.pvalue
print(stacked_rank_test(Y))           # Y: observations x series
print(joint_unit_root_test(Y, nsim=499, seed=1))            # all random walks, no cointegration?
print(joint_unit_root_test(Y, nsim=499, seed=1, rank=1))    # one stationary combination, nothing else?
joint_unit_root_test(Y, nsim=499, seed=1).series_table()    # which series: adjusted p-values
```

Requires Python 3.9 or later and NumPy 1.22 or later. The tests (`pytest`) also use `statsmodels`
and, if installed, `arch`.

## What to know before relying on a result

- **What is proved.** The limit law is proved for a constant, p = 0 or 1 and independent,
  identically distributed increments, and that proof is machine-checked in Lean 4. Everything
  else (other deterministic terms, other p, the combinations, all sizes and powers) rests on
  written proofs that have not been refereed or on simulation; the package guide says which.
- **Serial dependence.** The theorem assumes independent increments. The default setting kept its
  size with first-order autoregressive differences in simulations, but rejected 72% of unit-root
  series whose differences were e_t − 0.8 e_{t-1}, and rejected a seasonal random walk in
  every simulated sample unless the regression had at least (period − 1) lagged differences. With p = k − 1 the
  test is an augmented Dickey–Fuller test with 2k − 1 lags in another form.
- **Short series.** Asymptotic p-values over-reject in short series (about 7.5% at length 25 for a
  nominal 5%). The functions warn below length 100 and offer simulated p-values, which are exact
  for Gaussian random walks. Tabulated p-values of the ERS combination are refused below length 50.
- **Several series.** The joint test is valid in finite samples only for `rank = 0` with sign
  flips and sign-symmetric differences; with a positive rank or a fitted null model its p-value is
  a bootstrap approximation. P-values for single series taken from the reference paths seldom
  flag a series that grows fast (a root of 1.05 in one sample in six at length 205); `series_pvalue="table"`
  does, but is not robust to changing variances. The package guide has the simulations.
- **Tails, not diagnoses.** A result names the tail in which a statistic lies. A rejection in the
  upper tail is where a root above one puts the statistic, but it does not identify the mechanism.
- **Conventions.** Reject when the p-value is at most the level. Tabulated p-values are censored
  to [0.001, 0.999]. Results do not depend on the unit of the data or, with a constant fitted, on
  its origin. Regressions that cannot be estimated are errors, not numbers.

## Documentation

The package guide (a PDF in the source repository) describes every function, the choices, and the simulation
evidence, and two theory notes give the proofs. The source repository also holds the Lean proof
project and the scripts that reproduce every table.

## How to cite

Herranz, E. (2026). *lagrank: Unit-root tests from lag pairs and for series with breaks* (version 0.8.6) [Software, guide, theory notes and Lean proofs].
Zenodo. https://doi.org/10.5281/zenodo.25612583

## Author and acknowledgements

Author: Edward Herranz. Claude Fable 5.2 and Claude Opus 5.6 (Anthropic) were used for coding and
drafting, under the author's direction. ChatGPT 6.3 Astra (OpenAI) and Gemini 4 Neon (Google) were used for reviews.
Responsibility for the content rests with the author.

## References

- Herranz, E. (2016). *New Unit Root Tests to Decrease Spurious Results with Applications in
  Finance and Temperature Anomalies*. PhD dissertation, George Mason University.
- Herranz, E. (2017). Unit root tests. *WIREs Computational Statistics* 9(3), e1396. https://doi.org/10.1002/wics.1396
- Herranz, E., Gentle, J. and Wang, G. (2017). Unit roots in time series with changepoints. *International Journal of Statistics and Probability* 6(6), 127–140. https://doi.org/10.5539/ijsp.v6n6p127
- Dickey, D.A. and Fuller, W.A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *JASA* 74, 427–431.
- Elliott, G., Rothenberg, T.J. and Stock, J.H. (1996). Efficient tests for an autoregressive unit root. *Econometrica* 64(4), 813–836.
- Johansen, S. (1995). *Likelihood-Based Inference in Cointegrated Vector Autoregressive Models*. Oxford University Press.
- Lee, J. and Strazicich, M.C. (2003). Minimum Lagrange multiplier unit root test with two structural breaks. *Review of Economics and Statistics* 85(4), 1082–1089.
- Perron, P. (1989). The great crash, the oil price shock, and the unit root hypothesis. *Econometrica* 57(6), 1361–1401.
- Zivot, E. and Andrews, D.W.K. (1992). Further evidence on the Great Crash, the oil-price shock, and the unit-root hypothesis. *Journal of Business & Economic Statistics* 10(3), 251–270.

The guide and the theory notes have the full list.
