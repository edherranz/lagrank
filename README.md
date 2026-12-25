# lagrank: unit-root tests from lag pairs and for series with breaks

Parallel R and Python implementations of the lagged-series unit-root test (Herranz, 2016), with a
combination with the tests of Elliott, Rothenberg and Stock, versions for several series,
tests for series with breaks, simulated critical values, and test suites and replication scripts for every number quoted in the
accompanying notes. Version 0.8.6, 25 December 2026. DOI: https://doi.org/10.5281/zenodo.25612583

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

## What the lagged-series test does

In the model studied here the level of a series accumulates random shocks, as a random walk does;
such a series is said to have a *unit root*. The test asks whether a single series `x` has a unit
root, and it does so with reduced-rank regression.

Form the bivariate series Z_t = (x_t, x_{t-k}). If `x` has a unit root, x_t − x_{t-k} is a sum of
k stationary increments, so there is one linearly independent combination of the pair that is
stationary: in the language of cointegration the pair has rank one. If `x` is stationary the rank
is two. A unit root is therefore a statement about a rank, and it can be tested with Johansen's
rank test:

    statistic = −T log(1 − λ₂),

where λ₂ is the smallest squared canonical correlation between ΔZ_t and Z_{t-1}, after both have
been regressed on a constant and on p lagged differences ΔZ_{t-1}, …, ΔZ_{t-p}.

**Null distribution.** Under a unit root with independent, identically distributed increments of mean
zero, positive variance and finite fourth moment, with a constant in the regression and fixed k and p,
statistic − τ² → 0 in probability, where τ is the Dickey–Fuller t-ratio (no lagged differences) computed on
the same observations. The critical values are therefore quantiles of τ². They are not, in general, the
squares of the one-sided Dickey–Fuller critical values, because the upper tail of τ also
contributes: without deterministic terms the 5% value is 4.12, against 1.94² ≈ 3.77 (one-sided values rounded to two decimals). With a
constant (8.20, against 2.86² ≈ 8.19) or a trend the two agree to the accuracy of the tables.

**Two-sided.** The Dickey–Fuller t-ratio is negative when the estimated root is below one and
positive when it is above, and the usual test rejects only in the negative tail. A test on the
square rejects in both tails, so this test has power against roots above one, where the
one-sided test has none. The functions report in which tail the statistic lies, through the sign
of an augmented Dickey–Fuller t-ratio. That label describes the sample; it is not a diagnosis of
the mechanism.

**An identity.** With p = k − 1 lagged differences the statistic equals T log(1 + t²/ν) on every
sample with full-rank regressions, where t is the augmented Dickey–Fuller t-ratio with 2k − 1
lagged differences and ν its residual degrees of freedom. The test is then an augmented
Dickey–Fuller test in another form, with that test's strengths and weaknesses.

**Several series.** For an n-dimensional series Y, stack it with its lag: (Y_t, Y_{t-k}). Rank at
most n + r in the stacked system corresponds to at most r cointegrating relations among the n
series. With p = k − 1 the stacked trace statistics equal Johansen's trace statistics for Y with
2k − 1 lagged differences; for smaller p the two are asymptotically equivalent in a first-order
model with independent shocks.

## Documentation

- **Package guide** (`docs/lagrank-guide.pdf`, also installed with the R package under `guide/`):
  what each function computes, a worked session, the choices, and the simulation evidence. The R
  help pages (`man/`) are the reference manual.
- **Theory notes**: [T1] `docs/theory/unit_root_as_rank.pdf`, the single-series test with a
  complete written proof of the squared Dickey–Fuller law, the signed root, prior work, and the
  correspondence with the Lean proof; [T2] `docs/theory/vector_version.pdf`, the identity and the
  asymptotic equivalence for several series.

## Functions

| Function | What it does | Basis |
|---|---|---|
| `lagged_series_test` | the unit-root test from the pair (x_t, x_{t-k}) | proved for a constant, independent increments and every fixed p ≤ k − 1 (p ≤ 1 also in Lean); otherwise simulation |
| `ers_lagged_test` | ERS test for the lower tail, signed lagged-series statistic for the upper tail. `rule="calibrated"` (default) splits the level between the tails; `rule="thesis"` is Algorithm 1 of the thesis (fixed cutoff 20.09299, no stated size) | sizes and power by simulation |
| `ers_test`, `gls_detrend`, `ers_critical_values` | ERS point-optimal P-test and DF-GLS test | standard; DF-GLS equals `urca` (R) and `arch` (Python) to 1e-12 |
| `signed_root` | lagged-series statistic with the sign of an augmented Dickey–Fuller t-ratio | written proof ([T1], Corollary 2 and Lemma 5) |
| `stacked_rank_test` | rank test for several series stacked with their lags | identity for p = k − 1; written proof otherwise |
| `joint_unit_root_test` | one two-sided test about n series: random walks without cointegration (`rank = 0`), or a stated number of stationary combinations (`rank = r`); adjusted p-values for single series; `weights` for the three departures | `rank = 0` with sign flips: finite-sample valid under sign symmetry; positive rank or a fitted null model: bootstrap; asymptotic theory in the literature for the trace statistic, simulation for the procedure as implemented |
| `break_test` | unit-root test that allows one break in level, or level and slope, under the null and the alternative; also for several series with a common date | known ingredients (Lee–Strazicich statistic, date estimated under the null, wild bootstrap); simulation |
| `za_test`, `za_lagged_test`, `hbpza_test`, `segment_adf_test`, `bai_perron` | Zivot–Andrews test and the break procedures of Herranz (2016) and Herranz, Gentle and Wang (2017) | published critical values; see the cautions |
| `threshold_test` | random walk without drift against reversion outside a band (SETAR) | finite-sample valid under independent symmetric increments |
| `partner_test`, `ma_weights`, `lag_weights` | pairs the series with a weighted average of its past | short proof for p = 0 (guide), otherwise simulation |
| `first_eigenvalue_test` | test of independent Gaussian increments from the first eigenvalue | simulation |
| `rolling_lagged_test` | statistic and tail on rolling windows | simulation; one-sided rolling Dickey–Fuller tests did at least as well |
| `alternating_root_test` | unit root at −1, through (−1)^t x_t | follows from the main test; argument in the guide |

## What is proved, and how

| Statement | Status |
|---|---|
| τ_T → Dickey–Fuller law; statistic → its square; statistic − τ_T² → 0 in probability. Independent, identically distributed, mean-zero increments with positive variance and a finite fourth moment, constant, fixed k | p = 0 and 1: written proof [T1], machine-checked in Lean 4, including Donsker's theorem. 2 ≤ p ≤ k − 1: written proof only (one series in [T2], Theorem 2) |
| first eigenvalue → 1/(k − p) for independent increments | written proof [T1]; Lean proves the limit of the leading term and the bounds, not the final step |
| identity with the augmented Dickey–Fuller statistic and vector identity, p = k − 1 | written proof [T2]; the determinant factorisation is machine-checked; verified numerically |
| asymptotic equivalence of the stacked and direct rank statistics, p < k − 1 | written proof [T2] in a first-order model with independent shocks; the rank condition is verified only without cointegration; not machine-checked |
| signed root − τ → 0 in probability | written proof [T1] (not in Lean) |
| joint test, `rank = 0`, sign flips: p-value valid in finite samples when the vectors of differences are jointly sign-symmetric (symmetry of each series alone is not enough), for any weights fixed in advance; the chance of flagging any member of a set of random walks whose differences are jointly sign-symmetric is at most the level | exchangeability argument (guide, Section 13.2) |
| joint test with a fitted null model (`rank ≥ 1` or `null_lags ≥ 1`) | the bootstrap of Cavaliere, Rahbek and Taylor (2012, 2014), whose theory covers the trace statistic; for the signed roots and the combination: simulation only |
| other deterministic terms, serially dependent or heteroskedastic increments, other partners | simulation only |
| size and power of every test | simulation only |
| critical values and p-values | simulated: limit laws from 2,000,000 replications (`tools/make_tables.py`); ERS statistics and the Dickey–Fuller t-ratio at lengths 50 to 2,000, 200,000 replications each |

The Lean project is in `lean/`.

## What the simulations show

All figures come from `replication/`; `replication/run_all.sh` lists every invocation and the
saved output is in `replication/output/`. Standard errors are given in the guide.

- **Size.** With asymptotic p-values the test rejects about 5–6% of Gaussian random walks at
  length 100 and above, 5.5–7% at length 50 and about 7.5% at length 25, for a nominal 5%. The
  functions warn below length 100; `pvalue="simulate"` is exact for Gaussian random walks.
- **Power.** Against roots above one the test rejects where the one-sided Dickey–Fuller test does
  not (85% against 0% at root 1.02, T = 200, series started at zero), with the power of τ². It is
  less powerful than Dickey–Fuller against roots below one (70% against 86% at root 0.90), and a
  right-tailed Dickey–Fuller test is more powerful just above one (58% against 8% at root 1.01).
- **Serial dependence.** The theorem assumes independent increments. The default (k = 3, p = 1)
  kept its size with first-order autoregressive differences. With differences e_t − 0.8 e_{t-1}
  it rejected 72% of unit-root series at 5%; k = 3, p = 2 rejected 26% and k = 7, p = 6 rejected
  7%. A seasonal random walk was rejected in every simulated sample unless the regression had at least
  (period − 1) lagged differences. No setting protects against dependence of unknown form.
- **ERS–lagged-series test.** Both rules have the ERS test's power in the lower tail (69% and 62%
  at root 0.95, against 26% for the lagged-series test alone). The calibrated rule is far more
  sensitive just above one (42% against 2% at root 1.01). It rejects as often as, and decides
  like, an ERS test at 4% run together with a right-tailed augmented Dickey–Fuller test at 1%.
  With tabulated p-values its size is about 5% at length 200, up to 6.6% at length 100 and up to
  11% at length 50; with simulated p-values it was between 4.6% and 5.3% at every length from 25
  to 200. Tabulated p-values are refused below length 50.
- **Drift.** If the series may drift, use `det="trend"`. With a constant only, a random walk with
  drift 0.3 was rejected in the upper tail in 16% of samples.
- **Several series.** The stacked test is no more powerful than Johansen's test applied directly,
  and its tabulated critical values over-reject in moderate samples. The joint test holds its level
  under sign-symmetric nulls (4.0% to 5.1%) and with `rank = 1` rejected 1.5% to 3.8% of systems
  that have one stationary combination; it does not detect that there are fewer combinations than
  stated. With moving-average differences (coefficient −0.5) the default rejects 27% of random-walk
  systems; a null model with four lagged differences repairs the size (2%) and removes the power
  against a stationary combination (4%).
- **Naming the series.** Adjusted p-values from the reference paths flagged a random walk in 2% to
  4% of systems in every design, but they do not name a series that grows fast: a root of 1.02 was
  flagged in 91% of systems, a root of 1.05 in 17%, a root of 1.10 in almost none, because the
  sign-flipped copies inherit the growing differences. `series_pvalue="table"` names them (93% to
  100%) and flagged a random walk in 11.5% of systems when the standard deviation doubled in mid-sample.
  With all the weight on the upper tail the joint test itself loses power far above one (58% at
  root 1.10, against 97% for the default).

## Use

R:

```r
library(lagrank)
r <- lagged_series_test(x)            # k = 3, p = 1, constant
r                                     # prints as an htest, with eigenvalues and the tail
lagged_series_test(x, k = 3, p = "max")   # an augmented Dickey-Fuller test with 5 lags, in another form
lagged_series_test(x, pvalue = "simulate", nsim = 5000, seed = 1)   # finite-sample p-value
ers_lagged_test(x)                    # ERS P-test (lower tail) + signed lagged-series statistic (upper tail)
ers_lagged_test(x, pvalue = "simulate", nsim = 2000, seed = 1)
ers_lagged_test(x, rule = "thesis", det = "trend", det_lagged = "const")   # Algorithm 1 of the thesis
stacked_rank_test(Y)                  # several series
joint_unit_root_test(Y, nsim = 499, seed = 1)             # all random walks, no cointegration?
joint_unit_root_test(Y, nsim = 499, seed = 1, rank = 1)   # one stationary combination, nothing else?
joint_unit_root_test(Y, nsim = 499, seed = 1)$series      # which series: adjusted p-values
joint_unit_root_test(Y, nsim = 499, seed = 1, weights = c(upper = 2))   # more weight on roots above one
```

Python:

```python
from lagrank import lagged_series_test, ers_lagged_test, stacked_rank_test, joint_unit_root_test
r = lagged_series_test(x)             # k = 3, p = 1, constant
print(r); r.statistic, r.pvalue, r.direction, r.reject(0.05)
lagged_series_test(x, k=3, p="max")
lagged_series_test(x, pvalue="simulate", nsim=5000, seed=1)
r = ers_lagged_test(x); print(r); r.decision, r.tail, r.pvalue, r.unit_root
ers_lagged_test(x, rule="thesis", det="trend", det_lagged="const")
print(stacked_rank_test(Y))
print(joint_unit_root_test(Y, nsim=499, seed=1))            # all random walks, no cointegration?
print(joint_unit_root_test(Y, nsim=499, seed=1, rank=1))    # one stationary combination, nothing else?
joint_unit_root_test(Y, nsim=499, seed=1).series_table()    # which series: adjusted p-values
joint_unit_root_test(Y, nsim=499, seed=1, weights={"upper": 2})   # more weight on roots above one
```

Conventions shared by the two packages: a hypothesis is rejected when the p-value is at most the
level; tabulated p-values are censored to [0.001, 0.999] and printed as `<= 0.001` at the
boundary; statistics do not depend on the unit of the data or, with a constant fitted, on its
origin; a regression without residual degrees of freedom, or with regressors collinear to nine
digits, is an error. The two implementations use the same algorithm (QR residuals, canonical
correlations by singular value decomposition) and the same tables, and are tested against the
same reference files.

## Reproducibility

| Check in the test suites | What it establishes |
|---|---|
| reference values on fixed series: 32 settings of the main test, the stacked test, the extensions, 105 ERS and combined cases, the joint test with stored sign flips and eight settings of its options | R = Python (statistics and tabulated p-values to 1e-8; joint and single-series p-values to 1e-12) |
| statistic = T log(1 + t²/ν) for p = k − 1, all deterministic cases | the identity of [T2], Corollary 1 |
| stacked eigenvalues = direct Johansen eigenvalues with 2k − 1 lags | the vector identity of [T2], Theorem 1 |
| statistic = `statsmodels` `coint_johansen` (Python); = `urca::ca.jo` on the lag pair (R, replication script) | the statistic is Johansen's, and is the one used in the thesis |
| DF-GLS = `urca::ur.ers` on 48 cases (stored values) and = `arch` (Python, if installed) | the statistic is the standard one |
| the seven tabulated statistics on paths written by `tools/ers_tables.c` | the tables belong to the statistics the packages compute |
| statistic on explosive paths against 60-digit arithmetic | accuracy near the collinearity limit |
| degenerate and extreme data (shifts and units, underdetermined regressions, rank selection without p-values, short series, invalid arguments, conflicting p-values, labels, censoring) | such input gives a correct value or a named error |
| size within a binomial band at 5%; first eigenvalue near 1/(k − p); thesis Tables 2.1, 2.5, 2.9 at reduced size | smoke tests only: they do not certify calibration |

- `python/`: `pytest` (208 tests, about 15 seconds).
- `r/lagrank/`: nine scripts in `tests/`, run by `R CMD check`.
- `tools/make_tables.py` and `tools/make_ers_tables.py` regenerate the tables (C programs, need
  gcc); `tools/make_reference.py` the shared reference files; `tools/make_examples.R` the session
  transcripts in the guide; `tools/guide_tables.py` the LaTeX tables of the documents from the
  saved simulation output.
- `replication/thesis_exact.R` reproduces Tables 2.1, 2.2, 2.5 to 2.10 and 2.12 of the thesis from the seeds printed there, with
  `ca.jo` and `ur.ers` of `urca`: 408 of 410 printed numbers agree in every digit. The other two (Table 2.12: 0.0040 at root 1.01,
  0.0080 at root 0.95) are ten times the recomputed values and are most likely copying slips. The original program is lost; the
  settings were found by matching the digits (list in the guide). `replication/thesis_tables.py` and
  `replication/ers_lagged_power.py B` repeat some of the tables with this package and other random numbers. Three sets of 10%/5%/1% critical values appear in this project and have
  different provenance: 6.50/8.18/11.65 are the values tabulated in the thesis, 6.51/8.11/11.55
  come from the thesis's own simulation, and 6.59/8.20/11.78 are the package's.

**How the R code was checked.** See `r/lagrank/cran-comments.md` and the log next to it.

## Repository layout

| Folder | Contents | Intended destination |
|---|---|---|
| `r/lagrank/` | R package | CRAN |
| `python/` | Python package | PyPI |
| `lean/` | Lean 4 proof project (includes ten files from Meta's ATLAS library under Apache 2.0; see `lean/atlas/LICENSE` and `lean/atlas/NOTICE.md`) | archive with the theory notes |
| `docs/` | package guide and theory notes, with LaTeX sources and generated tables | archive; the guide also ships inside the R package |
| `replication/`, `tools/` | simulation scripts and saved output; table, reference-data and document generators | repository |

The Lean project and the Python code are deliberately not inside the R package. `urca` (GPL) is
used only as a numerical oracle: `replication/oracle/` holds the script that ran it and its
numerical output; none of its code is in the packages.

## Limits

No statistician has refereed the proofs or the code. The Python package is tested on Linux, Windows and macOS (Python 3.13)
before each release. The R package was tested on Linux only, not on Windows, macOS or R-devel.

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
- Boswijk, H.P., Jansson, M. and Nielsen, M.Ø. (2015). Improved likelihood ratio tests for cointegration rank in the VAR model. *Journal of Econometrics* 184(1), 97–110.
- Dickey, D.A. and Fuller, W.A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *JASA* 74, 427–431.
- Elliott, G., Rothenberg, T.J. and Stock, J.H. (1996). Efficient tests for an autoregressive unit root. *Econometrica* 64(4), 813–836.
- Johansen, S. (1995). *Likelihood-Based Inference in Cointegrated Vector Autoregressive Models*. Oxford University Press.
- Cavaliere, G., Rahbek, A. and Taylor, A.M.R. (2012). Bootstrap determination of the co-integration rank in vector autoregressive models. *Econometrica* 80(4), 1721–1740.
- Cavaliere, G., Rahbek, A. and Taylor, A.M.R. (2014). Bootstrap determination of the co-integration rank in heteroskedastic VAR models. *Econometric Reviews* 33(5–6), 606–650.
- MacKinnon, J.G. (2010). Critical values for cointegration tests. Queen's Economics Department Working Paper 1227.
- Phillips, P.C.B., Wu, Y. and Yu, J. (2011). Explosive behavior in the 1990s Nasdaq. *International Economic Review* 52(1), 201–226.
- Rothenberg, T.J. and Stock, J.H. (1997). Inference in a nearly integrated autoregressive model with nonnormal innovations. *Journal of Econometrics* 80(2), 269–286.
- Lee, J. and Strazicich, M.C. (2003). Minimum Lagrange multiplier unit root test with two structural breaks. *Review of Economics and Statistics* 85(4), 1082–1089.
- Perron, P. (1989). The great crash, the oil price shock, and the unit root hypothesis. *Econometrica* 57(6), 1361–1401.
- Zivot, E. and Andrews, D.W.K. (1992). Further evidence on the Great Crash, the oil-price shock, and the unit-root hypothesis. *Journal of Business & Economic Statistics* 10(3), 251–270.

The guide and the theory notes have the full list.
