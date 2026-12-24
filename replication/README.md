Simulation scripts behind the tables in the guide and the theory notes.

`sh replication/run_all.sh` (from the repository root) runs every script below, saves each output
under `replication/output/`, and then calls `tools/guide_tables.py`, which writes the LaTeX tables
of the documents from that output. Each script, and each section of `idea_tests.py`, has its own
seeded random stream, so any line of `run_all.sh` can be run alone and gives the same numbers.
The scripts need numpy; `fidelity_check.py` and `exact_vector_check.py` also use statsmodels,
`ers_oracle_check.py` uses arch if it is installed, and `precision_check.py` needs mpmath.

Single series
- `table_null.py`: finite-sample null table of the theory note [T1].
- `power_explosive.py`: power against roots below and above one.
- `short_series_size.py`: size with asymptotic p-values at lengths 25 to 500.
- `serial_dependence.py`: size when the differences are serially dependent (autoregressive,
  moving-average, seasonal).
- `direction_check.py`: in which tail rejections fall; the package label against the plain
  Dickey-Fuller slope.
- `precision_check.py`: the statistic on strongly explosive paths against 60-digit arithmetic.
- `twist_checks.py`: eigenvector direction and first eigenvalue under serial correlation.
- `idea_tests.py [1 2 3 4]`: vector version, first-eigenvalue test, rolling windows, other partners.

ERS-lagged-series test
- `split_rule_size.py`: size of the calibrated rule by length, deterministic terms and lag choice,
  with tabulated and with simulated p-values.
- `ers_lagged_power.py [A|B]`: size and power (A); thesis Table 2.12 recomputed, all rows, with
  the distance from the thesis in standard errors (B; see "Thesis and Lean" below).
- `ers_oracle_check.py`: ERS statistics against urca (stored output in `oracle/`, made by
  `oracle/urca_oracle.R`) and arch. `oracle/native_urca_check.R`: on native R, the installed
  package against the released urca package (DF-GLS, `ca.jo` on the lag pair).

Several series
- `explosive_system_power.py`: four series, stacked test against direct Johansen and one-sided
  Dickey-Fuller; critical values simulated for the design, and the size with tabulated values.
- `joint_test_study.py`: size and power of the joint two-sided test (J+S, V+S, S, J, V).
- `joint_test_lags.py`: the joint test when the differences are serially dependent.
- `joint_options_study.py`: the options of the joint test: a null model with one lagged difference,
  a null hypothesis with one stationary combination, the adjusted p-values for single series (a
  first run; the guide's table comes from `joint_series_study.py`), and weights for the three
  departures.
- `joint_null_lags_study.py`: serially dependent differences again, with reference paths from a
  fitted null model of 4 or 8 lagged differences and with more lagged differences in the
  statistics (imports `joint_options_study`).
- `joint_series_study.py`: naming the series: adjusted single-series p-values from the reference
  paths and from the table, false flags and power, and the loss of power of sign-flip tests when a
  root is far above one (imports `joint_options_study`).
- `exact_vector_check.py`: the identity for p = k - 1 (imports `idea_tests`).

Thesis and Lean
- `thesis_tables.py`: Tables 2.1, 2.5, 2.7 and 2.9 of Herranz (2016), recomputed with the package.
- `ers_lagged_power.py B`: Table 2.12 of Herranz (2016), recomputed with the routines and critical
  values that the thesis text names (`urca`'s P-test rebuilt in `ers_oracle_check.py`); the number
  of lagged differences of its Dickey-Fuller column is inferred, not recorded.
- `fidelity_check.py`: the Lean definitions against textbook Johansen and statsmodels.
