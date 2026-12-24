# Break and threshold tests

- `break_test_study.py`: size and power of the released `break_test` (BIC, then AIC) and `threshold_test`;
  output `break_test_study.txt`; the guide's tables come from it. About 25 minutes on two cores.
- `head_to_head.c`, `head_to_head_run.py`: comparison of seven statistics and three calibrations from which
  `break_test` was chosen. Compile with `gcc -O3 -march=native -ffast-math -o r head_to_head.c -lm`, then
  `python3 head_to_head_run.py 200 3000`. Output `head_to_head.txt`.
- `hbpza.c`, `hbpza_run.py` (binary `h`), `lee_strazicich.c`, `lee_strazicich_run.py` (binary `l`),
  `existing_tests.c`, `existing_tests_run.py` (binary `s`): earlier prototypes in C; `replication/run_all.sh`
  compiles and runs them, because the guide's comparison table uses their output. Critical values of the
  Lee-Strazicich statistic come from separate samples, not from the no-break row that is reported. Outputs `hbpza.txt`,
  `lee_strazicich*.txt`, `existing_tests.txt`.
- `date_set_test.c`: a test over a confidence set of dates; it holds its level and has little power; not released.
- `c_check.py`: the C programs for Zivot-Andrews and HBPZA against the package, path by path. The two differ from the
  package in one design choice only: their series start at the first shock, not at zero.
- `identity_check.py`: the rank identity with break terms in the ordinary Dickey-Fuller regression. The version for
  the LM regression of `break_test` (same rows, same terms, impulse removed) is `test_matched_lag_pair` in
  `python/tests/test_breaks.py`, repeated in `r/lagrank/tests/test-breaks.R`. `threshold_check.py`: first look at the band test.
