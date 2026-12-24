#!/bin/sh
# Regenerates every simulation table quoted in the package guide and the theory notes.
# Run from the repository root:  sh replication/run_all.sh
# Each line is one invocation; its output is saved under replication/output/. Each script, and
# each section of idea_tests.py, has its own seeded random stream, so any line can be run alone
# and gives the same numbers. tools/guide_tables.py then turns the saved output into the LaTeX
# tables of the documents. Total time on two cores: about an hour and a quarter.
set -e
cd "$(dirname "$0")"
mkdir -p output
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in 1 2 3 4; do python3 idea_tests.py $s > output/idea_tests_$s.txt; done
python3 table_null.py > output/table_null.txt
python3 power_explosive.py > output/power_explosive.txt
mkdir -p output breaks/output
python3 twist_checks.py > output/twist_checks.txt
python3 exact_vector_check.py > output/exact_vector_check.txt
python3 thesis_tables.py > output/thesis_tables.txt
python3 explosive_system_power.py > output/explosive_system_power.txt
python3 serial_dependence.py > output/serial_dependence.txt
python3 short_series_size.py > output/short_series_size.txt
python3 direction_check.py > output/direction_check.txt
python3 split_rule_size.py > /dev/null          # writes output/split_rule_size.txt
python3 joint_test_study.py > /dev/null         # writes output/joint_test_study.txt
python3 joint_test_lags.py > /dev/null          # writes output/joint_test_lags.txt
python3 joint_options_study.py > /dev/null      # writes output/joint_options_study.txt (about 20 minutes)
python3 joint_null_lags_study.py > /dev/null    # writes output/joint_null_lags_study.txt (about 15 minutes)
python3 joint_series_study.py > /dev/null       # writes output/joint_series_study.txt (about 7 minutes)
python3 ers_lagged_power.py A > /dev/null       # writes output/ers_lagged_power_A.txt
python3 ers_lagged_power.py B > /dev/null       # writes output/ers_lagged_power_B.txt
python3 ers_oracle_check.py > output/ers_oracle_check.txt
python3 precision_check.py > output/precision_check.txt   # needs mpmath
python3 joint_unstable_null.py > output/joint_unstable_null.txt     # about 5 minutes
python3 breaks/break_test_study.py > /dev/null    # writes breaks/output/break_test_study.txt (about 25 minutes)

# Comparison tests in C (HBPZA, Lee-Strazicich, Zivot-Andrews prototypes); their output feeds the break tables.
# They need gcc. About 20 minutes.
B=$(mktemp -d)
for f in hbpza:h lee_strazicich:l existing_tests:s; do gcc -O3 -march=native -ffast-math -o "$B/${f#*:}" "breaks/${f%%:*}.c" -lm; done
cp breaks/hbpza_run.py breaks/lee_strazicich_run.py breaks/existing_tests_run.py "$B"
OUT="$PWD/breaks/output"
( cd "$B" && python3 hbpza_run.py > "$OUT/hbpza.txt" && python3 lee_strazicich_run.py > "$OUT/lee_strazicich.txt" \
  && python3 existing_tests_run.py > "$OUT/existing_tests.txt" )
rm -r "$B"

# last: the guide's tables, from everything above
cd .. && python3 tools/guide_tables.py
