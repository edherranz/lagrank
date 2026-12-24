#!/bin/sh
# R against Python on about 150 awkward series (exact trends, cycles, breaks, ties, tiny noise, huge levels and drifts,
# explosive roots), 57 settings of the tests each. Usage: sh run.sh [seed], with the R package installed. About 5 minutes.
# Prints the number of outcomes of each kind and every difference: values further apart than 1e-5, one side stopping, another
# class of error. Expected: no "ONE ERRS", no "CLASS DIFF" (but "inf" against "Inf"), and some 40 "VALUE DIFF" on series
# that are exact up to noise of 1e-7 or less or have a drift of 1e9: below 1e-3 relative, up to 3% for statistics in the thousands.
cd "$(dirname "$0")" && mkdir -p work && python3 series.py "${1:-1}" && python3 run.py && Rscript run.R && python3 compare.py 60
