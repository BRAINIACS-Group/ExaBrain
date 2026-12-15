#!/bin/bash
# Regression test: short compression of the small benchmark specimen (1742 DoFs, 4 time steps).
# Runs the program and compares the time series data-for-gnuplot.sol with stored reference values.
# usage: run_regression.sh <executable> <linear solver> <work dir> <mpiexec> [mpiexec flags ...]
set -u
here=$(cd "$(dirname "$0")" && pwd)
exe=$1; solver=$2; work=$3; shift 3
rm -rf "$work"; mkdir -p "$work" && cd "$work" || exit 1
sed "s/@SOLVER@/$solver/" "$here/regression_small.prm" > run.prm
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
"$@" "$exe" "$OMP_NUM_THREADS" run.prm > run.log 2>&1 || { echo "FAILED: program stopped, see $work/run.log"; tail -20 run.log; exit 1; }
awk -v rtol=1e-4 -v atol=1e-6 -f "$here/compare.awk" "$here/regression_small.reference" data-for-gnuplot.sol
