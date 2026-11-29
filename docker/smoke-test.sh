#!/bin/sh
set -eu

case ${1:-Release} in
  Release) suffix= ;;
  Debug) suffix=_debug ;;
  *) echo "Usage: $0 [Release|Debug]" >&2; exit 2 ;;
esac

share_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
prefix=$(CDPATH='' cd -- "$share_dir/../.." && pwd)
binary="$prefix/bin/nonlinear-poro-viscoelasticity$suffix"
work_dir=$(mktemp -d)
trap 'rm -rf "$work_dir"' EXIT
cp "$share_dir/smoke.prm" "$work_dir/parameters.prm"
cd "$work_dir"
if ! mpirun --oversubscribe -n 2 "$binary" > smoke.log 2>&1; then
  cat smoke.log >&2
  exit 1
fi
cat smoke.log
test -s data-for-gnuplot.sol
grep -Eq 'Timestep[[:space:]]+1' smoke.log
grep -Fq 'CONVERGED!' smoke.log
