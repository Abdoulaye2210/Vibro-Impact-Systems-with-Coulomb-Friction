#!/bin/bash
# Test (7): the second implementation.  Runs the four programs and writes ../logs/proofcheck.log.
# Usage:  bash run_proofcheck.sh [python]
cd "$(dirname "$0")" || exit 1
PY=${1:-python3}
mkdir -p ../logs
: > ../logs/proofcheck.log
for p in check_locked check_homoclinic check_stick measure_twist; do
  echo "== $p.py" | tee -a ../logs/proofcheck.log
  "$PY" -u "$p.py" 2>&1 | tee -a ../logs/proofcheck.log
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "FAILED: $p.py" | tee -a ../logs/proofcheck.log; exit 1; }
done
echo "all checks passed" | tee -a ../logs/proofcheck.log
