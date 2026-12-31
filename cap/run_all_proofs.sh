#!/bin/bash
# Runs the first seven entries of the table of the computer-assisted statements in Appendix U and writes the logs to ../logs.
# Usage:  bash run_all_proofs.sh [python]        (about one minute)
cd "$(dirname "$0")" || exit 1
PY=${1:-python3}
L=../logs
mkdir -p "$L"
run() { # name of the log, program, arguments
  local name=$1
  shift
  if "$PY" -u "$@" > "$L/$name.log" 2>&1; then echo "$name: $(tail -n 1 "$L/$name.log" | cut -c 1-120)"; else echo "FAILED: $name, see $L/$name.log"; exit 1; fi
}
run validated_twist ../validated_twist.py
run cap_three_crossings cap_three_crossings.py
run cap_stick cap_stick.py
run cap_homoclinic cap_homoclinic.py
# beta kappa s_* eps: the starting numbers were found with hom_float.py
while read -r b k s e; do
  run "cap_homoclinic_b${b}_k${k}" cap_homoclinic_param.py "$b" "$k" "$s" "$e"
done <<'POINTS'
0.36 2.2 2.5142853484e-8 -1
0.38 2.0 1.8700493594e-8 -1
0.38 2.1 2.2307954580e-8 1
0.38 2.2 1.9877540689e-8 1
0.39 2.0 1.2236476205e-8 -1
0.39 2.1 1.5786232208e-8 -1
0.40 2.0 3.0422216468e-8 -1
0.41 2.0 2.3790045536e-8 -1
0.42 2.0 2.5681279687e-8 1
0.44 1.8 2.4930468901e-8 1
0.44 2.0 1.6144324090e-8 -1
POINTS
while read -r b k; do
  run "cap_stick_b${b}_k${k}" cap_stick_param.py "$b" "$k"
done <<'POINTS'
0.38 2.0
0.39 2.0
0.40 2.0
0.41 2.0
0.38 2.1
0.39 2.1
POINTS
run cap_chain27 cap_chain27.py
echo "all proofs passed"
