#!/bin/sh
# runs the computer-assisted proofs of the folder kam, seven entries of the table of proofs (about fifteen minutes on one core)
# and writes their logs to ../logs
set -e
cd "$(dirname "$0")"; mkdir -p ../logs
python3 cap_branch.py       > ../logs/cap_branch.log          # Proposition 7.3
python3 cap_twist2.py       > ../logs/cap_twist2.log          # Theorem 8.7
python3 cap_twist_branch.py > ../logs/cap_twist_branch.log    # Theorem 8.8
python3 cap_three_twist.py  > ../logs/cap_three_twist.log     # Proposition 8.9
python3 cap_circle.py S1    > ../logs/cap_circle_S1.log       # Theorem 8.10(a), Table 22
python3 cap_circle.py A     > ../logs/cap_circle_A.log        # Theorem 8.10(b), Table 22
{                                                             # Theorem 12.5, Proposition O.3, Table 26
python3 cap_entropy.py 0.38 2   -0.886071 -0.513632 120
python3 cap_entropy.py 0.39 2   -0.821159 -0.488277 120 schwarzian
python3 cap_entropy.py 0.4  2   -0.7640   -0.4379   120
python3 cap_entropy.py 0.41 2   -0.714274 -0.366859 120
python3 cap_entropy.py 0.38 2.1 -0.844098 -0.364473 120
python3 cap_entropy.py 0.39 2.1 -0.785754 -0.325336 120
} > ../logs/cap_entropy.log
python3 cap_almost_all.py 0.39 2   -0.821159 -0.488277 -0.677 -0.643 -0.668 -0.652 >  ../logs/cap_almost_all.log   # Proposition O.3 (c)
python3 cap_almost_all.py 0.38 2.1 -0.844098 -0.364473 -0.651 -0.598 -0.640 -0.610 >> ../logs/cap_almost_all.log
grep -il "failed" ../logs/cap_*.log && exit 1 || echo "all proofs passed"
