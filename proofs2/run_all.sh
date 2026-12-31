#!/bin/sh
# runs the second proofs and writes their logs to ../logs
set -e
cd "$(dirname "$0")"; mkdir -p ../logs
g++ -O2 -std=c++17 -frounding-math -ffp-contract=off -o p73_domain p73_domain.cpp -lm
./p73_domain          > ../logs/p73_domain.log     # Proposition 7.3
python3 bk2.py        > ../logs/bk2.log            # Theorems 8.7, 8.8, Proposition 8.9
python3 stick2.py     > ../logs/stick2.log         # Theorems 12.4, 12.5, O.2, Proposition O.3
python3 circle2.py S1 > ../logs/circle2_S1.log     # Theorem 8.10 (a)
python3 circle2.py A  > ../logs/circle2_A.log      # Theorem 8.10 (b)
python3 lin2.py       > ../logs/lin2.log           # Proposition U.1
echo "second proofs finished"
