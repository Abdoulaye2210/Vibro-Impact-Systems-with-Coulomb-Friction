#!/bin/bash
# Compiles the programs of this folder, runs the computer-assisted proofs and writes their logs to ../logs.
# Most of the time goes into measure.cpp, horse.cpp, twistA.cpp and the basins.  Every log gives the processor time.
set -e
cd "$(dirname "$0")"
mkdir -p ../logs
python3 gen_hder.py                                                 # writes hder.inc
for p in twist twistA orbits2 stick3 lossy measure horse; do g++ -O2 -std=c++17 -ffp-contract=off -o $p $p.cpp; done
TIMEFORMAT="processor time: %U s"
run() { local log=../logs/$1.log; shift; { time "$@" > $log; } 2>> $log; }
points() { while read b k e; do echo "beta = $b, kappa = $k"; ./lossy $1 $b $k $e; done <<END
0.30 2.3 0.0241
0.40 2.0 0.1387
0.40 1.9 0.0925
0.45 1.8 0.2065
0.50 1.6 0.3080
END
}

# twist of S1 and A, second Birkhoff coefficient, resonances of order three and four
run cap_twist_S1 python3 cap_twist_S1.py
run twist_S1 ./twist S1 0.9916
run twistA ./twistA
run twist_A ./twist A 0.6
run twist_A4 ./twist A4 0.6

# locked motions of higher type and motions of period 2T (two proofs)
run cap_orbits python3 cap_orbits.py
run cap_doubling python3 cap_doubling.py
run orbits2 ./orbits2

# invariant measures and attracting cycles of the stick map
run cap_stick_measure python3 cap_stick_measure.py
run stick3 ./stick3

# losses at the walls: branches (two proofs) and basins
run lossy_branch points branch
run lossy_pitchfork points pitchfork
run loss2 python3 second/loss2.py
run basin_07 ./lossy basin 0.4 2 0.7 40 0.6 5
run basin_08 ./lossy basin 0.4 2 0.8 50 0.5 5
run basin_09 ./lossy basin 0.4 2 0.9 80 0.4 5

# pair of particles with different masses (two proofs)
run cap_pair python3 cap_pair.py
run pair2 python3 second/pair2.py

# measure of the conservative set, horseshoe (two proofs)
run measure ./measure 0.4 2 15 2.6
run horse ./horse 0.4 2 0 0
run horse2 python3 second/horse2.py

# exact computations: closed form of the twist, interpolating flow, constants of the resonances
run twist_closed_form python3 twist_closed_form.py
run interpolation python3 interpolation.py
run resonance_constants python3 resonance_constants.py
