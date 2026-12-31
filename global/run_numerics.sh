#!/bin/bash
# Repeats the numerical computations of this folder (floating point arithmetic) and writes their logs to ../logs.
set -e
cd "$(dirname "$0")"
mkdir -p ../logs
TIMEFORMAT="processor time: %U s"
run() { local log=../logs/$1.log; shift; { time "$@" > $log; } 2>> $log; }
run global_table python3 global_table.py                            # area law at beta = 0.1, five gaps
run threshold_law python3 threshold_law.py                          # area of the island near the friction threshold
run betaq_table python3 betaq_table.py                              # largest friction of the types q, wide gaps
run betaq_finite python3 betaq_finite.py                            # the same for all gaps, writes betaq_finite.json
run forces_check python3 forces_check.py                            # other forces, static friction
run lifetimes python3 lifetimes.py                                  # life times of the states, writes lifetimes.json
run noise_islands python3 noise.py                                  # exit times under random kicks, writes noise.json
run pair_life python3 pair_life.py                                  # life times of pairs of particles, writes pair_life.json
run pair_scaling python3 pair_scaling.py                            # unlocking times of pairs, writes pair_scaling.json
run lobes python3 lobes.py 0.1,30 0.1,40 0.1,60 0.1,100 0.1,150 0.1,200 0.1,300 0.3,20 0.3,30 0.3,40 0.3,60 0.3,100 0.3,150 0.3,200 0.3,300 \
    0.5,20 0.5,40 0.5,60 0.5,100 0.5,150 0.5,200 0.5,300            # areas of the lobes of the saddle S2
run stokes python3 stokes.py                                        # splitting constant at the fold
run stokes_limit python3 stokes_limit.py                            # its limit for small gaps
