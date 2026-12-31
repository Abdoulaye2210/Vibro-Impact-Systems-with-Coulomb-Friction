#!/bin/sh
# compiles the C programs and repeats the numerical (not certified) computations; the area table and the area at the
# display point take about an hour together on two cores, the rest a few minutes
set -e
cd "$(dirname "$0")"; mkdir -p ../logs ../data
for p in islands noise lyapunov; do gcc -O3 -march=native -o $p $p.c -lm; done
python3 lossy_symmetric.py > ../logs/lossy_symmetric.log      # Proposition 15.6 against the integrator
python3 wba_rotation.py    > ../logs/wba_rotation.log         # Section 8.5, largest rotation angle
{ ./noise 0.3 10 0.03 20000 100000000 1; ./noise 0.3 10 0.01 20000 100000000 1
  ./noise 0.3 10 0.003 10000 100000000 1; ./noise 0.3 10 0.001 4000 1000000000 1
  ./noise 0.3 10 0.0003 2000 400000000 5; ./noise 0.3 10 0.0003 2000 400000000 6
  ./noise 0.3 10 0.0001 400 400000000 7; ./noise 0.3 10 0.0001 400 400000000 8; } > ../logs/noise.log     # Section 15.3, about 20 minutes
{ ./lyapunov 0.008 0.04 1000 20000 8; ./lyapunov 0.4 2 1000 400000 8; } > ../logs/lyapunov.log               # Appendix Q, Section 12.3
./islands grid 0.4 2 -3.14159265 3.14159265 0 3.2 2000 1400 1000 > ../logs/survival_reference.log              # Section 12.3
./islands grid 0.3 10 -1.0 2.55 3.2 15.1 420 330 100000 > ../logs/survival_display.log                         # Section 12.4
python3 area_table.py grid 400 3000 > ../logs/area_table.log  # Table 7, kappa <= 50
python3 area_table.py ray 360 3000  > ../logs/area_rays.log   # Table 7, kappa > 50
