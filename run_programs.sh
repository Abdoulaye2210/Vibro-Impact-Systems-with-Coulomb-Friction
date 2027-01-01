#!/bin/bash
# Runs the numerical programs of this folder one after the other and writes what they print to logs/programs.
# Usage:  bash run_programs.sh [python]        (about three and a half hours on two cores)
cd "$(dirname "$0")" || exit 1
PY=${1:-python3}
mkdir -p logs/programs data
for p in checks check_figures anatomy chat_basin grid fate_display island_grids rest_grid explore_fate \
  asym_plane asym_table asym_curves_closed asym_series wash_series \
  redmap area_law twist_sym twist_num twist_A twist_scan prof3 \
  backmap restitution asym_closed stickmap stick_lyapunov explore_diss isl_orbits manifolds weak_basins sinkcheck forcing sali_map; do
  if "$PY" -u "$p.py" > "logs/programs/$p.log" 2>&1; then echo "$p: done"; else echo "FAILED: $p, see logs/programs/$p.log"; fi
done
for p in hom_float stick_float chain27_float explore_params explore_stick explore_stick2; do
  if "$PY" -u "cap/$p.py" > "logs/programs/$p.log" 2>&1; then echo "$p: done"; else echo "FAILED: $p, see logs/programs/$p.log"; fi
done
