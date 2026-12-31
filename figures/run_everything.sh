#!/bin/sh
# runs all programs of this folder in an order in which every program finds the data it needs (about two and a half hours on two cores;
# the longest are fig_count.py, escape.py, fig_weak.py and weak_c.py)
set -e
cd "$(dirname "$0")"
python3 make_curves.py
python3 manifolds.py
python3 table_area.py
for f in fig_forcing_windows fig_chatter fig_solutions fig_regimes fig_threshold fig_overview fig_orbitA fig_branchA fig_plane \
         fig_four_motions fig_bifurcation fig_twist fig_island fig_sali fig_washboard fig_fate fig_survival fig_stick fig_display \
         fig_homoclinic fig_weak fig_multipliers fig_forcing fig_coexist fig_gallery1 fig_gallery2 fig_gkr fig_regimemap \
         fig_firstzero fig_manifolds fig_nearA fig_count fig_phenomenon fig_unfold fig_twistcurves fig_allres fig_above \
         fig_quanthorse fig_qtypes fig_lifetimes fig_pairlife fig_particles
do python3 run_figs.py $f; done
for t in tables table_rate table_chain basin_entropy escape chain5 weak_c checks_sup display_rest count_check sali_short
do python3 run_figs.py $t; done
python3 cap_linearization.py > cap_linearization.log
