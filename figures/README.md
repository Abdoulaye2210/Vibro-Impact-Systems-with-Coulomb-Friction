# Programs that draw the graphs and recompute the tables

All graphs of the paper are drawn by the programs of this folder. They were written from the definitions and the theorems of the paper and
share no code with the folders `cap`, `kam`, `proofs2` and `audit`. Only Figure 1, the sketch of the system, is drawn in LaTeX with TikZ, to scale,
from the state of the motion A at the time t = -0.5: `pdflatex -output-directory figs -jobname model fig_model.tex`.

Software: Python 3.13, NumPy, SciPy, Matplotlib, mpmath, gcc with OpenMP; python-flint for `cap_linearization.py`. The C programs `vio.c` and
`fast.c` are compiled when they are first used (file `build.py`), and so is `../global/gmap.c`.

How to run: `python3 run_figs.py fig_fate` draws the graph `fate.pdf` in the folder `figs`. Several names can be given at once. A program that
needs a large grid saves it in `data` and reads it again the next time. Data files above one megabyte are not in this package; the programs
make them again. `run_everything.sh` runs all programs in the right order (about two and a half hours on two cores).

## Basic modules

1. `vio.c`, `vio.py`: event-driven integrator. Every flight is explicit, the times of the events are roots of explicit functions.
2. `fast.c`, `fast.py`: motions without velocity zero, followed from impact to impact with the reduced map.
3. `theory.py`: the closed forms of the locked motions, of their traces, of the sliding family and of the curves in the plane of the parameters.
4. `birkhoff.py`: first Birkhoff coefficient, with truncated power series in 40-digit arithmetic.
5. `curves.py`, `make_curves.py`: invariant curves with a prescribed rotation number, found on orbits.
6. `manifolds.py`: stable and unstable manifolds of the saddles and the homoclinic orbit.
7. `weak.py`: attracting motions and their basins when the walls lose energy.
8. `count.py`: search for all motions of period T on a grid of the state space; every motion is then followed from amplitude to amplitude,
   and the indices of all motions are added up as a check.
9. `particles.py`: several particles with elastic collisions.
10. `common.py`, `style.py`: small helpers, the common look of the graphs.

## Colors, words and legends

`style.py` holds the look of all graphs: a white background, boxed axes, the letters of the paper (Computer Modern), axes with names and
units, and one color for every object through the whole paper.

| object | color |
|---|---|
| motion A, motions without velocity zero, islands, main curves | blue #3D9AE4 |
| motion A' | light blue #7CCBF2 |
| motion S1, stick attractor, curves that are proved, results that the reader should look at | red #F0675A |
| motion S2, sliding family | orange #F8A440 |
| further curves or classes | green #56C083, yellow #F9CF55 |
| orbits of an island | one color for each orbit, from blue at the center over green to yellow green at the edge |
| walls, lines of reference, background orbits, raw data, light grid | grays |
| large areas | light tones of the same colors |
| continuous quantities | two light color maps, from pale yellow to red (time of the first velocity zero) and from red over pale yellow to blue (alignment index, determinant) |

Computed points are drawn beside the curve of a formula, and logarithmic plots carry slope triangles. Words with thin arrows on the panels
say what the curves are. When a graph is saved, `style.py` measures for every arrow the distance from its tip to the object that it names and
prints the largest one; it is zero for all graphs. Every graph has a legend below its panels, outside the frames, so that it lies on no curve.
Its entries are the list `LEGEND` in the program of the graph. The letters come from the font CMU Serif (Debian package fonts-cmu); without it
Matplotlib takes its own Computer Modern font.

## Graphs

| figure | program | how the data are made |
|---|---|---|
| 1 | fig_model.tex | TikZ, drawn to scale |
| 2 | fig_phenomenon.py | integrator; invariant curve from `make_curves.py` |
| 3 | fig_forcing_windows.py | closed form |
| 4 | fig_chatter.py | integrator, 36 impacts of the accumulation |
| 5 | fig_solutions.py | integrator |
| 6 | fig_unfold.py | integrator, motion A over two periods |
| 7 | fig_regimes.py | integrator; shares of the regimes on a 1,400 x 1,540 grid |
| 8 | fig_threshold.py | integrator, closed forms |
| 9 | fig_overview.py | integrator; islands on 700 x 700 grids |
| 10 | fig_orbitA.py | integrator, closed form |
| 11 | fig_branchA.py | closed form (lines), Newton's method on the integrator (circles) |
| 12 | fig_plane.py | closed forms |
| 13 | fig_four_motions.py | closed forms and integrator |
| 14 | fig_bifurcation.py | closed forms |
| 15 | fig_twist.py | closed form, `birkhoff.py`, orbits of the return map |
| 16 | fig_island.py | integrator |
| 17 | fig_sali.py | integrator with tangent vectors, 640 x 420 states |
| 18 | fig_twistcurves.py | zero curves of the first Birkhoff coefficient from `../global/twist.cpp` |
| 20 | fig_washboard.py | closed form, `table_area.py`, reduced map |
| 21 | fig_allres.py | reduced map, 700 x 1,200 pairs (`../global/gmap.c`), areas inside the unstable manifold |
| 23 | fig_fate.py | integrator, 1,000 x 1,100 states |
| 24 | fig_survival.py | integrator, 1,120 x 840 states, and the data of `fig_fate.py` |
| 25 | fig_stick.py | integrator, stick map |
| 26 | fig_display.py | integrator, 880 x 960 states |
| 27 | fig_above.py | closed forms, integrator |
| 28 | fig_homoclinic.py | data of `manifolds.py` |
| 29 | fig_quanthorse.py | sides of the strips and periodic orbits from `../global/horse.cpp` |
| 30 | fig_weak.py | `weak.py`, grids of 330 x 330 and 240 x 240 states |
| 31 | fig_multipliers.py | closed form, Newton's method for the pair |
| 22 | fig_qtypes.py | `../global/betaq_finite.json` |
| 19 | fig_lifetimes.py | `../global/lifetimes.json` |
| 32 | fig_pairlife.py | `../global/pair_scaling.json` |
| 33 | fig_forcing.py | closed forms; integrator, 398 x 440 states |
| 34 | fig_coexist.py | integrator |
| 35 | fig_gallery1.py | integrator |
| 36 | fig_gallery2.py | integrator |
| 37 | fig_particles.py | `particles.py` |
| 38 | fig_gkr.py | closed form (lines), integrator (circles) |
| 39 | fig_regimemap.py | integrator, 1,000 x 1,100 states |
| 40 | fig_firstzero.py | data of `fig_fate.py` and `fig_survival.py` |
| 41 | fig_manifolds.py | `manifolds.py` |
| 42 | fig_nearA.py | integrator |
| 43 | fig_count.py | `count.py`, a grid of 600 x 1,300 states at each of 436 amplitudes, about 25 minutes on two cores |

## Tables and numbers of the text

| table or section | program |
|---|---|
| Tables 1, 2, 3, 4, 24, 25, 27, 28 | tables.py |
| Table 7 | table_area.py; the rate quoted after it: table_rate.py |
| Table 23 | table_chain.py (floating-point check of the certified bounds) |
| Table 32 | basin_entropy.py |
| areas quoted in Sections 8, 10 and 12 | escape.py, chain5.py (the five islands of Section 12.4) |
| Appendix M, smallest loss | weak_c.py |
| Appendix U.4, U.5, last motions of Figures 23 and 26 | checks_sup.py, display_rest.py |
| Appendix U.8, what the grid finds without the following | count_check.py |
| Appendix U.9, index after 15 periods | sali_short.py |
| Proposition U.1 | cap_linearization.py, a computer-assisted proof in ball arithmetic, with its log |

Tables 21, 22, 26 and 29 hold results of the computer-assisted proofs; their programs are in the folders `cap` and `kam`. The
numbers of Table 21 were compared with `birkhoff.py`. The last column of Table 26, a mean over ten million points, is made by
`../audit/atab11.py`.
