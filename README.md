# Vibro-impact systems with Coulomb friction: programs and data

Abdoulaye Thiam, School of Mathematics and Natural Sciences, Allen University, Columbia, SC 29204, USA

This repository belongs to the paper

> A. Thiam, *Global and Mixed Dynamics of Vibro-Impact Systems with Coulomb Friction Through Conservative Structures, KAM Theory, and
> Dissipative Mechanisms*, preprint, 2026. The PDF is on [ResearchGate](https://www.researchgate.net/publication/420168179_Global_and_Mixed_Dynamics_of_Vibro-Impact_Systems_with_Coulomb_Friction_Through_Conservative_Structures_KAM_Theory_and_Dissipative_Mechanisms).

It contains the programs and the data of every graph, every table and every computer-assisted proof of the paper, so that a reader can run
the proofs again. A first, shorter version of the paper is [arXiv:2605.05605](https://arxiv.org/abs/2605.05605).

A particle on a rough floor is driven by a periodic force and hits two rigid walls,

```math
\ddot x = F\,\cos(\omega t) - f\,\mathrm{sgn}(\dot x),\qquad l < x < r,\qquad \dot x \to -\dot x \ \text{ at the walls.}
```

Friction takes energy from every motion, and one expects attractors only. The paper proves that motions whose velocity never vanishes
nevertheless form islands of invariant curves, as in a conservative system, and it describes how these islands and the attractors of the motions
that stop share the state space.

<p align="center"><img src="docs/figure_1.png" width="780" alt="A block between two walls with the driving force and the friction force, and the graph of the friction law"></p>

*Figure 1 of the paper. (a) A unit mass on a rough floor between two rigid walls at $`x = l`$ and $`x = r`$, with the driving force (red) and the dry friction (blue).
(b) The friction force is $`-f`$ when the particle moves to the right, $`f`$ when it moves to the left, and any value between $`-f`$ and $`f`$ that keeps it at rest. The drawing is to
scale for one instant of a periodic motion. The file `figures/fig_model.tex` draws this picture.*

<p align="center"><img src="docs/two_motions.png" width="760" alt="A motion that never stops, a motion that stops, and the islands of invariant curves in the state space"></p>

*Figure 2 of the paper. Two motions with the same parameters $`F = \omega = 1`$, $`f = 0.3`$, $`R = 10`$: the velocity of the first one never vanishes (a), the
second one stops for the first time after 4.42 periods and no longer crosses the gap (b). In (c), the states at the times of whole periods: the first motion
starts inside the thick red curve. This curve is invariant, which is proved in the paper, and so the motion never stops. The program
`figures/fig_phenomenon.py` draws this picture.*

<p align="center"><img src="docs/figure_36.png" width="640" alt="Position against time and trajectories in the plane for three amplitudes of the force"></p>

*Figure 36 of the paper. Motions under a larger force, with $`\omega = 1`$, $`f = 0.4`$ and $`R = 2`$: position against time on the left, position and velocity on the right.
At $`F = 6`$ and $`F = 12`$ (blue) the motions are periodic and attract their neighbors. At $`F = 50`$ (red) the computed motion is aperiodic, and the particle bounces many times on the
wall toward which the force pushes it. The program `figures/fig_gallery2.py` draws this picture.*

## Abstract of the paper

A harmonically driven particle on a rough floor between two elastic walls has islands of invariant curves next to attractors, although dry friction takes energy from every motion. We prove this coexistence, which Gendelman et al. (2019) found numerically, explain its cause, and describe the global dynamics. Friction is conservative along every motion whose velocity never vanishes. Such a motion is that of a particle on a washboard that is tilted by the friction and whose corrugation oscillates in time, and the stroboscopic map preserves area on these motions. Area is lost only when the velocity vanishes, and this single event separates the conservative motions from the dissipative ones. The interior of the conservative set, the set of all motions that never stop, consists of discs that the map permutes. Each disc contains a periodic motion, whose mean speed is quantized like the voltage of a Josephson junction on a Shapiro step. We compute the measure of the conservative set for wide gaps, with its first correction, and near the friction threshold, above which the set is empty. The locked periodic motions with one impact on each wall per period are found in closed form. Moser's twist theorem and interval arithmetic decide their stability in the plane of the two parameters outside a few curves, and we prove that an invariant curve encloses 95 percent of an island seen numerically. Next to the islands there is a horseshoe with explicit lower bounds of its entropy and dimension. Near the threshold the separatrices split for almost all gaps, by an exponentially small amount with an explicit leading term. The motions that come to rest follow an interval map. For a set of friction values of positive measure it has an absolutely continuous invariant measure, so that typical motions with rests are chaotic. Above the threshold every motion ends in sliding without impacts if the gap is wider than an explicit and sharp bound. Any loss at the walls destroys the invariant curves. Small losses turn the islands into attractors, any number of which can coexist, and locked attractors can persist until the walls return less than a third of the impact speed. We extend the theory to two particles of different masses, general periodic forces, static friction and random kicks.

## What is proved with the computer

| Statement | In the paper | Program |
|---|---|---|
| The locked motions $`S_1`$ and $`A`$ are surrounded by invariant curves: enclosures of the first Birkhoff coefficient | Theorems 8.5 and 8.6 | `validated_twist.py` |
| The twist of $`A`$ vanishes at exactly one friction close to 0.4000286; $`A`$ is stable there by a higher-order twist | Theorem 8.7 | `kam/cap_twist2.py` |
| $`A`$ is stable along its branch at $`\kappa = 2`$, except at the resonances of order three and four | Theorem 8.8 | `kam/cap_twist_branch.py` |
| Closed form of the twist of $`S_1`$, and the zero curve of the twist of $`A`$ | Theorems 8.14 and 8.17 | `global/cap_twist_S1.py`, `global/twistA.cpp`, `global/twist.cpp` |
| Two invariant curves of a definite size, which enclose the areas 3.0793627 and 0.0042412 | Theorem 8.10 | `kam/cap_circle.py` |
| An upper bound for the measure of all motions that never stop | Proposition 9.6 | `global/measure.cpp` |
| Locked motions with $`n`$ crossings of the gap in $`k`$ half periods | Proposition 11.4 | `global/cap_orbits.py` |
| A transverse homoclinic orbit and a horseshoe of motions that never stop, at eleven parameter points | Theorems 14.1 and O.1 | `cap/cap_homoclinic.py`, `cap/cap_homoclinic_param.py` |
| A horseshoe with lower bounds for its entropy and its dimension | Theorem 14.4 | `global/horse.cpp` |
| The motions that stop: periodic orbits of the stick map of every period except three, and its entropy 0.4425287 | Theorems 12.4, 12.5 and O.2 | `cap/cap_stick.py`, `cap/cap_stick_param.py`, `kam/cap_entropy.py` |
| Invariant measures and the last orbits of period three of the stick map | Theorem 12.6 | `global/cap_stick_measure.py`, `global/stick3.cpp` |
| The largest losses at the walls that the locked motions survive, and lower bounds for their basins | Theorem 15.8, Proposition 15.9 | `global/lossy.cpp` |
| Two particles of different masses | Theorem 16.3 | `global/cap_pair.py` |

Tables 29 and 30 of the paper list all statements with their programs, the precision of the arithmetic and the run times. Most of the statements have a
second proof by a separate program (folders `proofs2`, `global/second` and the program `audit/a39_proofs2.py`).

## Checking the proofs with one command

    bash run_proofs.sh          # Table 29 and its second proofs (about half an hour on one core)
    bash run_proofs.sh all      # in addition Table 30 (about three hours more)

The logs are written to the folder `logs`, which contains the logs of the runs of the paper. A program that cannot prove one of its inequalities stops with an error.

## Contents

1. The main folder: the integrator, the closed forms, the classification of the initial states, the twist, the stick map, the manifolds, weak
   dissipation and larger forcing (lists below).
2. `cap`: computer-assisted proofs of the homoclinic orbits, of the statements on the stick map and of the orbits of period seven, in ball
   arithmetic.
3. `proofcheck`: a second implementation in 30-digit arithmetic, which computes the numbers of the statements again.
4. `kam`: computer-assisted proofs of the twist of the locked motions, of invariant curves of a definite size and of the entropy of the
   stick map, in ball arithmetic. Library `balljet.py`.
5. `proofs2`: second proofs of the statements of `kam`, by other methods and with separate programs.
6. `global`: computer-assisted proofs and numerical programs for the structure and the measure of the conservative set, the twist along
   whole curves, the locked motions of higher type, the horseshoe with its entropy, the invariant measures of the stick map, large
   losses, pairs of particles, noise and other forces. The folder `global/second` holds second proofs.
7. `figures`: the programs that draw all graphs and recompute the tables. They share no code with the programs of the main folder. The graphs are in `figures/figs`.
8. `audit`: programs that check the graphs and the tables against a separate computation, and `a39_proofs2.py`, second proofs of the
   statements of `validated_twist.py` and of the folder `cap`.
9. `logs`: what the proofs and the numerical programs printed. The output of the programs of the main folder is in `logs/programs`.
10. `data`: Fourier coefficients of the two certified invariant curves, rotation angles near the motion $`A`$, curves and profiles that the
    programs of the main folder write.

Every folder has a file `README.md` that says how its programs are run.

## Running the parts

    python3 validated_twist.py            # proof of the twist (two seconds)
    bash cap/run_all_proofs.sh            # first seven entries of Table 29 (one minute)
    bash kam/run_all.sh                   # other entries of Table 29 (fifteen minutes)
    bash global/run_all.sh                # Table 30 (three hours)
    bash proofs2/run_all.sh               # second proofs (eight minutes)
    bash proofcheck/run_proofcheck.sh     # second implementation (three minutes)
    bash run_programs.sh                  # numerical programs (3.5 hours on two cores)
    bash figures/run_everything.sh        # graphs and tables (2.5 hours on two cores)

The times are approximate. The logs of `cap/run_all_proofs.sh` go to `logs`, those of `run_programs.sh` (the numerical programs of the main folder) to `logs/programs`.

A single program is run as `python3 checks.py`. The first call compiles the inner loops with Numba and takes some seconds longer.

## Programs of the main folder

The units are $`F = \omega = 1`$, so that $`\beta = f/F`$ and $`\kappa = R\omega^2/F`$ are the parameters, and the walls are at $`-\kappa/2`$ and $`\kappa/2`$.

### Integrator and tests

| program | what it computes | where it is used |
|---|---|---|
| `vio.py` | event-driven integrator with the derivative of the flow | all programs of the main folder, Appendix S.1 |
| `backmap.py` | inverse of the stroboscopic map on states without velocity zero | Section 14 |
| `restitution.py` | the integrator with a restitution coefficient at the walls | Section 15 |
| `checks.py` | tests (1) to (6) of the integrator, comparison with the published study | Appendix S.1, Table 28 |
| `check_figures.py` | states, traces, determinants and event times quoted in the captions of the figures | captions |

### Initial states on grids

| program | what it computes | where it is used |
|---|---|---|
| `grid.py` | fate of 1,000 x 1,100 initial states at the reference point | Section 12.3, Figure 23 |
| `anatomy.py` | shares of the four regimes in the state space | Section 4.4, Figure 39 |
| `island_grids.py` | areas of the two islands at the reference point | Section 12.3 |
| `fate_display.py` | fate of the initial states at the display point | Section 12.4, Figure 26 |
| `explore_fate.py` | shares of the long-time behaviors at several parameter points | exploration |
| `rest_grid.py` | how long the velocity stays away from zero | Section 12.3, Figure 24 |
| `chat_basin.py` | a completed accumulation of impacts and the states that it attracts | Section 3, Figure 4 |
| `sali_map.py` | smaller alignment index around the island of $`A`$ | Figure 17 |

### Closed forms of the locked motions

| program | what it computes | where it is used |
|---|---|---|
| `asym_closed.py` | closed forms of $`S_1`$, $`S_2`$ and of the asymmetric pair | Theorems 6.1 and 7.1 |
| `asym_plane.py` | curves of the parameter plane, compared with the integrator at random points | Figure 12 |
| `asym_table.py` | the pair for fixed gaps | Table 2 |
| `asym_curves_closed.py` | the branches at $`\kappa = 2`$ | Figures 11 and 14 |
| `asym_series.py`, `wash_series.py` | expansions in exact symbolic arithmetic | Theorems 7.1(e) and 10.1 |

### Reduced map, area law and twist

| program | what it computes | where it is used |
|---|---|---|
| `redmap.py` | the reduced map in floating point | Section 8.1 |
| `area_law.py` | area of the island of $`S_1`$ against the area law | Table 7 |
| `validated_twist.py`, `ivjet.py` | first Birkhoff coefficients in interval arithmetic (a proof) | Theorems 8.5 and 8.6, Table 21 |
| `twist_num.py` | the same coefficients with 60 digits and finite differences | Table 21 |
| `twist_sym.py` | first Birkhoff coefficient of $`S_1`$, from the jet and measured on orbits | Table 3 |
| `twist_A.py` | rotation number and first Birkhoff coefficient of $`A`$ | Table 4 |
| `twist_scan.py` | the first Birkhoff coefficient of $`A`$ along its branch, its zero and its pole | Figure 15(a), (b) |
| `prof3.py` | rotation angle against the action across the island | Figure 15(c) |

### Dissipative side, saddles, weak dissipation and larger forcing

| program | what it computes | where it is used |
|---|---|---|
| `stickmap.py` | the stick map, its critical point, its fixed point and the mean of $`\log\lvert\Gamma'\rvert`$ | Section 12.3, Figure 25 |
| `stick_lyapunov.py` | largest Lyapunov exponent on the stick attractor | Section 12.3 |
| `explore_diss.py` | multipliers of the sliding family, the arcs of the stick attractor | Section 12 |
| `isl_orbits.py` | orbits and rotation numbers in the island of $`A`$ | Figure 16 |
| `manifolds.py` | invariant manifolds of the saddles $`S_1`$ and $`S_2`$ | Figure 41 |
| `weak_basins.py` | basins in the former island of $`A`$ for small losses at the walls | Figure 30 |
| `sinkcheck.py` | attracting foci that continue the elliptic motions under losses | Section 15.2 |
| `forcing.py` | existence and stability of the locked motions, attractors and basins for larger $`F`$ | Appendix Q, Table 27 |

## Requirements

Python 3.12 or later with the packages of the file `requirements.txt`:

    pip install -r requirements.txt

The versions are those used for the paper. python-flint contains FLINT 3.6.0, whose ball arithmetic (formerly Arb) is used for most of the
proofs; mpmath is used for the interval arithmetic of `validated_twist.py`. The programs in C and C++ need GCC with OpenMP (version 13.3.0 was used). The
graphs use the letters of CMU Serif, that is, Computer Modern as in the paper (on Debian and Ubuntu the package `fonts-cmu`); without this font Matplotlib
takes its own copy of Computer Modern.

## How to cite

Please cite the paper:

```bibtex
@unpublished{Thiam2026VibroImpact,
  author = {Thiam, Abdoulaye},
  title  = {Global and Mixed Dynamics of Vibro-Impact Systems with {C}oulomb Friction Through
            Conservative Structures, {KAM} Theory, and Dissipative Mechanisms},
  note   = {Preprint},
  year   = {2026}
}
```

The programs and data can be cited as

```bibtex
@misc{Thiam2026VibroImpactCode,
  author       = {Thiam, Abdoulaye},
  title        = {Vibro-impact systems with {C}oulomb friction: programs and data},
  howpublished = {GitHub repository},
  url          = {https://github.com/Abdoulaye2210/Vibro-Impact-Systems-with-Coulomb-Friction},
  year         = {2026}
}
```

## License

© 2026 Abdoulaye Thiam. The programs, the data, the tables and the figures of this repository are under the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0), see the file `LICENSE`. Everybody may use, change and share them, on the condition that the author is named.
