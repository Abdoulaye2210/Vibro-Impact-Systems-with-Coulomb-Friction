# Audit of the figures and tables

These programs check the figures and tables of the paper. They were written only for this purpose, from the equations
of the model, and share no code with the programs in `../figures`, `../kam` and `../global`; only `a39_proofs2.py` uses two files of
`../kam` (`cap_entropy.py` for the stick map and `balljet.py` for the Birkhoff coefficients), and `a62_new.py` takes the solutions that it
checks from the programs that made them.

The graphs were drawn three times with the same data. The folder `figs_1` holds the first set, for whose colors the programs `a02` to
`a37` were written, and `figs_2` the second one. `a60_newlook.py` compares the second set with the first one, `a61_present.py` the graphs of the
paper with the second one, and `a62_new.py` checks the graphs that the first two sets do not contain.

## What is here

1. `aud.c`, `aud.py`: an event-driven integrator in C (compiled by `aud.py` at the first use) with the stroboscopic map,
   its derivative, the time of the first velocity zero, the regimes, the wall map, the stick map, walls with losses.
2. `orb.py`: the periodic motions with one impact on each wall, solved from the flight equations.
3. `birk.py`: the first Birkhoff coefficient from power series with 45 digits (mpmath).
4. `readfig.py`: reads the plotted data back out of the PDF files in `figs_1` (or in the folder named by the variable
   `AUDIT_FIGS`): curves, marks, pixels, ticks, axes, color scales. The legends below the panels are left out.
5. The checks themselves:

| program | checks |
|---|---|
| `a00_selftest.py` | the integrator against scipy (DOP853) on random motions |
| `a02_phenomenon.py`, `a02b.py`, `a02c.py` | Figure 2 |
| `a03_05.py` | Figures 3 and 5 |
| `a04_chatter.py` | Figure 4 |
| `a07_regimes.py` | Figure 7 |
| `a08_threshold.py` | Figure 8 |
| `a09_14.py` | Figures 9, 10, 11, 13, 14 and Table 2 |
| `a12_plane.py`, `a12b.py` | Figure 12 |
| `a15_twist.py`, `a15b.py` | Figure 15 and Table 4 |
| `a16_17.py`, `a16b.py`, `a17_18.py` | Figures 16, 17 and 20(a) |
| `a18_area.py` | Table 7 and Figure 20(b), (c) (about 15 minutes) |
| `a19_22.py`, `a20_22.py`, `a21d.py` | Figures 23 to 26 |
| `a23_25.py` | Figures 28 and 31 |
| `a24_weak.py` | Figure 30 |
| `a26_deps.py` | the references inside the proofs, for Table 20 |
| `a27_32.py`, `a27b.py`, `a30f.py` | Figures 33, 34, 35, 36, 38 and Table 27 |
| `a33_37.py`, `a35.py` | Figures 39 to 42 |
| `a37_count.py` | Figure 43: a second search, every motion of the list, the sum of the indices (about 6 minutes) |
| `a38_text.py` | numbers in the text of Sections 10.1, 10.2, 12.3 and 15.3 |
| `a39_proofs2.py`, `a39_twist.py` | second proofs in ball arithmetic of Theorems 14.1, O.1(a), 12.4(a) to (c), O.2(a) to (c), 8.5(b), 8.6(a) to (c), Propositions L.5 and O.4 and Table 21, with (H1) and (H2) of Lemma L.1 as strict inequalities, with a comparison of the numbers printed in these statements and in Tables 24 and 25 (about 2 minutes; output in `../logs/a39_proofs2.log`) |
| `a_misc.py`, `a_text2.py` | numbers in the text that go with the figures and with Table 32 |
| `atab.py`, `atab1_7.py`, `atab9.py`, `atab11.py` | Tables 1, 3, 21 to 26, 28 and 32 |
| `a60_newlook.py` | the second set of graphs against the first one: curves, marks, clouds of points and maps, panel by panel in the coordinates of the data |
| `a61_present.py` | the same for the graphs of the paper (`../../figs`, or `../figures/figs`) and the second set |
| `a62_new.py` | Figures 8, 18, 21, 26, 27, 22, 19, 32: orbits, life times, periodic motions and curves, computed again with the integrator of this folder |

The folder `logs` holds what the programs printed. The curves of the second set agree with those of the first one to within 0.2 pt on the
page, and curves, points and marks of the paper with those of the second set to within 0.5 pt. Six marks of the first graphs are words with arrows in the later ones
(Figures 24(d), (e) and 40(b)), and Figure 43 shows all 436 amplitudes of the search instead of 88. Three panels show more orbits than
before: Figures 8(b), (d), 15(c) and 26(a). Figure 16(b) shows 60 of the 400 rotation numbers as circles. In `a18_area.py` the
variable `SKIP=1` leaves out Table 7, which takes most of the time. "Off by a, b pt" gives the largest distance
between a drawn and a recomputed curve on the paper, first from the vertices of the drawn curve, then from the points of the
recomputed one (1 pt is 0.35 mm).

## How to run

    python3 a23_25.py

in this folder. Needed: Python 3 with numpy, scipy, mpmath and PyMuPDF, and gcc; `a39_proofs2.py` needs python-flint and the
folder `kam` beside this one. Some checks read data of the figure
programs in `../figures/data`; files larger than one megabyte are not in the package and are made by the figure programs.
`a16_17.py` must run before `a17_18.py`, `a12_plane.py` before `a12b.py`, `a19_22.py` before `a20_22.py`, `a33_37.py`,
`a_misc.py` and `a_text2.py`, and `a27b.py` before `a30f.py`, because they pass data on in the folder `tmp`.
