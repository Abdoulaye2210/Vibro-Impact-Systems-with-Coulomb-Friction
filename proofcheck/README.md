# Second implementation in 30-digit arithmetic (folder proofcheck)

The programs of this folder compute the numbers of the computer-assisted statements again, without interval arithmetic. The flights are
coded afresh in `flight30.py` with 30 digits (mpmath); no code of the integrator `../vio.py` or of the folder `../cap` is used. Every line of
the output shows the new value beside the printed one.

    bash run_proofcheck.sh          runs the four checks and writes ../logs/proofcheck.log

| program | what it checks |
|---|---|
| `check_locked.py` | Theorems 6.1 and 7.1, Propositions 6.4 and O.4: fixed points, traces, impact phases, thresholds |
| `check_homoclinic.py` | Theorem O.1: the points S1 and the multipliers of Table 24 |
| `check_stick.py` | Theorems 12.4 and O.2: events, fixed points, multipliers and periodic orbits of the stick map |
| `measure_twist.py` | the first Birkhoff coefficient of the motion A from the areas and the rotation numbers of orbits (double precision, no normal form) |
