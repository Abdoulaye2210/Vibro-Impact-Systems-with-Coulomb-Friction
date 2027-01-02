# Computer-assisted proofs for the homoclinic orbits and for the stick map (folder cap)

The programs of this folder prove statements about the exact system in ball arithmetic with 200 bits (Arb, through python-flint). They
certify the times and the types of all events of the motions involved, as Appendix N describes. Every printed bound is
rounded outward. The units are $`F = \omega = 1`$.

    bash run_all_proofs.sh          runs ../validated_twist.py and all proofs of this folder, writes the logs to ../logs

## Proofs

| statement | program | log in `../logs` |
|---|---|---|
| Theorem 14.1, Propositions L.5 and L.6 | `cap_homoclinic.py` | `cap_homoclinic.log` |
| Theorem O.1, eleven points of Table 24 | `cap_homoclinic_param.py beta kappa s_* eps` | `cap_homoclinic_b0.38_k2.1.log` and so on |
| Theorem 12.4 | `cap_stick.py` | `cap_stick.log` |
| Theorem O.2, six points of Table 25 | `cap_stick_param.py beta kappa` | `cap_stick_b0.38_k2.1.log` and so on |
| Proposition O.4 | `cap_chain27.py` | `cap_chain27.log` |
| Proposition 6.4 | `cap_three_crossings.py` | `cap_three_crossings.log` |

## Modules

1. `vmap.py`: validated evaluation of the stroboscopic map and of its derivative on a box of initial states without velocity zero, with the
   Krawczyk test for periodic points.
2. `vstick.py`: validated evaluation of the stick map and of its derivative on an interval of release positions.
3. `fmtexact.py`: rounds the end points of a ball outward to a given number of decimals in exact arithmetic.
4. `hom_orbit.py`: builds the chain of parallelograms along a homoclinic orbit. Run alone it writes `hom_chain.npz`, the exact data of the
   chain at the reference point: the matrix `P` of the eigenvectors, the number `s_star`, the `centers` and the `columns` of the twelve
   parallelograms of Table 23.

## Searches in floating point

These programs find the starting numbers of the proofs. No proof depends on how they were found.

1. `hom_float.py`: homoclinic orbits of S1 on the unstable eigenline.
2. `stick_float.py`: interval, critical point, fixed point and periodic orbits of the stick map.
3. `chain27_float.py`: the orbits of period seven near A and A'.
4. `explore_params.py`, `explore_stick.py`, `explore_stick2.py`: which parameter points are suited for the proofs.

Second proofs of all these statements, written separately, are in `../audit/a39_proofs2.py` and `../proofs2/stick2.py`.
