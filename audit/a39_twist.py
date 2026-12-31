"""Second proofs of the enclosures of Theorems 8.5 (b) and 8.6 and of the table of Appendix F, in ball arithmetic with 300 bits.
The table was made with validated_twist.py (mpmath intervals); here the coefficients are computed with the library balljet.py and the
functions of cap_twist2.py (folder kam), which were written independently."""

from flint import arb, fmpq, ctx


def main():
    ctx.prec = 300
    import cap_twist2 as ct

    PI = arb.pi()
    V = lambda q: q.v if hasattr(q, "v") else q
    print("Theorems 8.5 (b) and 8.6, table of Appendix F: ball arithmetic with %d bits" % ctx.prec)

    def S1(b, k, G=False):
        b, k = arb(b), arb(k)
        f = (PI * b / 2).asin()
        C = f.cos()
        W = (k + 2 * C) / PI
        if not G:
            return ct.birkhoff5(ct.reduced_map_jet(b, k, f, W))
        o = {"phi": f, "W": W, "delta": PI}
        return ct.birkhoff5(ct.return_map_jet(b, k, o))

    rows = [
        ("S1, reduced map", "0.50", "2", "2.66101784174338", "-36.1632730676"),
        ("S1, reduced map", "0.55", "2", "2.28208031447704", "-30.8325657055"),
        ("S1, reduced map", "0.60", "2", "1.80934774145662", "-7.0775939841"),
        ("S1, reduced map", "0.45", "3.5", "2.00478579673855", "2.49116976851"),
        ("S1, reduced map", "0.20", "8", "1.51734677624410", "-0.058745960525"),
        ("A, return map", "0.42", "2", "1.49174469525928", "-89.1856963519"),
        ("A, return map", "0.44", "2", "1.11292774887072", "-170.126692965"),
        ("A, return map", "0.3998", "2", "1.80593596532568", "1.83357393285"),
        ("A, return map", "0.40", "2", "1.80302138035850", "0.226955954073"),
        ("A, return map", "0.40003", "2", "1.80258393257852", "-0.0114023059731"),
        ("A, return map", "0.4002", "2", "1.80010377375307", "-1.34938643347"),
        ("S1, return map", "0.50", "2", "0.96114962369283", "72.3265461351"),
    ]
    for nm, b, k, th, b1 in rows:
        if nm[0] == "A":
            r, m, ok, rho = ct.coefficients_A(arb(b), arb(k), 1e-6)
            assert ok and m[0] > 0 and m[1] > 0
        else:
            r = S1(b, k, nm.endswith("return map"))
        T, B = V(r["theta"]), V(r["b1"])
        hu = lambda s: arb(5) * arb(10) ** (-len(s.split(".")[1]) - 1)
        inT, inB = abs(T - arb(th)) <= hu(th) * arb("1.000001"), abs(B - arb(b1)) <= hu(b1) * arb("1.000001")
        print(
            "  %-16s (%s, %s): theta = %s, b1 = %s; radii %.0e, %.0e; the printed digits %s"
            % (
                nm,
                b,
                k,
                T.str(16, radius=False),
                B.str(14, radius=False),
                float(T.rad()),
                float(B.rad()),
                "agree" if inT and inB else "DO NOT AGREE",
            )
        )
        assert inT and inB
    # Theorem 8.6 (c): the motion A is zero-free and elliptic for 0.4 <= beta <= 0.4002
    n = 400
    lo = hi = None
    sp = None
    for i in range(n):
        a, z = fmpq(4, 10) + fmpq(2 * i, 10000 * n), fmpq(4, 10) + fmpq(2 * (i + 1), 10000 * n)
        be = arb(a).union(arb(z))
        r, m, ok, rho = ct.coefficients_A(be, arb(2), 1e-5)
        assert ok and m[0] > 0 and m[1] > 0
        c = V(r["cos"])
        lo = c.lower() if lo is None else min(lo, c.lower(), key=float)
        hi = c.upper() if hi is None else max(hi, c.upper(), key=float)
        q = min(float(arb(m[0].lower())), float(arb(m[1].lower())))
        sp = q if sp is None else min(sp, q)
        assert c > arb("-0.23146") and c < arb("-0.22598")
    print(
        "  A for all beta in [0.4, 0.4002] (%d subintervals): %.7f <= cos theta <= %.7f, speed at least %.4f; within the bounds [-0.23146, -0.22598] of the theorem"
        % (n, float(arb(lo)), float(arb(hi)), sp)
    )
    ctx.prec = 200
