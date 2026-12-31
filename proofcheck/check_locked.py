"""Theorems 6.1, 7.1 and Propositions 6.4, O.4: fixed points, traces, impact phases and thresholds, 30 digits."""

import mpmath as mp
from flight30 import agree, done, fixed, follow, strobe


def main():
    b, R = mp.mpf("0.4"), mp.mpf(2)
    f = lambda z: strobe(b, R, z)
    print("symmetric motions at (0.4, 2)")
    z, J = fixed(f, ("0.3435", "0.7753"))
    agree("S1, x", z[0], "0.343526059", 9)
    agree("S1, velocity", z[1], "0.775319501", 9)
    agree("S1, trace of D Phi", J[0, 0] + J[1, 1], "3.3754839682", 10)
    t = J[0, 0] + J[1, 1]
    agree("S1, larger multiplier", (t + mp.sqrt(t * t - 4)) / 2, "3.047327584538", 12)
    ev = follow(b, R, 0, *z, 2 * mp.pi)[0]
    agree("S1, phase of the right impact minus arcsin(pi beta/2)", ev[0][1] - mp.asin(mp.pi * b / 2), "0.0", 20)
    agree(
        "S1, speed at the wall minus (kappa + 2 C)/pi",
        ev[0][3] - (R + 2 * mp.sqrt(1 - (mp.pi * b / 2) ** 2)) / mp.pi,
        "0.0",
        20,
    )
    z, J = fixed(f, ("-0.79144782", "0.49792004"))
    agree("S2, x", z[0], "-0.791447820", 9)
    agree("S2, velocity", z[1], "0.497920044", 9)
    agree("S2, trace of D Phi", J[0, 0] + J[1, 1], "1336.04520", 5)
    print("existence curves")
    C, ph = mp.sqrt(1 - (mp.pi * b / 2) ** 2), mp.asin(mp.pi * b / 2)
    k1 = mp.pi * mp.sqrt(1 - b**2) + mp.pi * b * (mp.asin(b) - ph) - 2 * C
    for sign in (1, -1):
        k = k1 + sign * mp.mpf("1e-6")
        e = follow(b, k, ph, k / 2, -(k + 2 * C) / mp.pi, ph + mp.pi + mp.mpf("0.01"))[0]
        assert all(q[0] in ("left", "right") for q in e) == (sign > 0)
    print(
        "   S1 has no velocity zero at kappa_1(0.4) + 1e-6 and one at kappa_1(0.4) - 1e-6, kappa_1(0.4) = %s"
        % mp.nstr(k1, 12)
    )
    print("asymmetric motions at (0.4, 2)")
    z, J = fixed(f, ("0.10028", "0.54194"))
    agree("A, x", z[0], "0.1002798898", 10)
    agree("A, velocity", z[1], "0.5419433068", 10)
    agree("A, trace of D Phi", J[0, 0] + J[1, 1], "-0.460286834574", 12)
    ev = follow(b, R, 0, *z, 2 * mp.pi)[0]
    agree("A, phase of the right impact", ev[0][1], "1.099172910712", 12)
    agree("A, duration of the flight to the left wall", ev[1][1] - ev[0][1], "2.416917530695", 12)
    agree("A, speed after the right impact", ev[0][3], "0.9931060333", 10)
    z, _ = fixed(f, ("0.55916", "1.06697"))
    agree("A', x", z[0], "0.5591632550", 10)
    agree("A', velocity", z[1], "1.0669700269", 10)
    print("three crossings per half period at (0.005, 0.8)")
    b3, R3 = mp.mpf("0.005"), mp.mpf("0.8")

    def half(z):
        y = follow(b3, R3, 0, z[0], z[1], mp.pi)[1]
        return -y[0], -y[1]

    z, J = fixed(half, ("0.25697", "1.17614"))
    agree("z_3, x", z[0], "0.256971804813", 12)
    agree("z_3, velocity", z[1], "1.17613818433", 11)
    t = J[0, 0] + J[1, 1]
    agree("trace of D sigma", t, "0.96496716", 8)
    agree("trace of D Phi", t * t - 2, "-1.0688384", 7)
    for e, p in zip(follow(b3, R3, 0, *z, mp.pi)[0], ("0.11593", "1.02005", "2.30208")):
        agree("impact on the %s wall" % e[0], e[1], p, 5)
    print("orbits of period seven at (0.4, 2)")
    g = lambda z: strobe(b, R, z, 7)
    for name, z0, x, v, tr in (
        ("z_e", ("0.0825558591", "0.5259233977"), "0.08255585914", "0.525923397758", "1.99402"),
        ("z_h", ("0.0669128335", "0.5241424733"), "0.0669128335173", "0.524142473344", "2.00521"),
        ("z_e'", ("0.5552134658", "1.0826121761"), "0.55521346584", "1.08261217608", "1.99402"),
    ):
        z, J = fixed(g, z0)
        agree("%s, x" % name, z[0], x, 11)
        agree("%s, velocity" % name, z[1], v, 11)
        agree("%s, trace of D Phi^7" % name, J[0, 0] + J[1, 1], tr, 5)
    done()


if __name__ == "__main__":
    main()
