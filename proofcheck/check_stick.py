"""Theorems 12.4 and O.2: events, fixed points, multipliers and periodic orbits of the stick map, 30 digits."""

from flight30 import COUNT, agree, done, follow, mp

ROWS = (
    ("0.38", "2.0", "-0.886071", "-0.513632", "-0.800412544544", "-2.165838", 3, "-0.878017161289"),
    ("0.39", "2.0", "-0.821159", "-0.488277", "-0.741250290443", "-2.062065", 3, "-0.821144494362"),
    ("0.40", "2.0", "-0.763929", "-0.438241", "-0.684323137518", "-2.014437", 5, "-0.759164093578"),
    ("0.41", "2.0", "-0.714274", "-0.366859", "-0.629747969286", "-2.018301", 7, "-0.711339936272"),
    ("0.38", "2.1", "-0.844098", "-0.364473", "-0.732563990108", "-2.171505", 3, "-0.844037097528"),
    ("0.39", "2.1", "-0.785754", "-0.325336", "-0.676031715852", "-2.111754", 5, "-0.778207399300"),
)
EVENTS = ["right", "left", "right", "turn", "rest"]


def gamma(b, k, x, n=1, events=None):
    """normalized position of the n-th rest after the release at x at the phase -arccos b"""
    x = mp.mpf(x)
    for _ in range(n):
        ev, (y, _) = follow(b, k, -mp.acos(mp.mpf(b)), x, 0, 60, until_rest=True)
        if events is not None:
            events.append([e[0] for e in ev])
        x = -y if mp.sin(ev[-1][1]) > 0 else y
    return x


def slope(b, k, x, n=1, h=mp.mpf(10) ** -10):
    return (gamma(b, k, x + h, n) - gamma(b, k, x - h, n)) / (2 * h)


def solve(b, k, x, n):
    x = mp.mpf(x)
    for _ in range(8):
        d = (gamma(b, k, x, n) - x) / (slope(b, k, x, n) - 1)
        x -= d
        if abs(d) < mp.mpf(10) ** -22:
            break
    return x


def main():
    for b, k, lo, hi, p, dp, n, y in ROWS:
        print("(%s, %s)" % (b, k))
        x = solve(b, k, p, 1)
        agree("fixed point", x, p, 12)
        agree("Gamma' at the fixed point", slope(b, k, x), dp, 6)
        w = solve(b, k, y, n)
        agree("point of the orbit of period %d" % n, w, y, 12)
        assert abs(gamma(b, k, w) - w) > mp.mpf("1e-3")
        lo, hi = mp.mpf(lo), mp.mpf(hi)
        ev, val = [], []
        for i in range(41):
            val.append(gamma(b, k, lo + (hi - lo) * i / 40, 1, ev))
        assert all(e == EVENTS for e in ev) and min(val) > lo and max(val) < hi
        COUNT[0] += 1
        print("   41 release positions of I: events right, left, right, reversal, rest; all images lie inside I")
    print("the two orbits of period five of the theorem at the reference point")
    for start, pts in (
        ("-0.755883385559", ("-0.470513335898", "-0.671359746148", "-0.708158311739", "-0.628506865982")),
        ("-0.659669548324", ("-0.725802351791", "-0.577127281325", "-0.759164093578", "-0.457532424735")),
    ):
        x = solve("0.40", "2.0", start, 5)
        agree("starting point", x, start, 12)
        for q in pts:
            x = gamma("0.40", "2.0", x)
            agree("next point", x, q, 11)
    done()


if __name__ == "__main__":
    main()
