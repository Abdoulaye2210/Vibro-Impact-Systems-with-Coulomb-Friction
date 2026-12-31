"""Printing of certified bounds.

The end points of a ball are exact binary numbers.  They are turned into fractions and rounded outward to the given number of
decimals with integer arithmetic, so that a printed interval contains the enclosure that was computed."""

from fractions import Fraction

from flint import arb


def fraction(x):
    """exact value of a ball of radius zero"""
    m, e = x.man_exp()
    m, e = int(m), int(e)
    return Fraction(m * 2**e) if e >= 0 else Fraction(m, 2**-e)


def dec(n, digits):
    """the number n / 10^digits as a string"""
    s = "-" if n < 0 else ""
    q = str(abs(n)).rjust(digits + 1, "0")
    return s + (q[:-digits] + "." + q[-digits:] if digits else q)


def down(x, digits):
    """largest decimal with so many digits after the point that is at most the lower end of the ball x"""
    v = fraction(x.lower()) * 10**digits
    return dec(v.numerator // v.denominator, digits)


def up(x, digits):
    """smallest decimal that is at least the upper end of x"""
    v = fraction(x.upper()) * 10**digits
    return dec(-((-v.numerator) // v.denominator), digits)


def interval(x, digits):
    return "[%s, %s]" % (down(x, digits), up(x, digits))


def rounded(x, digits):
    """the printed interval as a ball, which contains x and every number between the two decimals"""
    return arb(down(x, digits)).union(arb(up(x, digits)))


def nearest(x, digits):
    """the decimal closest to all numbers of the ball x"""
    a, b = (round(fraction(q) * 10**digits) for q in (x.lower(), x.upper()))
    if a != b:
        raise ValueError("the ball is too wide for %d decimals" % digits)
    return dec(a, digits)


def common(x, digits=60):
    """the decimal digits that all numbers of the ball x share"""
    a, b = down(x, digits), up(x, digits)
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a[:n]
