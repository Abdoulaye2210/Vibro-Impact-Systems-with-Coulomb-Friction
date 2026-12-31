"""Mean value forms for all intermediate quantities of a computation with dual numbers.

A computation f(x), x a dual number of the module balljet, is run first at the center of a parameter interval, where the value of every
dual number that is created is recorded, and then on the interval: each value v is replaced by its intersection with
v_center + v'(interval) (x - center).  Both contain the true value for every parameter of the interval (mean value theorem).
"""

from flint import arb, acb
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kam"))  # balljet.py
from balljet import Dual


class Tape:
    mode = 0
    vals = []
    pos = 0
    h = arb(0)


def meet(x, y):
    if isinstance(x, acb) or isinstance(y, acb):
        x = acb(x)
        y = acb(y)
        return acb(meet(x.real, y.real), meet(x.imag, y.imag))
    return x.intersection(y) if x.overlaps(y) else y


_init = Dual.__init__


def _taped(self, v, d=0):
    _init(self, v, d)
    if Tape.mode == 1:
        Tape.vals.append(self.v)
    elif Tape.mode == 2:
        c = Tape.vals[Tape.pos]
        Tape.pos += 1
        self.v = meet(self.v, c + self.d * Tape.h)


Dual.__init__ = _taped


def on_interval(f, center, w):
    """f(Dual) on the interval [center - w, center + w]; center exact, w >= 0 exact"""
    Tape.mode = 1
    Tape.vals = []
    try:
        f(center)
        Tape.mode = 2
        Tape.pos = 0
        Tape.h = arb(0, 1) * w
        r = f(center + arb(0, 1) * w)
        if Tape.pos != len(Tape.vals):
            raise ValueError("different sequences of operations")
    finally:
        Tape.mode = 0
    return r
