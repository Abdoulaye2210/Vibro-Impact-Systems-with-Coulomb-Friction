/* Life times of the states of the half cylinder 0 <= q < 2 kappa, 0 < u <= V.

   q is the position on the unfolded gap (0 <= q < kappa: moving to the right
   from the left wall, kappa <= q < 2 kappa: moving to the left), u the speed.
   For every point of a grid the program finds the number n of whole periods
   2 pi before the first velocity zero (at most nmax) and counts the points
   with n >= 0, 1, 2, ..., nmax.  Units: amplitude and frequency of the drive
   one, friction b.  Flights are exact, events by Newton's method.
   Build: cc -O2 -shared -fPIC -o lifetimes.so lifetimes.c -lm              */
#include <math.h>

#define TWO_PI 6.283185307179586476925287

/* flight of length d from the phase p with the speed w, force in the direction
   of motion sg*cos t; returns the duration, -1 - (time of the zero) if the
   velocity vanishes before the distance d is covered */
static double flight(double p, double *w, double sg, double b, double d) {
  double s0 = sin(p), c0 = cos(p), lo = 0, hi, s = 0, u;
  const double h = 0.06;
  for (;;) {
    s += h;
    u = *w + sg * (sin(p + s) - s0) - b * s;
    if (u <= 0) { /* zero of the speed in (lo, s) */
      double a = lo, e = s;
      for (int i = 0; i < 60; i++) {
        double m = 0.5 * (a + e);
        if (*w + sg * (sin(p + m) - s0) - b * m > 0)
          a = m;
        else
          e = m;
      }
      double x = *w * a + sg * (c0 - cos(p + a) - s0 * a) - 0.5 * b * a * a;
      if (x < d)
        return -1 - a;
      hi = a;
      s = 0.5 * (lo + a);
      break;
    }
    if (*w * s + sg * (c0 - cos(p + s) - s0 * s) - 0.5 * b * s * s >= d) {
      hi = s;
      break;
    }
    lo = s;
  }
  for (int i = 0; i < 80; i++) {
    double f = *w * s + sg * (c0 - cos(p + s) - s0 * s) - 0.5 * b * s * s - d;
    u = *w + sg * (sin(p + s) - s0) - b * s;
    if (f > 0)
      hi = s;
    else
      lo = s;
    double n = s - f / u;
    if (!(n > lo && n < hi))
      n = 0.5 * (lo + hi);
    if (fabs(n - s) < 1e-15) {
      s = n;
      break;
    }
    s = n;
  }
  u = *w + sg * (sin(p + s) - s0) - b * s;
  if (u <= 0)
    return -1 - s;
  *w = u;
  return s;
}

long life(double q, double w, double b, double k, long nmax) {
  double t = 0, sg = q < k ? 1.0 : -1.0, d = q < k ? k - q : 2 * k - q;
  long n = 0; /* whole periods that have passed */
  for (;;) {
    double r = flight(t, &w, sg, b, d);
    if (r < 0) {
      t += -1 - r;
      while (t >= TWO_PI) {
        t -= TWO_PI;
        n++;
      }
      return n < nmax ? n : nmax;
    }
    t += r;
    while (t >= TWO_PI) {
      t -= TWO_PI;
      n++;
    }
    if (n >= nmax)
      return nmax;
    sg = -sg;
    d = k;
  }
}

/* cnt[n] = number of grid points whose motion is free of velocity zeros for exactly n whole periods (n < nmax) or for
   at least nmax periods (n = nmax) */
void grid(double b, double k, double V, int nq, int j0, int j1, int nu, long nmax, double *cnt) {
  for (int j = j0; j < j1; j++)
    for (int i = 0; i < nq; i++) {
      double q = 2 * k * (i + 0.5) / nq, u = V * (j + 0.5) / nu;
      cnt[life(q, u, b, k, nmax)] += 1;
    }
}
