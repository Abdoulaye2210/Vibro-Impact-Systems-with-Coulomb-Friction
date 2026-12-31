
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
/* reduced map g: departure phase ph, speed W (scaled units), beta=b, kappa=k.
   returns 1 if the flight to the other wall has no velocity zero; ph,W replaced by the reduced arrival pair; *tau =
   flight time */
static inline double D(double s, double ph, double W, double b) {
  return W * s + cos(ph + s) - cos(ph) + s * sin(ph) - 0.5 * b * s * s;
}
static inline double U(double s, double ph, double W, double b) { return W - sin(ph + s) + sin(ph) - b * s; }
int gstep(double *ph, double *W, double b, double k, double *tau) {
  double a = acos(b), p = *ph, w = *W, s0 = 0, s1;
  if (!(w > 0))
    return 0;
  /* minima of U at p+s = pi-a+2 pi j */
  double first = fmod(M_PI - a - p, 2 * M_PI);
  if (first <= 1e-14)
    first += 2 * M_PI;
  s1 = first;
  for (int it = 0; it < 100000; it++) {
    double u1 = U(s1, p, w, b), d1 = D(s1, p, w, b);
    if (u1 > 0 && d1 < k) {
      s0 = s1;
      s1 += 2 * M_PI;
      continue;
    }
    double lo = s0, hi = s1;
    if (u1 <= 0) { /* zero of U on the decreasing part before s1: maximum of U at p+s=pi+a (mod 2pi) */
      double m = s1 - (2 * M_PI - 2 * a);
      if (m < s0)
        m = s0;
      double x0 = m, x1 = s1;
      if (U(x0, p, w, b) <= 0)
        return 0;
      for (int i = 0; i < 60; i++) {
        double x = 0.5 * (x0 + x1);
        if (U(x, p, w, b) > 0)
          x0 = x;
        else
          x1 = x;
      }
      hi = x0;
      if (D(hi, p, w, b) < k)
        return 0;
    }
    double s = lo + (k - D(lo, p, w, b)) / fmax(U(lo, p, w, b), 1e-3);
    if (!(s > lo && s < hi))
      s = 0.5 * (lo + hi);
    for (int i = 0; i < 200; i++) {
      double f = D(s, p, w, b) - k;
      if (f > 0)
        hi = s;
      else
        lo = s;
      double u = U(s, p, w, b);
      double sn = (u > 1e-12) ? s - f / u : 0.5 * (lo + hi);
      if (!(sn > lo && sn < hi))
        sn = 0.5 * (lo + hi);
      if (fabs(sn - s) < 1e-15 * (1 + fabs(s))) {
        s = sn;
        break;
      }
      s = sn;
    }
    double u = U(s, p, w, b);
    if (!(u > 0))
      return 0;
    *tau = s;
    *ph = p + s - M_PI;
    *W = u;
    return 1;
  }
  return 0;
}
/* number of zero-free flights up to nmax; returns count, accumulates time */
long life(double ph, double W, double b, double k, long nmax, double *time) {
  double t = 0, ta;
  long n;
  for (n = 0; n < nmax; n++) {
    if (!gstep(&ph, &W, b, k, &ta))
      break;
    t += ta;
  }
  if (time)
    *time = t;
  return n;
}
/* grid: phases ph0+(i+.5)dph, energies E0+(j+.5)dE ; out n[], first flight time th[] */
void grid(double ph0, double dph, int np, double E0, double dE, int ne, double b, double k, long nmax, int64_t *out,
          double *th) {
  for (int j = 0; j < ne; j++)
    for (int i = 0; i < np; i++) {
      double ph = ph0 + (i + .5) * dph, W = sqrt(2 * (E0 + (j + .5) * dE)), p = ph, w = W, ta = 0;
      int ok = gstep(&p, &w, b, k, &ta);
      th[(size_t)j * np + i] = ok ? ta : 0;
      out[(size_t)j * np + i] = ok ? 1 + life(p, w, b, k, nmax - 1, NULL) : 0;
    }
}
void orbit(double ph, double W, double b, double k, long n, double *o) {
  double ta;
  for (long i = 0; i < n; i++) {
    o[3 * i] = ph;
    o[3 * i + 1] = W;
    if (!gstep(&ph, &W, b, k, &ta)) {
      for (long j = i + 1; j < n; j++) {
        o[3 * j] = NAN;
        o[3 * j + 1] = NAN;
        o[3 * j + 2] = NAN;
      }
      o[3 * i + 2] = NAN;
      return;
    }
    o[3 * i + 2] = ta;
  }
}
