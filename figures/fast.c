/* fast.c : zero-free motions followed from impact to impact with the reduced map
        phi' = phi + th - pi,   u = W - sin(phi+th) + sin(phi) - b th,   W' = e u,
   where th is the smallest positive root of  kappa = W th + cos(phi+th) - cos(phi) + th sin(phi) - b th^2/2.
   The speed on the flight is W + H(phi) - H(t) with H(y) = sin y + b y, so its smallest value is taken at an end of the
   flight or at the phases y* = pi/2 + arcsin(b) mod 2 pi, and the absence of a velocity zero is decided by explicit
   numbers. */
#include <math.h>
#include <stdlib.h>
#define PI 3.14159265358979323846264338328
#define TP 6.283185307179586476925286766559
/* First contact with the wall ahead, at the distance d, of a particle that moves to the left from the phase f with the
   speed w > 0 (a motion to the right is the same one half a period later).  The distance is D(th) = (w + sin f) th +
   cos(f+th) - cos f - b th^2/2 and the speed u(th) = w + H(f) - H(f+th).  The speed is smallest at the phases y1 = ys +
   2 pi j and largest at y1 - 2 ys, and it decreases in between, so a zero of the speed is found on that interval.
   Returns 0 if the speed vanishes before the contact. */
static inline int hit(double b, double f, double w, double d, double ys, double *th, double *u) {
  double sf = sin(f), cf = cos(f), c1 = w + sf, S = sqrt(1 - b * b), Cs = -b, Hf = sf + b * f, y1, t1, um, lo = 0, hi,
         x, y, F, v, dt;
  int i;
  y1 = ys + TP * ceil((f - ys) / TP);
  t1 = y1 - f;
  um = w + Hf - S - b * y1;
  for (i = 0; i < 10000; i++) {
    if (um > 0) {
      if (c1 * t1 + Cs - cf - 0.5 * b * t1 * t1 >= d) {
        hi = t1;
        break;
      }
      lo = t1;
      t1 += TP;
      um -= TP * b;
    } else {
      double a = t1 - 2 * ys, c = t1;
      int j;
      if (a < lo)
        a = lo;
      x = 0.5 * (a + c); /* zero of the speed in (a, c] */
      for (j = 0; j < 100; j++) {
        v = c1 - sin(f + x) - b * x;
        if (v > 0)
          a = x;
        else
          c = x;
        dt = v / (cos(f + x) + b);
        if (!(x + dt > a && x + dt < c)) {
          x = 0.5 * (a + c);
          if (c - a < 1e-15 * (1 + c))
            break;
          continue;
        }
        x += dt;
        if (fabs(dt) < 1e-9 * x)
          break;
      }
      if (c1 * x + cos(f + x) - cf - 0.5 * b * x * x < d)
        return 0;
      hi = x;
      break;
    }
  }
  x = d / w;
  if (!(x > lo && x < hi))
    x = 0.5 * (lo + hi);
  for (i = 0; i < 100; i++) {
    y = f + x;
    F = c1 * x + cos(y) - cf - 0.5 * b * x * x - d;
    v = c1 - sin(y) - b * x;
    if (F > 0)
      hi = x;
    else
      lo = x;
    dt = -F / v;
    if (!(x + dt >= lo && x + dt <= hi)) {
      x = 0.5 * (lo + hi);
      if (hi - lo < 1e-15 * (1 + hi))
        break;
      continue;
    }
    x += dt;
    if (fabs(dt) < 1e-9 * x)
      break; /* Newton's method: the error is now of the order of the square */
  }
  *th = x;
  *u = c1 - sin(f + x) - b * x;
  return *u > 0;
}
/* one step of the reduced map; ys = pi/2 + arcsin b; returns 0 if the velocity vanishes */
static inline int gstep(double b, double k, double e, double ys, double *phi, double *W) {
  double th, u;
  if (!hit(b, *phi, *W, k, ys, &th, &u))
    return 0;
  *phi += th - PI;
  *W = e * u;
  return 1;
}
/* state (x, v) at t = 0 -> phase and speed of the first departure from the right wall (NaN if the velocity vanishes
 * before) */
void f_first(double b, double k, double e, long n, const double *xv, double *pw) {
  double ys = 0.5 * PI + asin(b);
  long i;
  for (i = 0; i < n; i++) {
    double x = xv[2 * i], v = xv[2 * i + 1], th, u, t = 0;
    int ok = v != 0;
    if (ok && v < 0) {
      ok = hit(b, 0, -v, x + 0.5 * k, ys, &th, &u);
      t = th;
      x = -0.5 * k;
      v = e * u;
    }
    if (ok) {
      ok = hit(b, t + PI, v, 0.5 * k - x, ys, &th, &u);
      t += th;
    }
    pw[2 * i] = ok ? t : NAN;
    pw[2 * i + 1] = ok ? e * u : NAN;
  }
}
/* number of steps (at most N) without velocity zero for a list of pairs (phi, W); last: the pair at the end */
void f_list(double b, double k, double e, long n, const double *pw, long N, long *steps, double *last) {
  double ys = 0.5 * PI + asin(b);
  long i;
#pragma omp parallel for schedule(dynamic, 64)
  for (i = 0; i < n; i++) {
    double p = pw[2 * i], w = pw[2 * i + 1];
    long j;
    for (j = 0; j < N; j++)
      if (!gstep(b, k, e, ys, &p, &w))
        break;
    steps[i] = j;
    if (last) {
      last[2 * i] = p;
      last[2 * i + 1] = w;
    }
  }
}
/* the same, but stop as soon as the pair (taken at every second step, at the right wall) is closer than eps[q] to the
 * pair number q of a list of m pairs */
void f_sinks(double b, double k, double e, long n, const double *pw, long N, int m, const double *att,
             const double *eps, int *res, long *steps, double *last) {
  double ys = 0.5 * PI + asin(b);
  long i;
#pragma omp parallel for schedule(dynamic, 16)
  for (i = 0; i < n; i++) {
    double p = pw[2 * i], w = pw[2 * i + 1];
    long j;
    int r = -2, q;
    for (j = 0; j < N && r == -2; j++) {
      if (!gstep(b, k, e, ys, &p, &w) || !gstep(b, k, e, ys, &p, &w)) {
        r = -1;
        break;
      }
      for (q = 0; q < m; q++) {
        double d = p - att[2 * q];
        d -= TP * floor(d / TP + 0.5);
        if (fabs(d) < eps[q] && fabs(w - att[2 * q + 1]) < eps[q]) {
          r = q;
          break;
        }
      }
    }
    res[i] = r;
    steps[i] = j;
    last[2 * i] = p;
    last[2 * i + 1] = w;
  }
}
/* orbit of g */
long f_orbit(double b, double k, double e, double phi, double W, long N, double *out) {
  double ys = 0.5 * PI + asin(b);
  long j;
  for (j = 0; j < N; j++) {
    if (!gstep(b, k, e, ys, &phi, &W))
      return j;
    if (out) {
      out[2 * j] = phi;
      out[2 * j + 1] = W;
    }
  }
  return N;
}
/* life times under noise: the speed after each impact is multiplied by 1 + sigma xi, xi normal */
static inline unsigned long long rotl(unsigned long long x, int k) { return (x << k) | (x >> (64 - k)); }
void f_noise(double b, double k, double phi, double W, double sigma, long n, long N, unsigned long long seed,
             long *life) {
  double ys = 0.5 * PI + asin(b);
  long i;
#pragma omp parallel for schedule(dynamic, 4)
  for (i = 0; i < n; i++) {
    unsigned long long s[2];
    double p = phi, w = W;
    long j;
    unsigned long long z = seed + 0x9E3779B97F4A7C15ULL * (i + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    s[0] = z ^ (z >> 31);
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    s[1] = z ^ (z >> 31);
    for (j = 0; j < N; j++) {
      double u1, u2, r;
      unsigned long long a, c;
      if (!gstep(b, k, 1.0, ys, &p, &w))
        break;
      a = s[0] + s[1];
      {
        unsigned long long s1 = s[1] ^ s[0];
        s[0] = rotl(s[0], 24) ^ s1 ^ (s1 << 16);
        s[1] = rotl(s1, 37);
      }
      c = s[0] + s[1];
      {
        unsigned long long s1 = s[1] ^ s[0];
        s[0] = rotl(s[0], 24) ^ s1 ^ (s1 << 16);
        s[1] = rotl(s1, 37);
      }
      u1 = ((a >> 11) + 1) * 1.1102230246251565e-16;
      u2 = (c >> 11) * 1.1102230246251565e-16;
      r = sqrt(-2 * log(u1)) * cos(TP * u2);
      w *= 1 + sigma * r;
      if (w <= 0)
        break;
    }
    life[i] = j + 1;
  }
}
