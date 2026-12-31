/* Mean time that a motion with random kicks stays in an island.

   State: pair (phi, E) of the reduced phase and E = W^2/2 at a departure from a
   wall.  One step is q flights (q = 2 for the island of A, q = 1 for that of
   S1), followed by a kick sigma*Q*xi with a standard normal vector xi and a
   matrix Q of determinant one.  The walk is stopped when the state is outside
   the closed polygon px, py (the last invariant curve that was found).
   Build: cc -O2 -shared -fPIC -o noise.so noise.c -lm                       */
#include <math.h>
#include <stdint.h>

static uint64_t sm[4];
static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t next(void) {
  uint64_t r = rotl(sm[1] * 5, 7) * 9, t = sm[1] << 17;
  sm[2] ^= sm[0];
  sm[3] ^= sm[1];
  sm[1] ^= sm[2];
  sm[0] ^= sm[3];
  sm[2] ^= t;
  sm[3] = rotl(sm[3], 45);
  return r;
}
static double unif(void) { return (next() >> 11) * 0x1.0p-53; }
static void seed(uint64_t s) {
  for (int i = 0; i < 4; i++) {
    s += 0x9e3779b97f4a7c15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    sm[i] = z ^ (z >> 31);
  }
}
static void gauss(double *a, double *b) {
  double u = unif(), v = unif(), r = sqrt(-2 * log(1 - u));
  *a = r * cos(6.283185307179586 * v);
  *b = r * sin(6.283185307179586 * v);
}

/* one flight of the reduced map; 0 if the velocity vanishes */
int flight(double *ph, double *E, double b, double k) {
  if (*E <= 0)
    return 0;
  double W = sqrt(2 * *E), p = *ph, sp = sin(p), cp = cos(p), lo = 0, hi, s = 0, h = 0.05;
  for (;;) {
    s += h;
    double u = W - sin(p + s) + sp - b * s;
    if (u <= 0)
      return 0;
    if (W * s + cos(p + s) - cp + s * sp - 0.5 * b * s * s >= k)
      break;
    lo = s;
  }
  hi = s;
  for (int i = 0; i < 60; i++) {
    double u = W - sin(p + s) + sp - b * s, f = W * s + cos(p + s) - cp + s * sp - 0.5 * b * s * s - k;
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
  double u = W - sin(p + s) + sp - b * s;
  if (u <= 0)
    return 0;
  *ph = p + s - M_PI;
  *E = 0.5 * u * u;
  return 1;
}

int orbit(double ph, double E, double b, double k, int q, int n, double *out) {
  int i;
  for (i = 0; i < n; i++) {
    for (int j = 0; j < q; j++)
      if (!flight(&ph, &E, b, k))
        return i;
    out[2 * i] = ph;
    out[2 * i + 1] = E;
  }
  return i;
}

static int inside(double x, double y, const double *px, const double *py, int m) {
  int c = 0;
  for (int i = 0, j = m - 1; i < m; j = i++)
    if (((py[i] > y) != (py[j] > y)) && (x < (px[j] - px[i]) * (y - py[i]) / (py[j] - py[i]) + px[i]))
      c = !c;
  return c;
}

/* mean and mean square of the exit time over runs walks */
void exit_time(double ph0, double E0, double b, double k, int q, double sigma, const double *Q, const double *px,
               const double *py, int m, int runs, uint64_t s, int identity, double *res) {
  double a1 = 0, a2 = 0;
  seed(s);
  for (int r = 0; r < runs; r++) {
    double p = ph0, E = E0;
    long n = 0;
    for (;;) {
      double x, y;
      int ok = 1;
      if (!identity)
        for (int j = 0; j < q && ok; j++)
          ok = flight(&p, &E, b, k);
      n++;
      if (!ok)
        break;
      gauss(&x, &y);
      p += sigma * (Q[0] * x + Q[1] * y);
      E += sigma * (Q[2] * x + Q[3] * y);
      if (!inside(p, E, px, py, m))
        break;
    }
    a1 += n;
    a2 += (double)n * n;
  }
  res[0] = a1 / runs;
  res[1] = a2 / runs;
}
