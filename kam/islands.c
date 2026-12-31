/* Areas of the sets of states without velocity zero for n flights, for the reduced map g of the symmetric motions
   (phase phi, energy E = W^2/2; g preserves d phi d E).
   usage:  islands grid  beta kappa phi0 phi1 E0 E1 nphi nE nmax       survival area at log-spaced times
           islands well  beta kappa n nmax [twice]                     island near S1: grid n x n on the box of the well
           islands ray   beta kappa nrays nmax                         area by bisection on rays from S1
   compile: gcc -O3 -march=native -o islands islands.c -lm */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static double b, k;
/* one flight in the direction s = +1: returns the flight time, or -1 when the velocity vanishes before the wall */
static inline double flight(double ph, double W, double *W1) {
  double th = 0, sp = sin(ph), cp = cos(ph);
  for (int it = 0; it < 100000; it++) {
    double sa = sin(ph + th), ca = cos(ph + th);
    double u = W - (sa - sp) - b * th, up = -ca - b;
    double d = k - (W * th + (ca - cp) + th * sp - b * th * th / 2);
    if (u <= 0)
      return -1;
    if (d < 0)
      d = 0;
    double q = sqrt(up * up + 2 * u);
    double hu = up >= 0 ? up + q : 2 * u / (q - up);         /* lower bound of the time to a velocity zero */
    double hd = 2 * d / (sqrt(u * u + 2 * (1 + b) * d) + u); /* lower bound of the time to the wall */
    double st = hu < hd ? hu : hd;
    if (st < 1e-15 * (th > 1 ? th : 1) || (hd <= hu && st < 1e-13)) {
      if (hd <= hu) {
        th += (k - (W * th + (ca - cp) + th * sp - b * th * th / 2)) / u;
        *W1 = W - (sin(ph + th) - sp) - b * th;
        return th;
      }
      return -1;
    }
    th += st;
  }
  return -1;
}
/* number of flights without velocity zero, at most nmax; states farther than wmax from the phase of S1 count as lost */
static long life(double ph, double E, long nmax) {
  if (E <= 0)
    return 0;
  double W = sqrt(2 * E), W1;
  for (long i = 0; i < nmax; i++) {
    double th = flight(ph, W, &W1);
    if (th < 0)
      return i;
    ph += th - M_PI;
    W = W1;
    if (fabs(ph) > 40)
      return i;
  }
  return nmax;
}
int main(int argc, char **argv) {
  b = atof(argv[2]);
  k = atof(argv[3]);
  double ps = asin(M_PI * b / 2), W0 = (k + 2 * cos(ps)) / M_PI, E0 = W0 * W0 / 2;
  if (!strcmp(argv[1], "grid")) {
    double p0 = atof(argv[4]), p1 = atof(argv[5]), e0 = atof(argv[6]), e1 = atof(argv[7]);
    int n = atoi(argv[8]), m = atoi(argv[9]);
    long N = atol(argv[10]);
    int K = 0;
    long T[200];
    for (double t = 1; t <= N * 1.0001; t *= pow(10, 0.1)) {
      long q = (long)floor(t + 0.5);
      if (!K || q > T[K - 1])
        T[K++] = q;
    }
    long *c = calloc(K, sizeof(long));
    double bx[4] = {1e9, -1e9, 1e9, -1e9};
    for (int i = 0; i < n; i++)
      for (int j = 0; j < m; j++) {
        double ph = p0 + (p1 - p0) * (i + 0.5) / n, E = e0 + (e1 - e0) * (j + 0.5) / m;
        long l = life(ph, E, N);
        for (int q = 0; q < K; q++)
          if (l >= T[q])
            c[q]++;
        if (l >= N) {
          if (ph < bx[0])
            bx[0] = ph;
          if (ph > bx[1])
            bx[1] = ph;
          if (E < bx[2])
            bx[2] = E;
          if (E > bx[3])
            bx[3] = E;
        }
      }
    double da = (p1 - p0) * (e1 - e0) / ((double)n * m);
    printf("# beta %g kappa %g grid %d x %d box [%g,%g] x [%g,%g]\n", b, k, n, m, p0, p1, e0, e1);
    for (int q = 0; q < K; q++)
      printf("%ld %.6f\n", T[q], c[q] * da);
    printf("# survivors in [%.4f,%.4f] x [%.4f,%.4f]\n", bx[0], bx[1], bx[2], bx[3]);
    return 0;
  }
  /* area of the well of the pendulum: 2 int sqrt(2 (Vmax - V)), scaled to (phi, E) as in the text (computed in area.py)
   */
  if (!strcmp(argv[1], "ray")) {
    int n = atoi(argv[4]);
    long N = atol(argv[5]);
    double A = 0;
    /* scales of the ellipse near S1 in (phi, E): phi ~ 1, E ~ W0 */
    for (int i = 0; i < n; i++) {
      double t = 2 * M_PI * (i + 0.5) / n, cx = cos(t), cy = sin(t) * W0, lo = 0, hi = 0.02;
      while (hi < 40 && life(ps + hi * cx, E0 + hi * cy, N) >= N) {
        lo = hi;
        hi += 0.02;
      }
      for (int q = 0; q < 30; q++) {
        double m = (lo + hi) / 2;
        if (life(ps + m * cx, E0 + m * cy, N) >= N)
          lo = m;
        else
          hi = m;
      }
      A += lo * lo * W0 / 2 * 2 * M_PI / n;
    }
    printf("%g %g %d %ld %.8f\n", b, k, n, N, A);
    return 0;
  }
  if (!strcmp(argv[1], "well")) {
    int n = atoi(argv[4]);
    long N = atol(argv[5]);
    /* bounding box by a coarse scan with 300 flights */
    double bx[4] = {1e9, -1e9, 1e9, -1e9};
    double ws = 2.2 * sqrt(W0);
    for (int i = 0; i < 300; i++)
      for (int j = 0; j < 300; j++) {
        double ph = ps - 3.5 + 7.0 * (i + 0.5) / 300, W = W0 + 2 * ws * ((j + 0.5) / 300 - 0.5);
        if (W <= 0)
          continue;
        double E = W * W / 2;
        if (life(ph, E, 300) >= 300) {
          if (ph < bx[0])
            bx[0] = ph;
          if (ph > bx[1])
            bx[1] = ph;
          if (E < bx[2])
            bx[2] = E;
          if (E > bx[3])
            bx[3] = E;
        }
      }
    double dp = 0.06, de = (bx[3] - bx[2]) * 0.04;
    bx[0] -= dp;
    bx[1] += dp;
    bx[2] -= de;
    bx[3] += de;
    if (bx[2] < 0)
      bx[2] = 0;
    long c = 0;
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++) {
        double ph = bx[0] + (bx[1] - bx[0]) * (i + 0.5) / n, E = bx[2] + (bx[3] - bx[2]) * (j + 0.5) / n;
        if (life(ph, E, N) >= N)
          c++;
      }
    printf("%g %g %d %ld %.8f\n", b, k, n, N, c * (bx[1] - bx[0]) * (bx[3] - bx[2]) / ((double)n * n));
  }
  return 0;
}
