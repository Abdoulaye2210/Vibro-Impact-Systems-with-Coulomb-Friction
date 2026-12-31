/* Largest Lyapunov exponent of the stroboscopic map along orbits with impacts, reversals and sticks.
   Scaled units F = omega = 1: acceleration cos t - beta sgn(v), walls at -kappa/2 and kappa/2.  A tangent vector is
   carried through every event with the exact saltation matrices; it is renormalized once per period. usage: lyapunov
   beta kappa transient periods nstart ;  compile: gcc -O3 -march=native -o lyapunov lyapunov.c -lm */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
static double b, k;
typedef struct {
  double t, x, v, dx, dv;
  long imp, rev, stick;
  double vmin;
} St;
/* moves the state to the next event before the time tf, or to tf */
static void step(St *q, double tf) {
  double a = acos(b);
  if (q->v == 0) {
    double c = cos(q->t), at_r = q->x >= k / 2 - 1e-14, at_l = q->x <= -k / 2 + 1e-14;
    double push = c > b ? 1 : (c < -b ? -1 : 0);
    if (push == 0 || (push > 0 && at_r) ||
        (push < 0 && at_l)) { /* rest until the force overcomes the friction inward */
      double n = floor((q->t + a) / (2 * M_PI)), best = 1e300;
      for (int j = 0; j < 3; j++) {
        double r = (n + j) * 2 * M_PI - a, l = (n + j) * 2 * M_PI + M_PI - a;
        if (!at_r && r > q->t + 1e-13 && r < best)
          best = r;
        if (!at_l && l > q->t + 1e-13 && l < best)
          best = l;
        l -= 2 * M_PI;
        if (!at_l && l > q->t + 1e-13 && l < best)
          best = l;
      }
      q->dv = 0;
      q->stick++;
      if (best > tf) {
        q->t = tf;
        return;
      }
      q->t = best;
      q->v = 0;
      q->x = q->x;
      q->v = cos(best) > 0 ? 1e-300 : -1e-300;
      q->stick += 0;
    } else
      q->v = push * 1e-300;
  }
  double s = q->v > 0 ? 1 : -1, u0 = fabs(q->v), t0 = q->t, st0 = sin(t0), ct0 = cos(t0), D = k / 2 - s * q->x, th = 0,
         u = u0;
  int start = u0 < 1e-200;
  if (D < 0)
    D = 0;
  for (int it = 0; it < 200000; it++) {
    double c = cos(t0 + th), sn = sin(t0 + th), up = s * c - b;
    u = u0 + s * (sn - st0) - b * th;
    double d = D - (u0 * th - s * (c - ct0) - s * st0 * th - b * th * th / 2);
    if (d < 0)
      d = 0;
    double hu, hd;
    if (start && th == 0)
      hu = up > 0 ? 2 * up : 1e-9; /* leaves a rest: speed up h - h^2/2 > 0 */
    else {
      if (u < 0)
        u = 0;
      double r = sqrt(up * up + 2 * u);
      hu = up >= 0 ? up + r : 2 * u / (r - up);
    }
    hd = 2 * d / (sqrt(u * u + 2 * (1 + b) * d) + u);
    if (!(hd >= 0))
      hd = 1e300;
    double h = hu < hd ? hu : hd;
    if (t0 + th + h >= tf) {
      th = tf - t0;
      u = u0 + s * (sin(tf) - st0) - b * th;
      q->x += s * (u0 * th - s * (cos(tf) - ct0) - s * st0 * th - b * th * th / 2);
      q->v = s * u;
      q->t = tf;
      q->dx += th * q->dv;
      return;
    }
    if (h < 1e-14 && !(start && th == 0)) {
      q->dx += th * q->dv;
      q->t = t0 + th;
      if (hd <= hu) { /* impact */
        double vm = s * u;
        q->x = s * k / 2;
        q->imp++;
        if (u < q->vmin)
          q->vmin = u;
        double dx = q->dx;
        q->dx = -dx;
        q->dv = -q->dv + 2 * cos(q->t) * dx / vm;
        q->v = -vm;
        if (u < 1e-12) {
          q->v = 0;
          q->dv = 0;
        }
      } else {
        q->x += s * (u0 * th - s * (cos(q->t) - ct0) - s * st0 * th - b * th * th / 2);
        double cc = cos(q->t);
        if (fabs(cc) > b) {
          double am = cc - b * s, ap = cc + b * s;
          q->dv *= ap / am;
          q->rev++;
          q->v = (cc > 0 ? 1 : -1) * 1e-300;
        } else {
          q->v = 0;
          q->dv = 0;
        }
      }
      return;
    }
    th += h;
  }
  fprintf(stderr, "no event found\n");
  exit(1);
}
int main(int argc, char **argv) {
  b = atof(argv[1]);
  k = atof(argv[2]);
  long tr = atol(argv[3]), N = atol(argv[4]);
  int M = atoi(argv[5]);
  double sum = 0, sq = 0;
  for (int m = 0; m < M; m++) {
    St q = {0,
            m ? k * (fmod(m * 0.6180339887498949, 1.0) - 0.5) : 0.0,
            m ? 2 * (fmod(m * 0.7548776662466927, 1.0) - 0.5) : 0.0,
            1,
            0.3,
            0,
            0,
            0,
            1e9};
    double L = 0;
    long z = 0;
    for (long n = 0; n < tr + N; n++) {
      if (n == tr) {
        q.imp = q.rev = q.stick = 0;
        q.vmin = 1e9;
      }
      while (q.t < 2 * M_PI)
        step(&q, 2 * M_PI);
      q.t = 0;
      double r = hypot(q.dx, q.dv);
      if (r == 0) {
        z++;
        q.dx = 1;
        q.dv = 0.3;
      } else {
        if (n >= tr)
          L += log(r);
        q.dx /= r;
        q.dv /= r;
      }
    }
    L /= N;
    sum += L;
    sq += L * L;
    printf("start %d: exponent %.4f per period; %.2f impacts, %.3f reversals, %.4f rests per period; smallest impact "
           "speed %.1e; tangent vector lost %ld times\n",
           m, L, (double)q.imp / N, (double)q.rev / N, (double)q.stick / N, q.vmin, z);
  }
  printf("beta %g kappa %g: mean %.4f, standard deviation %.4f over %d orbits of %ld periods\n", b, k, sum / M,
         sqrt(fmax(sq / M - sum * sum / M / M, 0)), M, N);
  return 0;
}
