/* Two particles of different masses between the walls: number of periods until
   the first velocity zero.

   Scaled units: amplitude and frequency of the drive one, walls at +-kappa/2.
   Left particle: mass 1 + mu, right particle: mass 1 - mu.
   law 0: friction forces proportional to the masses, decelerations beta, beta.
   law 1: equal friction forces, decelerations beta/(1+mu), beta/(1-mu).
   Flights are evaluated with the exact formulas; events are bracketed on a
   grid of step STEP and refined by Newton's method with bisection.
   Build: cc -O2 -shared -fPIC -o pair_life.so pair_life.c -lm               */
#include <math.h>

#define STEP 0.04
#define TWO_PI 6.283185307179586476925287

typedef struct {
  double x1, v1, x2, v2;
} State;

static void move(const State *z, double s0, double c0, double tau, double s, double c, double b1, double b2, State *y) {
  y->v1 = z->v1 + s - s0 - b1 * tau;
  y->v2 = z->v2 + s - s0 - b2 * tau;
  y->x1 = z->x1 + (z->v1 - s0) * tau + c0 - c - 0.5 * b1 * tau * tau;
  y->x2 = z->x2 + (z->v2 - s0) * tau + c0 - c - 0.5 * b2 * tau * tau;
}

/* one period from the phase 0; returns 0 if a velocity vanishes */
static int period(State *z, double mu, double half, double f1, double f2) {
  double t = 0, rs = STEP;
  int guard = 0;
  while (t < TWO_PI) {
    double b1 = z->v1 > 0 ? f1 : -f1, b2 = z->v2 > 0 ? f2 : -f2;
    double s0 = sin(t), c0 = cos(t), prev = 0;
    State y;
    int hit = 0;
    double tau = 0;
    if (++guard > 200)
      return 0;
    for (;;) {
      double next = tau + rs;
      if (t + next > TWO_PI)
        next = TWO_PI - t;
      move(z, s0, c0, next, sin(t + next), cos(t + next), b1, b2, &y);
      if (y.x1 < -half || y.x2 > half || y.x1 > y.x2 || y.v1 * z->v1 <= 0 || y.v2 * z->v2 <= 0) {
        prev = tau;
        tau = next;
        hit = 1;
        break;
      }
      tau = next;
      if (t + tau >= TWO_PI)
        break;
    }
    if (!hit) {
      *z = y;
      return 1;
    }
    /* first event in (prev, tau] */
    double best = tau + 1;
    int kind = -1;
    for (int k = 0; k < 5; k++) {
      double g = k == 0   ? y.x1 + half
                 : k == 1 ? half - y.x2
                 : k == 2 ? y.x2 - y.x1
                 : k == 3 ? (z->v1 > 0 ? y.v1 : -y.v1)
                          : (z->v2 > 0 ? y.v2 : -y.v2);
      if (g > 0)
        continue;
      double lo = prev, hi = tau, m = 0.5 * (lo + hi);
      for (int it = 0; it < 80; it++) {
        State w;
        move(z, s0, c0, m, sin(t + m), cos(t + m), b1, b2, &w);
        double ct = cos(t + m), h, d;
        if (k == 0) {
          h = w.x1 + half;
          d = w.v1;
        } else if (k == 1) {
          h = half - w.x2;
          d = -w.v2;
        } else if (k == 2) {
          h = w.x2 - w.x1;
          d = w.v2 - w.v1;
        } else if (k == 3) {
          double sg = z->v1 > 0 ? 1 : -1;
          h = sg * w.v1;
          d = sg * (ct - b1);
        } else {
          double sg = z->v2 > 0 ? 1 : -1;
          h = sg * w.v2;
          d = sg * (ct - b2);
        }
        if (h > 0)
          lo = m;
        else
          hi = m;
        double nx = m - h / d;
        if (!(nx > lo && nx < hi))
          nx = 0.5 * (lo + hi);
        if (fabs(nx - m) < 1e-15) {
          m = nx;
          break;
        }
        m = nx;
      }
      if (m < best && !(m < 1e-13)) {
        best = m;
        kind = k;
      }
    }
    if (kind < 0) { /* the event at the start of the flight: move on by a small step */
      rs = STEP;
      best = 1e-12;
      move(z, s0, c0, best, sin(t + best), cos(t + best), b1, b2, &y);
      *z = y;
      t += best;
      continue;
    }
    if (kind >= 3)
      return 0;
    move(z, s0, c0, best, sin(t + best), cos(t + best), b1, b2, &y);
    if (kind == 0) {
      y.x1 = -half;
      y.v1 = -y.v1;
    }
    if (kind == 1) {
      y.x2 = half;
      y.v2 = -y.v2;
    }
    if (kind == 2) {
      double v1 = y.v1, v2 = y.v2;
      y.v1 = v2 + mu * (v1 - v2);
      y.v2 = v1 + mu * (v1 - v2);
      y.x1 = y.x2 = 0.5 * (y.x1 + y.x2);
    }
    *z = y;
    t += best;
  }
  return 1;
}

int life(double *z, double mu, double beta, double kappa, int law, int nmax) {
  State s = {z[0], z[1], z[2], z[3]};
  double f1 = law ? beta / (1 + mu) : beta, f2 = law ? beta / (1 - mu) : beta;
  int n = 0;
  while (n < nmax && period(&s, mu, 0.5 * kappa, f1, f2))
    n++;
  z[0] = s.x1;
  z[1] = s.v1;
  z[2] = s.x2;
  z[3] = s.v2;
  return n;
}

/* the orbit of one state: out holds 4*nmax numbers */
int orbit(double *z, double mu, double beta, double kappa, int law, int nmax, double *out) {
  State s = {z[0], z[1], z[2], z[3]};
  double f1 = law ? beta / (1 + mu) : beta, f2 = law ? beta / (1 - mu) : beta;
  int n = 0;
  while (n < nmax && period(&s, mu, 0.5 * kappa, f1, f2)) {
    out[4 * n] = s.x1;
    out[4 * n + 1] = s.v1;
    out[4 * n + 2] = s.x2;
    out[4 * n + 3] = s.v2;
    n++;
  }
  return n;
}
