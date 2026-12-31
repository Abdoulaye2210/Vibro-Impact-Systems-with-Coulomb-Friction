/* vio.c : exact event-driven integrator of the forced vibro-impact oscillator with Coulomb friction,

       x'' in cos t - b Sgn(x'),   |x| <= h,    x' -> -e x' at the walls x = -h and x = h,

   in the scaled variables of the paper (F = omega = 1, friction b = beta, gap 2h = kappa, restitution e).
   Written from the equations of motion only.

   A flight is explicit.  Between two events the velocity is
        V(tau) = v0 + sin(t0+tau) - sin(t0) - s b tau,        s = sign of the velocity,
   and the position is measured from one of the walls, x = ref*h + y, so that the small excursions of a chatter keep
   their full relative precision.  The velocity is monotone between the phases at which cos t = s b; on each such piece
   a zero of V is unique, and so is a wall contact, because the position is monotone as long as V has no zero. Zeros are
   found by Newton's method inside a bracket.

   Events: 1 impact on the right wall, 2 impact on the left wall, 3 reversal of the velocity in the gap,
           4 beginning of a rest in the gap, 5 end of a rest in the gap, 6 beginning of a rest on a wall (after a
   chatter), 7 end of a rest on a wall, 8 zero of the velocity without reversal. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#define TP 6.283185307179586476925286766559
#define PI 3.14159265358979323846264338328
#define WREST 1e-13

typedef struct {
  double b, h, e, a;
} par; /* friction, half gap, restitution, a = arccos b */
typedef struct {
  double t, y, v;
  int ref, s, mode;
} st; /* mode 0 flight, 1 rest in the gap, 2 rest on the right wall, 3 on the left */

static double smt(double u) /* sin u - u */
{
  double w = u * u;
  if (w < 0.09)
    return -u * w / 6 * (1 - w / 20 * (1 - w / 42 * (1 - w / 72 * (1 - w / 110 * (1 - w / 156)))));
  return sin(u) - u;
}
static double dV(double t0, double tau) { return 2 * cos(t0 + 0.5 * tau) * sin(0.5 * tau); }
static double dX(double t0, double tau) {
  double q = sin(0.5 * tau);
  return 2 * cos(t0) * q * q + sin(t0) * smt(tau);
}
static double Vel(const st *q, double tau, double b) { return q->v + dV(q->t, tau) - q->s * b * tau; }
static double Pos(const st *q, double tau, double b) {
  return q->y + q->v * tau + dX(q->t, tau) - 0.5 * q->s * b * tau * tau;
}
static double nextphase(double t, double ph) /* smallest ph + 2 pi k > t */
{
  double k = floor((t - ph) / TP) + 1, r = ph + TP * k;
  if (r - t < 1e-13)
    r += TP;
  return r;
}

static par mkpar(double b, double kappa, double e) {
  par p;
  p.b = b;
  p.h = 0.5 * kappa;
  p.e = e;
  p.a = acos(b);
  return p;
}

static double root(const st *q, double b, double target, int what, double lo, double hi)
/* the zero in [lo,hi] of f = s*(quantity - target), quantity = velocity (what 0) or position (what 1); f changes sign
   on the bracket */
{
  double flo = what ? q->s * (Pos(q, lo, b) - target) : q->s * (Vel(q, lo, b) - target);
  double sg = (flo < 0 || (flo == 0 && what)) ? 1 : -1, x = hi, f, d, dx; /* sg*f increases */
  int i;
  x = 0.5 * (lo + hi);
  for (i = 0; i < 200; i++) {
    if (what) {
      f = q->s * (Pos(q, x, b) - target);
      d = q->s * Vel(q, x, b);
    } else {
      f = q->s * (Vel(q, x, b) - target);
      d = q->s * (cos(q->t + x) - q->s * b);
    }
    if (sg * f > 0)
      hi = x;
    else
      lo = x;
    if (f == 0)
      return x;
    dx = (d != 0) ? -f / d : 0;
    if (d == 0 || x + dx <= lo || x + dx >= hi) {
      x = 0.5 * (lo + hi);
      if (hi - lo <= 2e-16 * fabs(hi))
        return x;
      continue;
    }
    x += dx;
    if (fabs(dx) <= 1e-9 * fabs(x))
      return x; /* Newton's method: the error is now of the order of the square */
  }
  return x;
}

/* advance to the next event or to tend; returns the event code (0 = tend reached), va = velocity before the event */
static int step(st *q, double tend, const par *p, double *va) {
  double b = p->b, h = p->h, tau, tc, te, lo, c, wall, yw;
  int s, hitwall, side;
  if (q->mode) { /* at rest: wait for the release */
    double tr;
    int dir;
    if (q->mode == 1) {
      double t1 = nextphase(q->t, -p->a), t2 = nextphase(q->t, PI - p->a);
      if (t1 < t2) {
        tr = t1;
        dir = 1;
      } else {
        tr = t2;
        dir = -1;
      }
    } else if (q->mode == 2) {
      tr = nextphase(q->t, PI - p->a);
      dir = -1;
    } else {
      tr = nextphase(q->t, -p->a);
      dir = 1;
    }
    if (tr > tend) {
      q->t = tend;
      return 0;
    }
    c = q->mode;
    q->t = tr;
    q->mode = 0;
    q->s = dir;
    q->v = 0;
    *va = 0;
    return c == 1 ? 5 : 7;
  }
  s = q->s;
  lo = 0;
  wall = s * h;
  yw = (s - q->ref) * h;
  side = s;
  (void)wall;
  for (;;) { /* pieces on which the velocity is monotone */
    double ph1 = s > 0 ? p->a : PI - p->a, t1 = nextphase(q->t + lo, ph1), t2 = nextphase(q->t + lo, -ph1), tz = -1;
    tc = t1 < t2 ? t1 : t2;
    te = tc < tend ? tc : tend;
    tau = te - q->t;
    if (s * Vel(q, tau, b) < 0) {
      tz = root(q, b, 0.0, 0, lo, tau);
      tau = tz;
    }
    hitwall = s * (Pos(q, tau, b) - yw) >= 0;
    if (hitwall) {
      double tw = (s * (Pos(q, lo, b) - yw) >= 0) ? lo : root(q, b, yw, 1, lo, tau), vm = Vel(q, tw, b);
      if (s * vm < 0)
        vm = 0;
      q->t += tw;
      q->ref = side;
      q->y = 0;
      *va = vm;
      q->v = -p->e * vm;
      q->s = -side;
      c = side * cos(q->t);
      if (fabs(q->v) < WREST && c >= -b) {
        q->v = 0;
        q->mode = side > 0 ? 2 : 3;
        return 6;
      }
      return side > 0 ? 1 : 2;
    }
    if (tz >= 0) {
      q->y = Pos(q, tz, b);
      q->t += tz;
      q->v = 0;
      *va = 0;
      c = cos(q->t);
      if (fabs(c) <= b) {
        q->mode = 1;
        return 4;
      }
      if ((c > 0 ? 1 : -1) == s)
        return 8;
      q->s = -s;
      return 3;
    }
    if (te >= tend) {
      double y = Pos(q, tau, b), v = Vel(q, tau, b);
      q->y = y;
      q->v = v;
      q->t = tend;
      return 0;
    }
    lo = tau;
  }
}

static void start_state(st *q, double t, double x, double v, const par *p) {
  q->t = t;
  q->ref = x >= 0 ? 1 : -1;
  q->y = x - q->ref * p->h;
  q->v = v;
  q->mode = 0;
  q->s = v > 0 ? 1 : -1;
  if (v == 0) {
    double c = cos(t);
    if (fabs(q->y) < 1e-15) {
      q->y = 0;
      if (q->ref * c >= -p->b) {
        q->mode = q->ref > 0 ? 2 : 3;
        return;
      }
      q->s = -q->ref;
      return;
    }
    if (fabs(c) <= p->b) {
      q->mode = 1;
      return;
    }
    q->s = c > 0 ? 1 : -1;
  }
}
static double xof(const st *q, const par *p) { return q->ref * p->h + q->y; }

/* tangent map through an event: J <- M J */
static void jac_flight(double *J, double tau) {
  J[0] += tau * J[2];
  J[1] += tau * J[3];
}
static void jac_event(double *J, int ev, double t, double vm, const par *p) {
  double c = cos(t);
  if (ev == 1 || ev == 2) {
    double s = ev == 1 ? 1 : -1, g = ((1 + p->e) * c - (1 - p->e) * p->b * s) / vm, a0 = J[0], a1 = J[1];
    J[0] = -p->e * a0;
    J[1] = -p->e * a1;
    J[2] = g * a0 - p->e * J[2];
    J[3] = g * a1 - p->e * J[3];
  } else if (ev == 3) {
    double k = (fabs(c) - p->b) / (fabs(c) + p->b);
    J[2] *= k;
    J[3] *= k;
  } else if (ev == 4) {
    J[2] = J[3] = 0;
  } else if (ev == 6) {
    J[0] = J[1] = J[2] = J[3] = 0;
  }
}

/* flow from (t0,x,v) to t1.  ev: rows of six numbers (code, t, x, v before, v after, 0); returns the number of events
 */
int vio_flow(double b, double kappa, double e, double t0, double t1, double *x, double *v, double *J, int maxev,
             double *ev) {
  par p = mkpar(b, kappa, e);
  st q;
  int n = 0, k;
  double vm = 0;
  start_state(&q, t0, *x, *v, &p);
  if (J) {
    J[0] = J[3] = 1;
    J[1] = J[2] = 0;
  }
  for (k = 0; k < 2000000; k++) {
    double tb = q.t;
    int rest = q.mode, c = step(&q, t1, &p, &vm);
    if (J) {
      if (!rest)
        jac_flight(J, q.t - tb);
      if (c)
        jac_event(J, c, q.t, vm, &p);
    }
    if (!c)
      break;
    if (ev && n < maxev) {
      double *r = ev + 6 * n;
      r[0] = c;
      r[1] = q.t;
      r[2] = xof(&q, &p);
      r[3] = vm;
      r[4] = q.v;
      r[5] = q.ref * q.y;
    }
    n++;
  }
  *x = xof(&q, &p);
  *v = q.v;
  return n;
}

/* states at the m increasing times ts (all >= t0) */
void vio_sample(double b, double kappa, double e, double t0, double x, double v, int m, const double *ts, double *xs,
                double *vs) {
  par p = mkpar(b, kappa, e);
  st q;
  int i;
  double vm;
  start_state(&q, t0, x, v, &p);
  for (i = 0; i < m; i++) {
    while (step(&q, ts[i], &p, &vm))
      ;
    xs[i] = xof(&q, &p);
    vs[i] = q.v;
  }
}

/* N iterates of the stroboscopic map; out (may be 0) gets N rows (x,v); returns the time of the first zero of the
   velocity, or -1. If stop is set the iteration ends in the period of the first zero; *done is the number of completed
   periods. */
double vio_strobe(double b, double kappa, double e, double x, double v, long N, double *out, int stop, long *done) {
  par p = mkpar(b, kappa, e);
  st q;
  long k;
  double vm, tz = -1;
  start_state(&q, 0, x, v, &p);
  for (k = 0; k < N; k++) {
    int c;
    while ((c = step(&q, TP, &p, &vm)))
      if (tz < 0 && c >= 3) {
        tz = TP * k + q.t;
        if (stop) {
          *done = k;
          return tz;
        }
      }
    q.t = 0;
    if (out) {
      out[2 * k] = xof(&q, &p);
      out[2 * k + 1] = q.v;
    }
  }
  *done = N;
  return tz;
}

/* one period; returns bit flags: 1 reversal, 2 rest in the gap, 4 rest on a wall, 8 impact, 16 zero without reversal */
static int period(st *q, const par *p, double *tz, double *det) {
  int c, fl = 0;
  double vm;
  *tz = -1;
  while ((c = step(q, TP, p, &vm))) {
    if (c <= 2) {
      fl |= 8;
      if (det)
        *det *= p->e * p->e;
    } else {
      if (*tz < 0)
        *tz = q->t;
      if (c == 3) {
        fl |= 1;
        if (det) {
          double k = fabs(cos(q->t));
          *det *= (k - p->b) / (k + p->b);
        }
      }
      if (c == 4) {
        fl |= 2;
        if (det)
          *det = 0;
      }
      if (c == 6) {
        fl |= 4;
        if (det)
          *det = 0;
      }
      if (c == 8)
        fl |= 16;
    }
  }
  q->t = 0;
  return fl;
}

/* For every state of a list: time of the first zero of the velocity (in units of T; -1 if none in N periods), the flags
   of the first period and the determinant of D Phi there, the final state after Nfate periods (0 = do not follow after
   the first zero), and the flags collected over the last twenty periods. */
void vio_list(double b, double kappa, double e, long n, const double *xv, long N, long Nfate, double *tzero, int *flag1,
              double *det1, double *fin, int *flagend) {
  par p = mkpar(b, kappa, e);
  long i;
#pragma omp parallel for schedule(dynamic, 256)
  for (i = 0; i < n; i++) {
    st q;
    long k, M = N > Nfate ? N : Nfate;
    double tz, first = -1, det = 1;
    int f, fe = 0;
    start_state(&q, 0, xv[2 * i], xv[2 * i + 1], &p);
    for (k = 0; k < M; k++) {
      f = period(&q, &p, &tz, k ? 0 : &det);
      if (k == 0) {
        if (flag1)
          flag1[i] = f;
        if (det1)
          det1[i] = det;
      }
      if (first < 0 && tz >= 0) {
        first = k + tz / TP;
      }
      if (k >= Nfate - 20)
        fe |= f;
      if (first >= 0 && k + 1 >= Nfate)
        break;
      if (k + 1 >= N && first < 0 && k + 1 >= Nfate)
        break;
    }
    tzero[i] = first;
    if (fin) {
      fin[2 * i] = xof(&q, &p);
      fin[2 * i + 1] = q.v;
    }
    if (flagend)
      flagend[i] = fe;
  }
}

/* smaller alignment index after N periods of the zero-free orbits; -1 if a zero of the velocity occurs */
void vio_sali(double b, double kappa, long n, const double *xv, long N, double *sali) {
  par p = mkpar(b, kappa, 1);
  long i;
#pragma omp parallel for schedule(dynamic, 64)
  for (i = 0; i < n; i++) {
    st q;
    long k;
    double J[4] = {1, 0, 0, 1}, vm, a, c, m1, m2;
    int ev, bad = 0;
    start_state(&q, 0, xv[2 * i], xv[2 * i + 1], &p);
    for (k = 0; k < N && !bad; k++) {
      for (;;) {
        double tb = q.t;
        ev = step(&q, TP, &p, &vm);
        jac_flight(J, q.t - tb);
        if (!ev)
          break;
        if (ev >= 3) {
          bad = 1;
          break;
        }
        jac_event(J, ev, q.t, vm, &p);
      }
      q.t = 0;
      a = hypot(J[0], J[2]);
      c = hypot(J[1], J[3]);
      J[0] /= a;
      J[2] /= a;
      J[1] /= c;
      J[3] /= c;
    }
    if (bad) {
      sali[i] = -1;
      continue;
    }
    m1 = hypot(J[0] + J[1], J[2] + J[3]);
    m2 = hypot(J[0] - J[1], J[2] - J[3]);
    sali[i] = m1 < m2 ? m1 : m2;
  }
}

/* the reduced map g: from the right wall at the phase phi with speed W to the left wall, reflected.  Returns 0 if the
 * velocity vanishes. */
int vio_g(double b, double kappa, double *phi, double *W) {
  par p = mkpar(b, kappa, 1);
  st q;
  double vm;
  int c;
  q.t = *phi;
  q.ref = 1;
  q.y = 0;
  q.v = -*W;
  q.s = -1;
  q.mode = 0;
  c = step(&q, *phi + 60, &p, &vm);
  if (c != 2)
    return 0;
  *phi = q.t - PI;
  *W = q.v;
  return 1;
}
/* N steps of g; out (may be 0): rows (phi, W); returns the number of steps done before the velocity vanishes */
long vio_gorbit(double b, double kappa, double phi, double W, long N, double *out) {
  long k;
  for (k = 0; k < N; k++) {
    if (!vio_g(b, kappa, &phi, &W))
      return k;
    if (out) {
      out[2 * k] = phi;
      out[2 * k + 1] = W;
    }
  }
  return N;
}
/* survival of a list of points of the (phi,W) plane during N steps of g */
void vio_glist(double b, double kappa, long n, const double *pw, long N, long *steps) {
  long i;
#pragma omp parallel for schedule(dynamic, 64)
  for (i = 0; i < n; i++)
    steps[i] = vio_gorbit(b, kappa, pw[2 * i], pw[2 * i + 1], N, 0);
}

/* the stick map: release at the position s (rest) at the phase -a to the right; returns the normalized position of the
   next rest; info: number of right impacts, left impacts, reversals before it, time of the rest, 1 if it is a rest on a
   wall */
double vio_stick(double b, double kappa, double s, double *info) {
  par p = mkpar(b, kappa, 1);
  st q;
  double vm;
  int c, k, nr = 0, nl = 0, nv = 0;
  q.t = -p.a;
  q.ref = s >= 0 ? 1 : -1;
  q.y = s - q.ref * p.h;
  q.v = 0;
  q.s = 1;
  q.mode = 0;
  for (k = 0; k < 100000; k++) {
    c = step(&q, 1e6, &p, &vm);
    if (c == 1)
      nr++;
    else if (c == 2)
      nl++;
    else if (c == 3)
      nv++;
    else if (c == 4 || c == 6) {
      double x = xof(&q, &p), tr;
      st r = q;
      step(&r, 1e6, &p, &vm);
      tr = r.t; /* direction of the release */
      (void)tr;
      if (info) {
        info[0] = nr;
        info[1] = nl;
        info[2] = nv;
        info[3] = q.t;
        info[4] = c == 6;
        info[5] = r.t;
      }
      return r.s > 0 ? x : -x;
    }
  }
  return 1e9;
}
void vio_stick_orbit(double b, double kappa, double s, long skip, long N, double *out) {
  long k;
  for (k = 0; k < skip; k++)
    s = vio_stick(b, kappa, s, 0);
  for (k = 0; k < N; k++) {
    s = vio_stick(b, kappa, s, 0);
    out[k] = s;
  }
}

/* walls that lose energy: iterate until the state is closer than eps to one of the m given points (return its index),
   the velocity vanishes (return -1), or N periods are over (return -2, final state in fin) */
void vio_weak(double b, double kappa, double e, long n, const double *xv, long N, int m, const double *att, double eps,
              int *res, double *fin, long *steps) {
  par p = mkpar(b, kappa, e);
  long i;
#pragma omp parallel for schedule(dynamic, 16)
  for (i = 0; i < n; i++) {
    st q;
    long k;
    int c, j, r = -2;
    double vm;
    start_state(&q, 0, xv[2 * i], xv[2 * i + 1], &p);
    for (k = 0; k < N && r == -2; k++) {
      while ((c = step(&q, TP, &p, &vm)))
        if (c >= 3) {
          r = -1;
          break;
        }
      if (r == -1)
        break;
      q.t = 0;
      {
        double x = xof(&q, &p);
        for (j = 0; j < m; j++)
          if (hypot(x - att[2 * j], q.v - att[2 * j + 1]) < eps) {
            r = j;
            break;
          }
      }
    }
    res[i] = r;
    fin[2 * i] = xof(&q, &p);
    fin[2 * i + 1] = q.v;
    steps[i] = k;
  }
}

/* Newton's method for a motion of period 2 pi from n starting states, with the derivative of the flow; ok = 1 if the
 * motion closes up to 1e-10 */
void vio_newton(double b, double kappa, long n, const double *xv, double *out, int *ok) {
  long i;
#pragma omp parallel for schedule(dynamic, 16)
  for (i = 0; i < n; i++) {
    double x = xv[2 * i], v = xv[2 * i + 1], h = 0.5 * kappa, X, V, J[4], s = 1, m = 0, tol;
    int it, bad = 0;
    for (it = 0; it < 40; it++) {
      double A, B, C, D, det, p, q, dx, dv, w;
      X = x;
      V = v;
      vio_flow(b, kappa, 1.0, 0.0, 2 * M_PI, &X, &V, J, 0, NULL);
      A = J[0] - 1;
      B = J[1];
      C = J[2];
      D = J[3] - 1;
      det = A * D - B * C;
      p = X - x;
      q = V - v;
      m = fabs(J[0]) + fabs(J[1]) + fabs(J[2]) + fabs(J[3]);
      if (!(fabs(det) > 1e-12)) {
        bad = 1;
        break;
      }
      dx = (D * p - B * q) / det;
      dv = (A * q - C * p) / det;
      s = fmax(fabs(dx), fabs(dv));
      w = s > 0.3 ? 0.3 / s : 1;
      x -= w * dx;
      v -= w * dv;
      x = x > h ? h : x < -h ? -h : x;
      if (!(fabs(v) < 20)) {
        bad = 1;
        break;
      }
      if (s < 1e-12)
        break;
    }
    X = x;
    V = v;
    if (!bad)
      vio_flow(b, kappa, 1.0, 0.0, 2 * M_PI, &X, &V, NULL, 0, NULL);
    tol = 1e-10 + 1e-14 * m; /* rounding errors of the state are multiplied by the derivative */
    ok[i] = !bad && s < 1e-10 && fabs(X - x) < tol && fabs(V - v) < tol;
    out[2 * i] = x;
    out[2 * i + 1] = v;
  }
}
