/* Integrator written only for the audit.  Between two events the motion is explicit.  The next event is found by
   conservative advancement: with A = F + f the speed cannot vanish before |v|/A, and a wall at distance d cannot be
   reached before the time in which the particle covers d with the largest possible acceleration.  Steps of this length
   never jump over an event. */
#define _GNU_SOURCE
#include <math.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif
typedef struct {
  double F, f, w, l, r, er;
} par;
typedef struct {
  double t, x, v;
  int mode;
} st; /* mode +1, -1: moving right, left; 0: rest in the gap; 2, -2: rest on the right, left wall */
enum { EV_RIGHT = 1, EV_LEFT = 2, EV_REV = 3, EV_REST = 4, EV_WALLREST = 5, EV_RELEASE = 6, EV_END = 0 };
static const double PI = 3.14159265358979323846;
static inline double vel(const par *p, double t0, double v0, int s, double t) {
  return v0 + (p->F / p->w) * (sin(p->w * t) - sin(p->w * t0)) - s * p->f * (t - t0);
}
static inline double pos(const par *p, double t0, double x0, double v0, int s, double t) {
  double d = t - t0;
  return x0 + (v0 - (p->F / p->w) * sin(p->w * t0)) * d - (p->F / (p->w * p->w)) * (cos(p->w * t) - cos(p->w * t0)) -
         0.5 * s * p->f * d * d;
}
/* first time > t at which s*c(t) falls back to f, if s*c(t) > f now */
static double window_end(const par *p, double t, int s) {
  double a = acos(p->f / p->F), ph = p->w * t - (s > 0 ? 0 : PI);
  ph = ph - 2 * PI * floor((ph + PI) / (2 * PI));
  return t + (a - ph) / p->w;
}
static double next_release(const par *p, double t, int which,
                           int *dir) { /* which: 0 any window, +1 only windows to the right, -1 only to the left */
  double a = acos(p->f / p->F), best = 1e300;
  for (int s = -1; s <= 1; s += 2) {
    if (which && which != s)
      continue;
    double ph = p->w * t - (s > 0 ? 0 : PI) + a;
    double k = ceil(ph / (2 * PI) - 1e-13);
    double q = t + (k * 2 * PI - ph) / p->w;
    if (q < best) {
      best = q;
      *dir = s;
    }
  }
  return best;
}
/* a zero of the velocity in the gap: turn back, or rest (also when less than 1e-8 of the window is left) */
static int zero_event(const par *p, st *z) {
  double c = p->F * cos(p->w * z->t);
  z->v = 0;
  if (fabs(c) > p->f) {
    int s = c > 0 ? 1 : -1;
    if (window_end(p, z->t, s) - z->t > 1e-8) {
      z->mode = s;
      return EV_REV;
    }
  }
  z->mode = 0;
  return EV_REST;
}
/* advances z to its next event or to tend, returns the kind of the event.  sin and cos are evaluated once per step. */
static int next_event(const par *p, st *z, double tend) {
  const double w = p->w, A = p->F + fabs(p->f), J = p->F * w, FW = p->F / w, FWW = FW / w;
  if (z->mode == 0 || abs(z->mode) == 2) {
    int dir = 0;
    double q;
    if (z->mode == 0)
      q = next_release(p, z->t, 0, &dir);
    else
      q = next_release(p, z->t, z->mode > 0 ? -1 : 1, &dir);
    if (q >= tend) {
      z->t = tend;
      return EV_END;
    }
    z->t = q;
    z->v = 0;
    z->mode = dir;
    return EV_RELEASE;
  }
  const int s = z->mode;
  const double t0 = z->t, x0 = z->x, v0 = z->v, S0 = sin(w * t0), C0 = cos(w * t0), sf = s * p->f;
  double t = t0, x = x0, v = v0, c = p->F * C0;
#define XV(q, sn, cs)                                                                                                  \
  {                                                                                                                    \
    double d_ = (q) - t0;                                                                                              \
    v = v0 + FW * ((sn) - S0) - sf * d_;                                                                               \
    x = x0 + (v0 - FW * S0) * d_ - FWW * ((cs) - C0) - 0.5 * sf * d_ * d_;                                             \
  }
  for (long it = 0; it < 4000000; it++) {
    double sp = s * v, d = s > 0 ? p->r - x : x - p->l, a = s * c - p->f, dtv, dtw;
    if (sp < 0)
      sp = 0;
    if (d <= 2e-15 * (p->r - p->l) && t > t0) {
      z->t = t;
      z->x = s > 0 ? p->r : p->l;
      z->v = v;
      return s > 0 ? EV_RIGHT : EV_LEFT;
    }
    if (sp < 3e-15 * FW && t > t0 && a <= 0) {
      z->t = t;
      z->x = x;
      return zero_event(p, z);
    }
    if (v0 == 0 && t == t0) {
      dtv = window_end(p, t + 1e-9, s) - t;
      if (dtv < 0 || dtv > 2 * acos(p->f / p->F) / w + 1e-8)
        dtv = 0;
    } /* released or turned: no zero before the window ends */
    else {
      double q = sqrt(a * a + 2 * J * sp);
      dtv = a < 0 ? 2 * sp / (q - a) : (a + q) / J; /* the acceleration changes at most at the rate F w */
      if (a > 0 && dtv < PI / w) {
        double e = window_end(p, t, s) - t;
        if (e > dtv)
          dtv = e;
      }
    }
    dtw = d <= 0 ? 0 : 2 * d / (sp + sqrt(sp * sp + 2 * A * d));
    if (a < 0 && t > t0) {
      double u = -a; /* a certain simple zero of the velocity nearby, and no wall before it */
      if (sp < 0.1 * u * u / J && sp * sp / u < 0.5 * d + 1e-300) {
        double q = t + sp / u;
        for (int k = 0; k < 60; k++) {
          double y = s * vel(p, t0, v0, s, q), g = s * p->F * cos(w * q) - p->f;
          double dq = -y / g;
          q += dq;
          if (fabs(dq) < 1e-15 * (1 + fabs(q)))
            break;
        }
        if (q >= tend) {
          z->x = pos(p, t0, x0, v0, s, tend);
          z->v = vel(p, t0, v0, s, tend);
          z->t = tend;
          return EV_END;
        }
        z->x = pos(p, t0, x0, v0, s, q);
        z->t = q;
        return zero_event(p, z);
      }
    }
    double dt = dtv < dtw ? dtv : dtw;
    if (dt < 2.3e-16 * (1 + fabs(t)))
      dt = 2.3e-16 * (1 + fabs(t));
    int last = t + dt >= tend;
    t = last ? tend : t + dt;
    double sn, cs;
    sincos(w * t, &sn, &cs);
    XV(t, sn, cs);
    c = p->F * cs;
    if (last) {
      z->x = x;
      z->v = v;
      z->t = tend;
      return EV_END;
    }
    if (s * v <= 0 && !(s * c > p->f)) {
      z->t = t;
      z->x = x;
      return zero_event(p, z);
    }
  }
  return -1;
}
/* what happens at the wall: returns 1 if the particle comes to rest there */
static int bounce(const par *p, st *z, int e) {
  int side = e == EV_RIGHT ? 1 : -1;
  double w = p->er * fabs(z->v), c = p->F * cos(p->w * z->t);
  if (w < 1e-10) {
    z->v = 0;
    if (side * c < -p->f) {
      z->mode = -side;
      return 0;
    }
    z->mode = 2 * side;
    return 1;
  }
  z->v = -side * w;
  z->mode = -side;
  return 0;
}
static void start(const par *p, double t, double x, double v, st *z) {
  z->t = t;
  z->x = x;
  z->v = v;
  double c = p->F * cos(p->w * t);
  if (v > 0)
    z->mode = 1;
  else if (v < 0)
    z->mode = -1;
  else
    z->mode = fabs(c) > p->f ? (c > 0 ? 1 : -1) : 0;
  if (x >= p->r && v > 0) {
    z->v = -p->er * v;
    z->mode = -1;
  }
  if (x <= p->l && v < 0) {
    z->v = -p->er * v;
    z->mode = 1;
  }
  if (v == 0 && x >= p->r && c >= -p->f)
    z->mode = 2;
  if (v == 0 && x <= p->l && c <= p->f)
    z->mode = -2;
}
/* event list: rows t, kind, x, v (v before an impact) */
int events(const par *p, double t, double x, double v, double tend, int maxev, double *out) {
  st z;
  start(p, t, x, v, &z);
  int n = 0;
  while (n < maxev) {
    int e = next_event(p, &z, tend);
    if (e < 0)
      return -1;
    out[4 * n] = z.t;
    out[4 * n + 2] = z.x;
    out[4 * n + 3] = z.v;
    out[4 * n + 1] = e;
    n++;
    if (e == EV_END)
      break;
    if (e == EV_RIGHT || e == EV_LEFT) {
      if (bounce(p, &z, e) && n < maxev) {
        out[4 * n] = z.t;
        out[4 * n + 1] = EV_WALLREST;
        out[4 * n + 2] = z.x;
        out[4 * n + 3] = 0;
        n++;
      }
    }
  }
  return n;
}
/* states at t = kT, k = 1..n; returns the number of the period in which the velocity first vanishes (0: never) */
long strobe(const par *p, double x, double v, long n, double *out) {
  double T = 2 * PI / p->w;
  st z;
  start(p, 0, x, v, &z);
  long first = 0;
  for (long k = 1; k <= n; k++) {
    for (;;) {
      int e = next_event(p, &z, T);
      if (e < 0)
        return -1;
      if (e == EV_END)
        break;
      if (e == EV_RIGHT || e == EV_LEFT) {
        if (bounce(p, &z, e) && !first)
          first = k;
      } else if ((e == EV_REV || e == EV_REST) && !first)
        first = k;
    }
    z.t = 0;
    if (out) {
      out[2 * (k - 1)] = z.x;
      out[2 * (k - 1) + 1] = z.v;
    }
  }
  return first;
}
/* time of the first zero of the velocity, in periods; tmax if there is none */
double first_zero(const par *p, double x, double v, double nmax) {
  double T = 2 * PI / p->w;
  st z;
  start(p, 0, x, v, &z);
  if (v == 0)
    return 0;
  double base = 0;
  for (;;) {
    int e = next_event(p, &z, T);
    if (e < 0)
      return -1;
    if (e == EV_END) {
      base += 1;
      if (base >= nmax)
        return nmax;
      z.t = 0;
      continue;
    }
    if (e == EV_RIGHT || e == EV_LEFT) {
      if (bounce(p, &z, e))
        return base + z.t / T;
    } else
      return base + z.t / T;
  }
}
/* what happens in the first period: 0 no zero, 1 only reversals, 2 rest in the gap, 3 rest on a wall after a chatter;
 * factor of the area */
int regime(const par *p, double x, double v, double *det) {
  double T = 2 * PI / p->w;
  st z;
  start(p, 0, x, v, &z);
  int g = 0;
  double D = 1;
  for (;;) {
    int e = next_event(p, &z, T);
    if (e < 0)
      return -1;
    if (e == EV_END)
      break;
    if (e == EV_REV) {
      if (g < 1)
        g = 1;
      double c = fabs(p->F * cos(p->w * z.t));
      D *= (c - p->f) / (c + p->f);
    } else if (e == EV_REST) {
      if (g < 2)
        g = 2;
    } else if (e == EV_RIGHT || e == EV_LEFT) {
      if (bounce(p, &z, e))
        g = 3;
    }
  }
  *det = D;
  return g;
}
void first_zero_many(const par *p, const double *xv, long n, double nmax, double *out) {
#pragma omp parallel for schedule(dynamic, 64)
  for (long i = 0; i < n; i++)
    out[i] = first_zero(p, xv[2 * i], xv[2 * i + 1], nmax);
}
void strobe_many(const par *p, const double *xv, long n, long periods, double *out, double *first) {
#pragma omp parallel for schedule(dynamic, 64)
  for (long i = 0; i < n; i++) {
    double T = 2 * PI / p->w;
    st z;
    start(p, 0, xv[2 * i], xv[2 * i + 1], &z);
    long fz = 0;
    int bad = 0;
    for (long k = 1; k <= periods && !bad; k++) {
      for (;;) {
        int e = next_event(p, &z, T);
        if (e < 0) {
          bad = 1;
          break;
        }
        if (e == EV_END)
          break;
        if (e == EV_RIGHT || e == EV_LEFT) {
          if (bounce(p, &z, e) && !fz)
            fz = k;
        } else if ((e == EV_REV || e == EV_REST) && !fz)
          fz = k;
      }
      z.t = 0;
    }
    out[2 * i] = z.x;
    out[2 * i + 1] = z.v;
    first[i] = bad ? -1 : fz;
  }
}
void regime_many(const par *p, const double *xv, long n, int *g, double *det) {
#pragma omp parallel for schedule(dynamic, 64)
  for (long i = 0; i < n; i++)
    g[i] = regime(p, xv[2 * i], xv[2 * i + 1], det + i);
}
/* position and velocity on a list of times (sorted), for pictures of a motion */
int trace(const par *p, double t0, double x, double v, const double *tt, long n, double *out) {
  st z;
  start(p, t0, x, v, &z);
  long i = 0;
  while (i < n) {
    st a = z;
    double tl = tt[n - 1] + 1e-9;
    int e = next_event(p, &z, tl);
    if (e < 0)
      return -1;
    while (i < n && tt[i] <= z.t + 1e-15) {
      if (a.mode == 1 || a.mode == -1) {
        out[2 * i] = pos(p, a.t, a.x, a.v, a.mode, tt[i]);
        out[2 * i + 1] = vel(p, a.t, a.v, a.mode, tt[i]);
      } else {
        out[2 * i] = a.x;
        out[2 * i + 1] = 0;
      }
      i++;
    }
    if (e == EV_END)
      break;
    if (e == EV_RIGHT || e == EV_LEFT)
      bounce(p, &z, e);
  }
  return 0;
}
/* smaller alignment index after n periods; -1 if the velocity vanishes before; tangent vectors (1,0), (0,1) at the
 * start */
static double sali1(const par *p, double x, double v, long n) {
  double T = 2 * PI / p->w;
  st z;
  start(p, 0, x, v, &z);
  double a[4] = {1, 0, 0, 1};
  if (v == 0)
    return -1;
  for (long k = 0; k < n; k++) {
    for (;;) {
      double t0 = z.t;
      int e = next_event(p, &z, T);
      if (e < 0)
        return -2;
      double dt = z.t - t0;
      a[0] += dt * a[1];
      a[2] += dt * a[3];
      if (e == EV_END)
        break;
      if (e == EV_RIGHT || e == EV_LEFT) {
        double g = 2 * p->F * cos(p->w * z.t) / z.v, q;
        q = a[0];
        a[0] = -q;
        a[1] = g * q - a[1];
        q = a[2];
        a[2] = -q;
        a[3] = g * q - a[3];
        if (bounce(p, &z, e))
          return -1;
      } else
        return -1;
    }
    z.t = 0;
    double m = hypot(a[0], a[1]), l = hypot(a[2], a[3]);
    a[0] /= m;
    a[1] /= m;
    a[2] /= l;
    a[3] /= l;
  }
  double u = hypot(a[0] + a[2], a[1] + a[3]), w = hypot(a[0] - a[2], a[1] - a[3]);
  return u < w ? u : w;
}
void sali_many(const par *p, const double *xv, long n, long periods, double *out) {
#pragma omp parallel for schedule(dynamic, 64)
  for (long i = 0; i < n; i++)
    out[i] = sali1(p, xv[2 * i], xv[2 * i + 1], periods);
}
/* derivative of the period map along a motion without zero of the velocity, from the matrices of the events */
int tangent(const par *p, double x, double v, long n, double *M) {
  double T = 2 * PI / p->w;
  st z;
  start(p, 0, x, v, &z);
  double a[4] = {1, 0, 0, 1};
  for (long k = 0; k < n; k++) {
    for (;;) {
      double t0 = z.t;
      int e = next_event(p, &z, T);
      if (e < 0)
        return -1;
      double dt = z.t - t0;
      a[0] += dt * a[1];
      a[2] += dt * a[3];
      if (e == EV_END)
        break;
      if (e == EV_RIGHT || e == EV_LEFT) {
        double g = 2 * p->F * cos(p->w * z.t) / z.v, q;
        q = a[0];
        a[0] = -q;
        a[1] = g * q - a[1];
        q = a[2];
        a[2] = -q;
        a[3] = g * q - a[3];
        if (bounce(p, &z, e))
          return -1;
      } else
        return -1;
    }
    z.t = 0;
  }
  M[0] = a[0];
  M[1] = a[2];
  M[2] = a[1];
  M[3] = a[3];
  return 0;
}
/* derivative of the period map along any motion that does not come to rest at a wall: a reversal multiplies the
   velocity part by the quotient of the accelerations after and before it, a rest removes the velocity part, the release
   has a fixed time and changes nothing */
int tangent_all(const par *p, double x, double v, double *M) {
  double T = 2 * PI / p->w;
  st z;
  start(p, 0, x, v, &z);
  double a[4] = {1, 0, 0, 1};
  for (;;) {
    double t0 = z.t;
    int resting = z.mode == 0;
    int s = z.mode;
    int e = next_event(p, &z, T);
    if (e < 0)
      return -1;
    double dt = z.t - t0;
    if (!resting) {
      a[0] += dt * a[1];
      a[2] += dt * a[3];
    }
    if (e == EV_END)
      break;
    if (e == EV_RIGHT || e == EV_LEFT) {
      double g = 2 * p->F * cos(p->w * z.t) / z.v, q;
      q = a[0];
      a[0] = -q;
      a[1] = g * q - a[1];
      q = a[2];
      a[2] = -q;
      a[3] = g * q - a[3];
      if (bounce(p, &z, e))
        return -2;
    } else if (e == EV_REV) {
      double c = p->F * cos(p->w * z.t), r = (c + s * p->f) / (c - s * p->f);
      a[1] *= r;
      a[3] *= r;
    } else if (e == EV_REST) {
      a[1] = 0;
      a[3] = 0;
    }
  }
  M[0] = a[0];
  M[1] = a[2];
  M[2] = a[1];
  M[3] = a[3];
  return 0;
}
/* number of impacts without a zero of the velocity, at most n, for the state that leaves the right wall at the phase
 * phi with the speed W; last impact in the reduced variables */
static long wall1(const par *p, double phi, double W, long n, double *last) {
  double T = 2 * PI / p->w;
  st z;
  double t = fmod(phi, T);
  if (t < 0)
    t += T;
  z.t = t;
  z.x = p->r;
  z.v = -W;
  z.mode = -1;
  long c = 0;
  if (last) {
    last[0] = phi;
    last[1] = W;
  }
  double base = phi - t;
  while (c < n) {
    int e = next_event(p, &z, 1e9);
    if (e < 0)
      return -1;
    if (e != EV_RIGHT && e != EV_LEFT)
      return c;
    if (bounce(p, &z, e))
      return c;
    c++;
    if (last) {
      last[0] = base + z.t - c * T / 2;
      last[1] = fabs(z.v);
    }
    if (z.t > 8 * T) {
      z.t -= 8 * T;
      base += 8 * T;
    }
  }
  return c;
}
void wall_many(const par *p, const double *fw, long n, long N, double *out, double *last) {
#pragma omp parallel for schedule(dynamic, 64)
  for (long i = 0; i < n; i++)
    out[i] = wall1(p, fw[2 * i], fw[2 * i + 1], N, last ? last + 2 * i : 0);
}
long wall_orbit(const par *p, double phi, double W, long N, double *out) {
  double l[2] = {phi, W};
  long k;
  for (k = 0; k < N; k++) {
    long c = wall1(p, l[0], l[1], 1, l);
    if (c < 1)
      break;
    out[2 * k] = l[0];
    out[2 * k + 1] = l[1];
  }
  return k;
}
/* where a motion ends: 2 no zero of the velocity within n1 periods; otherwise 150 periods after the first zero: 1 no
 * impact during the last 3 periods, 0 impacts */
static int fate1(const par *p, double x, double v, long n1, long n2, double *fin) {
  double T = 2 * PI / p->w;
  st z;
  start(p, 0, x, v, &z);
  long k = 0, zero = v == 0 ? 0 : -1;
  int hit = 0;
  long left = -1;
  if (zero == 0)
    left = n2;
  for (;;) {
    int im = 0;
    for (;;) {
      int e = next_event(p, &z, T);
      if (e < 0)
        return -1;
      if (e == EV_END)
        break;
      if (e == EV_RIGHT || e == EV_LEFT) {
        im = 1;
        if (bounce(p, &z, e) && left < 0)
          left = n2;
      } else if ((e == EV_REV || e == EV_REST) && left < 0)
        left = n2;
    }
    z.t = 0;
    k++;
    if (left < 0) {
      if (k >= n1) {
        fin[0] = z.x;
        fin[1] = z.v;
        return 2;
      }
    } else {
      if (left <= 3)
        hit |= im;
      if (--left <= 0) {
        fin[0] = z.x;
        fin[1] = z.v;
        return hit ? 0 : 1;
      }
    }
  }
}
void fate_many(const par *p, const double *xv, long n, long n1, long n2, int *g, double *fin) {
#pragma omp parallel for schedule(dynamic, 64)
  for (long i = 0; i < n; i++)
    g[i] = fate1(p, xv[2 * i], xv[2 * i + 1], n1, n2, fin + 2 * i);
}
/* normalized rest positions: released to the right from s at the phase -a, the next rest at x gives -x (walls symmetric
 * about 0) */
static double gamma1(const par *p, double s, int *kinds) {
  double T = 2 * PI / p->w;
  st z;
  z.t = T - acos(p->f / p->F) / p->w;
  z.x = s;
  z.v = 0;
  z.mode = 1;
  int k = 0;
  for (int n = 0; n < 100000; n++) {
    int e = next_event(p, &z, 1e9);
    if (e < 0)
      return NAN;
    k = n < 8 ? k * 7 + e : k;
    if (e == EV_REST) {
      if (kinds)
        *kinds = k;
      return -z.x;
    }
    if (e == EV_RIGHT || e == EV_LEFT) {
      if (bounce(p, &z, e)) {
        if (kinds)
          *kinds = -1;
        return p->l;
      }
    }
  }
  return NAN;
}
long gamma_orbit(const par *p, double s, long N, double *out, int *kinds) {
  for (long i = 0; i < N; i++) {
    s = gamma1(p, s, kinds + i);
    out[i] = s;
    if (s != s)
      return i;
  }
  return N;
}

/* n periods, stopped at the first zero of the velocity: out = state, first = period of that zero or 0 */
void lock_many(const par *p, const double *xv, long n, long periods, double *out, double *first) {
#pragma omp parallel for schedule(dynamic, 16)
  for (long i = 0; i < n; i++) {
    double T = 2 * PI / p->w;
    st z;
    start(p, 0, xv[2 * i], xv[2 * i + 1], &z);
    long fz = 0;
    for (long k = 1; k <= periods && !fz; k++) {
      for (;;) {
        int e = next_event(p, &z, T);
        if (e < 0) {
          fz = -1;
          break;
        }
        if (e == EV_END)
          break;
        if (e == EV_RIGHT || e == EV_LEFT) {
          if (bounce(p, &z, e)) {
            fz = k;
            break;
          }
        } else {
          fz = k;
          break;
        }
      }
      z.t = 0;
    }
    out[2 * i] = z.x;
    out[2 * i + 1] = z.v;
    first[i] = fz;
  }
}

/* Newton's method for a motion of period T from many starts, derivative by central differences; ok = 1 if the closure
 * is below 1e-10 */
void newton_many(const par *p, const double *xv, long n, double *out, int *ok) {
#pragma omp parallel for schedule(dynamic, 4)
  for (long i = 0; i < n; i++) {
    double x = xv[2 * i], v = xv[2 * i + 1], vm = 3 * p->F / p->w + 3, g[2], a[2], b[2], J[4];
    const double h = 1e-7;
    ok[i] = 0;
    int bad = 0;
    for (int it = 0; it < 45; it++) {
      if (strobe(p, x, v, 1, g) < 0) {
        bad = 1;
        break;
      }
      for (int j = 0; j < 2; j++) {
        double dx = j ? 0 : h, dv = j ? h : 0;
        double x1 = x + dx, x2 = x - dx;
        if (x1 > p->r)
          x1 = p->r;
        if (x2 < p->l)
          x2 = p->l;
        double den = j ? 2 * h : x1 - x2;
        if (strobe(p, x1, v + dv, 1, a) < 0 || strobe(p, x2, v - dv, 1, b) < 0) {
          bad = 1;
          break;
        }
        J[j] = (a[0] - b[0]) / den;
        J[2 + j] = (a[1] - b[1]) / den;
      }
      if (bad)
        break;
      double A = J[0] - 1, B = J[1], C = J[2], D = J[3] - 1, det = A * D - B * C;
      if (fabs(det) < 1e-12) {
        bad = 1;
        break;
      }
      double e = g[0] - x, f = g[1] - v, dx = (D * e - B * f) / det, dv = (A * f - C * e) / det,
             s = fmax(fabs(dx), fabs(dv)), q = s > 0.3 ? 0.3 / s : 1;
      x -= q * dx;
      v -= q * dv;
      if (x < p->l)
        x = p->l;
      if (x > p->r)
        x = p->r;
      if (!(fabs(v) < vm)) {
        bad = 1;
        break;
      }
      if (s < 1e-13)
        break;
    }
    if (!bad && strobe(p, x, v, 1, g) >= 0 && fabs(g[0] - x) < 1e-10 && fabs(g[1] - v) < 1e-10)
      ok[i] = 1;
    out[2 * i] = x;
    out[2 * i + 1] = v;
  }
}

/* means of log|Gamma'| over B blocks of N points each along the orbit of s; returns the last point */
double gamma_mean(const par *p, double s, long N, long B, double *mean) {
  const double h = 1e-6;
  for (long b = 0; b < B; b++) {
    double m = 0;
    for (long i = 0; i < N; i++) {
      double u = gamma1(p, s + h, 0), v = gamma1(p, s - h, 0);
      m += log(fabs(u - v) / (2 * h));
      s = gamma1(p, s, 0);
    }
    mean[b] = m / N;
  }
  return s;
}
