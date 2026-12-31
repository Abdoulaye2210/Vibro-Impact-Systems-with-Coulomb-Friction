// The motions A and S1 with losses at the walls (interval arithmetic).
//
// Units F = omega = 1.  The walls return the fraction e of the impact speed.  Reduced map of the departures:
//   g_e(phi, W) = (phi + th - pi, e W_a),  W_a = W - sin(phi + th) + sin(phi) - beta th,  th = crossing time of the gap
//   kappa.
// Its determinant in the coordinates (phi, W^2/2) is e^2.
//
//   ./lossy branch beta kappa           the two-cycles A_e, A_e' of g_e for e_p < e <= 1: existence, smallest speed,
//   multipliers
//   ./lossy pitchfork beta kappa elow   value e_p at which S1 has the multiplier -1 for g_e, and stability of S1
//   between elow and e_p
//   ./lossy basin beta kappa e n Y depth a set of states whose motions are proved to converge to A_e or A_e', grid n x
//   n
//
// branch: the two-cycles are parametrized by r = half the difference of their phases (r = 0 is S1 at e = e_p).  On
// small intervals of r the program encloses e(r), the trace of D g_e^2 and F = 1 + e^4 - trace with two derivatives. It
// proves e' > 0 and F > 0 for r >= r0, e'' > 0 and F'' > 0 for 0 <= r <= r0 (both functions are even in r and F(0) =
// 0), trace + 1 + e^4 > 0, and that the speed has no zero. Build: g++ -O2 -std=c++17 -ffp-contract=off -o lossy
// lossy.cpp
#include "ival.hpp"
#include <cstdlib>
#include <cstring>
#include <ctime>
typedef Jet<1, I> J;
static I BE, KA;
static I root(const I &x) {
  return isqrt(I(std::max(0.0, x.a), x.b));
} // square root of a number that is known to be >= 0
static double b_, k_;

// ------------------------------------------------------------------ one flight in floating point
static bool ffl(double &ph, double &W, double e, double *th_ = 0) {
  double a = acos(b_), sp = sin(ph), cp = cos(ph), lo = 0, first = fmod(M_PI - a - ph, 2 * M_PI);
  if (first <= 1e-14)
    first += 2 * M_PI;
  double s1 = first;
  for (int it = 0; it < 60; it++) {
    double u1 = W - sin(ph + s1) + sp - b_ * s1, d1 = W * s1 + cos(ph + s1) - cp + s1 * sp - .5 * b_ * s1 * s1;
    if (u1 > 0 && d1 < k_) {
      lo = s1;
      s1 += 2 * M_PI;
      continue;
    }
    double hi = s1;
    if (u1 <= 0) {
      double x0 = std::max(s1 - (2 * M_PI - 2 * a), lo), x1 = s1;
      if (W - sin(ph + x0) + sp - b_ * x0 <= 0)
        return false;
      for (int i = 0; i < 50; i++) {
        double x = .5 * (x0 + x1);
        if (W - sin(ph + x) + sp - b_ * x > 0)
          x0 = x;
        else
          x1 = x;
      }
      hi = x0;
      if (W * hi + cos(ph + hi) - cp + hi * sp - .5 * b_ * hi * hi < k_)
        return false;
    }
    double s = .5 * (lo + hi);
    for (int i = 0; i < 100; i++) {
      double f = W * s + cos(ph + s) - cp + s * sp - .5 * b_ * s * s - k_;
      if (f > 0)
        hi = s;
      else
        lo = s;
      double u = W - sin(ph + s) + sp - b_ * s, sn = u > 1e-12 ? s - f / u : .5 * (lo + hi);
      if (!(sn >= lo && sn <= hi))
        sn = .5 * (lo + hi);
      if (fabs(sn - s) < 1e-15) {
        s = sn;
        break;
      }
      s = sn;
    }
    double u = W - sin(ph + s) + sp - b_ * s;
    if (u <= 0)
      return false;
    if (th_)
      *th_ = s;
    ph += s - M_PI;
    W = e * u;
    return true;
  }
  return false;
}

// ------------------------------------------------------------------ one flight of a jet; m = lower bound of the speed
static double lowspeed(const I &p, const I &W, const I &len) {
  double m = std::min(W.a, (W - (isin(p + len) - isin(p)) - BE * len).a);
  I cc = iacos(-BE);
  for (int k = -2; k <= 3; k++)
    for (int s = -1; s <= 1; s += 2) {
      I u = I(s) * cc + I(2 * k) * PI, th = u - p;
      if (th.b < 0 || th.a > len.b)
        continue;
      m = std::min(m, (W - (isin(u) - isin(p)) - BE * th).a);
    }
  return m;
}
template <int N> static void fl(Jet<N, I> &ph, Jet<N, I> &W, const I &e, double &m) {
  typedef Jet<N, I> Q;
  I p = ph.c[0], w = W.c[0], sp = isin(p), cp = icos(p), hb = BE * I(0.5);
  double fp = mid(p), fw = mid(w), th0;
  if (!ffl(fp, fw, mid(e), &th0))
    throw Bad{"float"};
  I T = newton([&](const I &t) { return w * t + icos(p + t) - cp + t * sp - sq(t) * hb - KA; },
               [&](const I &t) { return w - isin(p + t) + sp - BE * t; }, th0);
  Q s0, c0;
  jsc<N, I>(ph, s0, c0);
  I dv = w - isin(p + T) + sp - BE * T;
  Q th = implicit_time<N, I>(
      [&](const Q &t) { return W * t + jcos<N, I>(ph + t) - c0 + t * s0 - scale(t * t, hb) - Q(KA); }, dv, T);
  m = std::min(m, lowspeed(p, w, T));
  if (!(m > 0))
    throw Bad{"speed"};
  Q W2 = scale(W - jsin<N, I>(ph + th) + s0 - scale(th, BE), e);
  ph = ph + th - Q(PI);
  W = W2;
}
static bool newt(double &ph, double &W, double e) { // Newton for the two-cycle in floating point
  for (int it = 0; it < 60; it++) {
    double z[3][2];
    for (int j = 0; j < 3; j++) {
      double p = ph + (j == 1 ? 1e-7 : 0), w = W + (j == 2 ? 1e-7 : 0);
      z[j][0] = p;
      z[j][1] = w;
      double q = p, v = w;
      if (!ffl(q, v, e) || !ffl(q, v, e))
        return false;
      z[j][0] = q - p;
      z[j][1] = v - w;
    }
    double a = (z[1][0] - z[0][0]) / 1e-7, b = (z[2][0] - z[0][0]) / 1e-7, c = (z[1][1] - z[0][1]) / 1e-7,
           d = (z[2][1] - z[0][1]) / 1e-7, D = a * d - b * c;
    double x = (d * z[0][0] - b * z[0][1]) / D, y = (a * z[0][1] - c * z[0][0]) / D;
    ph -= x;
    W -= y;
    if (fabs(x) + fabs(y) < 1e-14)
      return true;
  }
  return true;
}
struct Cyc {
  I p, w, tr;
  double m;
};
static bool enclose(const I &e, double ph, double W,
                    Cyc &r) { // two-cycle of g_e for all e in the interval; ph, W approximate at mid(e)
  try {
    double m = 1e9;
    J p = J::var(0, I(ph)), w = J::var(1, I(W));
    fl(p, w, I(mid(e)), m);
    fl(p, w, I(mid(e)), m);
    double a = mid(p(1, 0)) - 1, b = mid(p(0, 1)), c = mid(w(1, 0)), d = mid(w(0, 1)) - 1, D = a * d - b * c,
           y11 = d / D, y12 = -b / D, y21 = -c / D, y22 = a / D;
    J p1 = J(I(ph)), w1 = J(I(W));
    m = 1e9;
    fl(p1, w1, e, m);
    fl(p1, w1, e, m);
    I h1 = p1.c[0] - I(ph), h2 = w1.c[0] - I(W);
    I d1 = -(I(y11) * h1 + I(y12) * h2), d2 = -(I(y21) * h1 + I(y22) * h2);
    double r1 = 1.3 * mag(d1) + 1e-13, r2 = 1.3 * mag(d2) + 1e-13;
    for (int rep = 0; rep < 6; rep++) {
      I bx(-r1, r1), by(-r2, r2);
      J q = J::var(0, I(ph) + bx), v = J::var(1, I(W) + by);
      m = 1e9;
      fl(q, v, e, m);
      fl(q, v, e, m);
      I A = q(1, 0) - I(1), B = q(0, 1), C = v(1, 0), E = v(0, 1) - I(1);
      I k1 = d1 + (I(1) - (I(y11) * A + I(y12) * C)) * bx - (I(y11) * B + I(y12) * E) * by,
        k2 = d2 - (I(y21) * A + I(y22) * C) * bx + (I(1) - (I(y21) * B + I(y22) * E)) * by;
      if (inside(k1, bx) && inside(k2, by)) {
        q = J::var(0, I(ph) + k1);
        v = J::var(1, I(W) + k2);
        m = 1e9;
        fl(q, v, e, m);
        fl(q, v, e, m);
        r.p = I(ph) + k1;
        r.w = I(W) + k2;
        r.tr = q(1, 0) + v(0, 1);
        r.m = m;
        return true;
      }
      r1 = std::max(1.2 * r1, 1.2 * mag(k1));
      r2 = std::max(1.2 * r2, 1.2 * mag(k2));
    }
  } catch (Bad &) {
  }
  return false;
}
// ------------------------------------------------------------------ the two-cycle as a function of r = half the
// difference of its phases phases psi + r, psi - r, crossing times pi - 2r, pi + 2r.  With c = 2 cos psi cos r:  W0 -
// W1 = r q,  q = 4 (kappa + c)/(pi^2 - 4 r^2) - 2 cos psi (sin r)/r - 2 beta, 1/e = -1 - 4 beta/q, and psi solves (W0 +
// W1)(1/e - 1) = 4 sin psi cos r - 2 pi beta.  All functions are analytic at r = 0 and even in r (e, trace).
typedef Jet<2, I> J2;
struct Pt {
  J2 e, tr, F;
  I psi;
  double m;
};
static J2 sincj(const J2 &r,
                const I &R) { // (sin r)/r and two derivatives from the series sum (-1)^k r^{2k}/(2k+1)!, 0 <= r <= 1
  I r2 = sq(R), v(0), d(0), h(0);
  double f[24];
  f[0] = 1;
  for (int i = 1; i < 24; i++)
    f[i] = f[i - 1] * i;
  for (int k = 9; k >= 0; k--) {
    I a = I(k % 2 ? -1.0 : 1.0) / I(f[2 * k + 1]);
    I p(1);
    for (int i = 0; i < k; i++)
      p = p * r2;
    v = v + a * p;
    if (k >= 1) {
      I p1(1);
      for (int i = 0; i < k - 1; i++)
        p1 = p1 * r2;
      d = d + a * I(2.0 * k) * p1 * R;
      h = h + a * I(k * (2.0 * k - 1)) * p1;
    }
  }
  I er(-1e-16, 1e-16);
  I co[3] = {v + er, d + er, h + er};
  return series<2, I>(r.tail(), co); // remainders: < 1/21! , 20/21!, 190/21!
}
static void branch(const I &R, Pt &o) {
  J2 r = J2::var(0, R), snc = sincj(r, R), cr = jcos<2, I>(r), den = jrecip<2, I>(J2(sq(PI)) - scale(r * r, I(4)));
  auto parts = [&](const J2 &psi, J2 &e, J2 &W0, J2 &W1) {
    J2 s, c;
    jsc<2, I>(psi, s, c);
    J2 k = J2(KA) + scale(c * cr, I(2));
    J2 q = scale(k * den, I(4)) - scale(c * snc, I(2)) - J2(I(2) * BE);
    J2 ie = J2(I(-1)) - scale(jrecip<2, I>(q), I(4) * BE);
    e = jrecip<2, I>(ie);
    J2 sum = scale(k * den, I(2) * PI) - scale(s * cr, I(2)) + J2(PI * BE), dif = r * q;
    W0 = scale(sum + dif, I(.5));
    W1 = scale(sum - dif, I(.5));
    return sum * (ie - J2(I(1))) - scale(s * cr, I(4)) + J2(I(2) * PI * BE);
  };
  J2 e, W0, W1;
  double g = .7;
  {
    double rm = mid(R);
    for (int it = 0; it < 80; it++) {
      double h = 1e-6, v[2];
      for (int a = 0; a < 2; a++) {
        double p = g + a * h, c = cos(p), s = sin(p), k = k_ + 2 * c * cos(rm), dd = 1 / (M_PI * M_PI - 4 * rm * rm),
               q = 4 * k * dd - 2 * c * (rm > 1e-8 ? sin(rm) / rm : 1) - 2 * b_, ie = -1 - 4 * b_ / q;
        v[a] = (2 * M_PI * k * dd - 2 * s * cos(rm) + M_PI * b_) * (ie - 1) - 4 * s * cos(rm) + 2 * M_PI * b_;
      }
      double d = v[0] / ((v[1] - v[0]) / h);
      if (fabs(d) > .1)
        d = d > 0 ? .1 : -.1;
      g -= d;
      if (fabs(d) < 1e-15)
        break;
    }
  }
  auto f = [&](const I &p) { return parts(J2(p), e, W0, W1).c[0]; };
  auto df = [&](const I &p) {
    J2 a, b, c;
    J2 pv(p);
    I s = isin(p), c_ = icos(p), k = KA + I(2) * c_ * cr.c[0], kp = -(I(2) * s * cr.c[0]),
      q = I(4) * k * den.c[0] - I(2) * c_ * snc.c[0] - I(2) * BE, qp = I(4) * kp * den.c[0] + I(2) * s * snc.c[0],
      ie = I(-1) - I(4) * BE / q, iep = I(4) * BE * qp / sq(q),
      sum = I(2) * PI * k * den.c[0] - I(2) * s * cr.c[0] + PI * BE,
      sp = I(2) * PI * kp * den.c[0] - I(2) * c_ * cr.c[0];
    return sp * (ie - I(1)) + sum * iep - I(4) * c_ * cr.c[0];
  };
  I T = newton(f, df, g);
  o.psi = T;
  I dF = df(T);
  J2 psi = implicit_time<2, I>(
      [&](const J2 &p) {
        J2 a, b, c;
        return parts(p, a, b, c);
      },
      dF, T);
  parts(psi, e, W0, W1);
  o.e = e;
  // derivative of the two flights in the coordinates (phi, W)
  J2 ph[2] = {psi + r, psi - r}, W[2] = {W0, W1};
  J2 M[2][2] = {{J2(I(1)), J2(I(0))}, {J2(I(0)), J2(I(1))}};
  o.m = 1e9;
  for (int i = 0; i < 2; i++) {
    J2 th = i ? J2(PI) + scale(r, I(2)) : J2(PI) - scale(r, I(2)), a = ph[i] + th, sp, cp, sq_, cq;
    jsc<2, I>(ph[i], sp, cp);
    jsc<2, I>(a, sq_, cq);
    J2 Wa = W[1 - i] * jrecip<2, I>(e), iw = jrecip<2, I>(Wa);
    J2 tp = -(sp - sq_ + th * cp) * iw, tw = -(th * iw);
    J2 d00 = J2(I(1)) + tp, d01 = tw, d10 = e * (cp - cq * (J2(I(1)) + tp) - scale(tp, BE)),
       d11 = e * (J2(I(1)) - cq * tw - scale(tw, BE));
    J2 n00 = d00 * M[0][0] + d01 * M[1][0], n01 = d00 * M[0][1] + d01 * M[1][1], n10 = d10 * M[0][0] + d11 * M[1][0],
       n11 = d10 * M[0][1] + d11 * M[1][1];
    M[0][0] = n00;
    M[0][1] = n01;
    M[1][0] = n10;
    M[1][1] = n11;
    o.m = std::min(o.m, lowspeed(ph[i].c[0], W[i].c[0], th.c[0]));
  }
  o.tr = M[0][0] + M[1][1];
  J2 e2 = e * e;
  o.F = J2(I(1)) + e2 * e2 - o.tr;
}
int main(int argc, char **argv) {
  setbuf(stdout, 0);
  if (argc < 4)
    return 1;
  b_ = atof(argv[2]);
  k_ = atof(argv[3]);
  BE = I(b_);
  KA = I(k_);
  clock_t t0 = clock();
  if (!strcmp(argv[1], "branch")) {
    double r = 0, st = 1e-3, gap = 1e9, spd = 1e9, enode = 0, efoc = 2, elast = 0, efirst = 2;
    long n = 0;
    bool ok = true, done = false;
    double r0_ = 0.02;
    while (ok && !done) {
      double r1 = r == 0 ? r0_ : r + st;
      Pt q;
      bool good = false;
      try {
        branch(I(r, r1), q);
        I f = q.F.c[0], e = q.e.c[0];
        good = q.m > 0 && (r == 0 ? q.F(2, 0).a > 0 && q.e(2, 0).a > 0 : f.a > 0 && q.e(1, 0).a > 0) &&
               (q.tr.c[0] + I(1) + sq(sq(e))).a > 0;
        if (good) {
          if (r == 0) {
            branch(I(0), q);
            efirst = q.e.c[0].a;
            printf("r = 0: e_p in [%.12f, %.12f], psi in [%.12f, %.12f], F'' > 0 and e'' > 0 for 0 <= r <= %.3f\n",
                   q.e.c[0].a, q.e.c[0].b, q.psi.a, q.psi.b, r0_);
          } else
            gap = std::min(gap, f.a);
          spd = std::min(spd, q.m);
          I dis = sq(q.tr.c[0]) - I(4) * sq(sq(e));
          if (r > 0 && dis.a > 0)
            enode = std::max(enode, e.a);
          if (r > 0 && !(dis.b < 0))
            efoc = e.b;
          elast = e.a;
          if (e.a >= 1)
            done = true;
        }
      } catch (Bad &) {
      }
      if (!good) {
        if (r == 0) {
          r0_ *= .7;
          if (r0_ < 1e-4) {
            ok = false;
            printf("start failed\n");
          }
          continue;
        }
        st *= .5;
        if (st < 1e-10) {
          ok = false;
          printf("not decided near r = %.9f, e in [%.9f, %.9f], m = %.4f, F in [%.3e, %.3e]\n", r, q.e.c[0].a,
                 q.e.c[0].b, q.m, q.F.c[0].a, q.F.c[0].b);
        }
        continue;
      }
      r = r1;
      n++;
      st = std::min(1.5 * st, 5e-3);
    }
    enode = 0;
    efoc = 2;
    if (ok) {
      double rmax = r;
      for (double x = r0_; x < rmax; x += 2e-5) {
        Pt q;
        try {
          branch(I(x, x + 2e-5), q);
        } catch (Bad &) {
          continue;
        }
        I e = q.e.c[0], dis = sq(q.tr.c[0]) - I(4) * sq(sq(e));
        if (dis.a > 0)
          enode = std::max(enode, e.a);
        if (!(dis.b < 0))
          efoc = e.b;
      }
    }
    printf("branch of A, beta = %g, kappa = %g: for every e with e_p < e <= 1 one pair r > 0, attracting for e < 1: %d "
           "(%ld intervals up to r = %.6f), smallest speed >= %.5f, real multipliers for e_p < e <= %.6f, complex ones "
           "for e >= %.6f, %.1f s\n",
           b_, k_, ok, n, r, spd, enode, efoc, double(clock() - t0) / CLOCKS_PER_SEC);
    (void)elast;
    (void)efirst;
    (void)gap;
    return ok ? 0 : 1;
  }
  if (!strcmp(argv[1],
              "pitchfork")) { // S1: K (sin phi - b) = kappa + 2 cos phi, W = 2 e (sin phi - b)/(1 - e), b = pi beta/2,
                              // K = pi (1 + e)/(1 - e)
    auto data = [&](const I &e, I &tr, double &m) {
      I K = PI * (I(1) + e) / (I(1) - e), b = PI * BE * I(.5), s2 = isqrt(sq(K) + I(4));
      I q = (KA + K * b) / s2; // phi = delta + arcsin q, sin delta = 2/s2, cos delta = K/s2
      I cq = isqrt(I(1) - sq(q)), sd = I(2) / s2, cd = K / s2, sp = sd * cq + cd * q, cp = cd * cq - sd * q;
      I W = I(2) * e * (sp - b) / (I(1) - e);
      tr = I(1) + e - e / W * (I(2) * sp + PI * cp + PI * e * (cp - BE));
      I ys = PIO2 + (PIO2 - iacos(BE));
      I ph = iacos(cp);
      m = (W + sp - isqrt(I(1) - sq(BE)) - BE * (ys - ph)).a;
    };
    double lo = 0.3, hi = 0.99;
    I tr;
    double m;
    for (int i = 0; i < 60; i++) {
      double c = .5 * (lo + hi);
      I e(c);
      data(e, tr, m);
      I g = tr + I(1) + sq(e);
      if (g.a > 0)
        lo = c;
      else if (g.b < 0)
        hi = c;
      else
        break;
    }
    printf("S1 at beta = %g, kappa = %g: tr M + 1 + e^2 changes its sign in e_p in [%.12f, %.12f]\n", b_, k_, lo, hi);
    // below e_p: attracting down to elow
    double elow = argc > 4 ? atof(argv[4]) : 0.14, e1 = lo - 1e-9;
    lo = e1;
    long n = 0;
    bool ok = true;
    double sp = 1e9, st = 1e-3;
    while (e1 > elow && ok) {
      double e0 = std::max(elow, e1 - st);
      bool g = false;
      try {
        I e(e0, e1);
        data(e, tr, m);
        g = (tr + I(1) + sq(e)).a > 0 && (tr - I(1) - sq(e)).b < 0 && m > 0;
      } catch (Bad &) {
      }
      if (!g) {
        st *= .5;
        if (st < 1e-13) {
          ok = false;
          printf("  stops at e = %.12f\n", e1);
        }
        continue;
      }
      sp = std::min(sp, m);
      n++;
      e1 = e0;
      st = std::min(st * 1.5, 1e-3);
      if (n > 2000000) {
        ok = false;
        printf("  too many intervals at e = %.12f\n", e1);
      }
    }
    printf("S1 attracting for %.9f <= e <= %.12f: %d (%ld intervals), smallest speed >= %.5f\n", e1, lo, ok, n, sp);
    return 0;
  }
  if (!strcmp(argv[1], "basin")) {
    double e = atof(argv[4]);
    int n = argc > 5 ? atoi(argv[5]) : 200;
    int nmax = 400;
    I eI(e);
    double ph = 0, W = 0;
    {
      bool f = false;
      for (double p = 0.6; p < 1.5 && !f; p += .02)
        for (double w = .5; w < 2 && !f; w += .05) {
          double q = p, v = w;
          if (newt(q, v, 1.0) && q > 0 && q < 1.57 && v > 0) {
            double q1 = q, v1 = v;
            if (ffl(q1, v1, 1.0) && q - q1 > 0.05) {
              ph = q;
              W = v;
              f = true;
            }
          }
        }
      for (double x = 1; x > e; x -= .005)
        newt(ph, W, x);
      newt(ph, W, e);
    }
    Cyc c;
    if (!enclose(eI, ph, W, c)) {
      printf("cycle not enclosed\n");
      return 1;
    }
    double P[2][2], Q[2][2];
    P[0][0] = ph;
    P[0][1] = W;
    {
      double q = ph, v = W;
      ffl(q, v, e);
      P[1][0] = q;
      P[1][1] = v;
    }
    // norm at A_e in which the linear part of g_e^2 is e^2 times a rotation: coordinates y = L (z - A)
    double D[2][2];
    {
      double h = 1e-6;
      for (int j = 0; j < 2; j++) {
        double z[2][2];
        for (int s = 0; s < 2; s++) {
          double q = ph + (j == 0 ? (s ? h : -h) : 0), v = W + (j == 1 ? (s ? h : -h) : 0);
          ffl(q, v, e);
          ffl(q, v, e);
          z[s][0] = q;
          z[s][1] = v;
        }
        D[0][j] = (z[1][0] - z[0][0]) / (2 * h);
        D[1][j] = (z[1][1] - z[0][1]) / (2 * h);
      }
    }
    double al = (D[0][0] + D[1][1]) / 2, om = sqrt(D[0][0] * D[1][1] - D[0][1] * D[1][0] - al * al);
    double L[2][2] = {{D[1][0] / om, (al - D[0][0]) / om}, {0, 1}}; // D = L^{-1} (al, -om; om, al) L
    {
      double s = sqrt(fabs(L[0][0]));
      for (auto &r : L)
        for (double &x : r)
          x /= s;
    }
    double dL = L[0][0] * L[1][1] - L[0][1] * L[1][0],
           Li[2][2] = {{L[1][1] / dL, -L[0][1] / dL}, {-L[1][0] / dL, L[0][0] / dL}};
    // largest radius rho (found by trial) such that every y with |y| <= rho is mapped by g_e^2 to |y'| <= q |y|, q < 1:
    // the norm of the derivative is < 1 on the disc, which is convex
    double rho = 0;
    for (double tr_ = .12; tr_ > 1e-4; tr_ *= .85) {
      bool ok = true;
      int K = 24;
      for (int i = 0; i < K && ok; i++)
        for (int j = 0; j < K && ok; j++) {
          struct B {
            double a, b, c, d;
          };
          std::vector<B> st{{-tr_ + 2 * tr_ * i / K, -tr_ + 2 * tr_ * (i + 1) / K, -tr_ + 2 * tr_ * j / K,
                             -tr_ + 2 * tr_ * (j + 1) / K}};
          while (!st.empty() && ok) {
            B b = st.back();
            st.pop_back();
            double mx = std::max(0.0, std::max(b.a, -b.b)), my = std::max(0.0, std::max(b.c, -b.d));
            if (mx * mx + my * my > tr_ * tr_ * 1.0001)
              continue;
            bool good = false;
            try {
              I y1(b.a, b.b), y2(b.c, b.d);
              J p = J::var(0, c.p + I(Li[0][0]) * y1 + I(Li[0][1]) * y2),
                w = J::var(1, c.w + I(Li[1][0]) * y1 + I(Li[1][1]) * y2);
              double m = 1e9;
              fl(p, w, eI, m);
              fl(p, w, eI, m);
              I M[2][2];
              I d00 = p(1, 0), d01 = p(0, 1), d10 = w(1, 0), d11 = w(0, 1);
              for (int r = 0; r < 2; r++)
                for (int s = 0; s < 2; s++) {
                  I a0 = d00 * I(Li[0][s]) + d01 * I(Li[1][s]), a1 = d10 * I(Li[0][s]) + d11 * I(Li[1][s]);
                  M[r][s] = I(L[r][0]) * a0 + I(L[r][1]) * a1;
                }
              // spectral norm: |M|^2 <= largest eigenvalue of M^T M
              I a = sq(M[0][0]) + sq(M[1][0]), d = sq(M[0][1]) + sq(M[1][1]),
                bb = M[0][0] * M[0][1] + M[1][0] * M[1][1];
              I ev = (a + d) * I(.5) + root(sq((a - d) * I(.5)) + sq(bb));
              good = ev.b < .999;
            } catch (Bad &) {
            }
            if (good)
              continue;
            if (b.b - b.a < tr_ / 60) {
              ok = false;
              break;
            }
            double x = .5 * (b.a + b.b), y = .5 * (b.c + b.d);
            st.push_back({b.a, x, b.c, y});
            st.push_back({x, b.b, b.c, y});
            st.push_back({b.a, x, y, b.d});
            st.push_back({x, b.b, y, b.d});
          }
        }
      if (ok) {
        rho = tr_;
        break;
      }
    }
    printf("e = %.6f: A_e = (%.9f, %.9f), A_e' = (%.9f, %.9f) in (phi, W); trapping disc of radius %.5f in normalized "
           "coordinates\n",
           e, ph, W, P[1][0], P[1][1], rho);
    if (rho == 0)
      return 1;
    // frames: y = L (z - A_e) near A_e and y = L1 (z - A_e') near A_e', L1 = e L Dg(A_e)^{-1}; in them one flight is
    // nearly e times an isometry
    double L1[2][2], L1i[2][2];
    {
      double h = 1e-6, G[2][2];
      for (int j = 0; j < 2; j++) {
        double z[2][2];
        for (int s = 0; s < 2; s++) {
          double q = ph + (j == 0 ? (s ? h : -h) : 0), v = W + (j == 1 ? (s ? h : -h) : 0);
          ffl(q, v, e);
          z[s][0] = q;
          z[s][1] = v;
        }
        G[0][j] = (z[1][0] - z[0][0]) / (2 * h);
        G[1][j] = (z[1][1] - z[0][1]) / (2 * h);
      }
      double dG = G[0][0] * G[1][1] - G[0][1] * G[1][0],
             Gi[2][2] = {{G[1][1] / dG, -G[0][1] / dG}, {-G[1][0] / dG, G[0][0] / dG}};
      for (int r = 0; r < 2; r++)
        for (int s = 0; s < 2; s++)
          L1[r][s] = e * (L[r][0] * Gi[0][s] + L[r][1] * Gi[1][s]);
      double d = L1[0][0] * L1[1][1] - L1[0][1] * L1[1][0];
      L1i[0][0] = L1[1][1] / d;
      L1i[0][1] = -L1[0][1] / d;
      L1i[1][0] = -L1[1][0] / d;
      L1i[1][1] = L1[0][0] / d;
    }
    auto floatconv = [&](double q, double v) {
      for (int it = 0; it < 4000; it++) {
        if (!ffl(q, v, e))
          return false;
        if (fabs(q - ph) + fabs(v - W) < 1e-6 || fabs(q - P[1][0]) + fabs(v - P[1][1]) < 1e-6)
          return true;
      }
      return false;
    };
    // sets c + M [-1, 1]^2; returns true if all motions from the set converge to the cycle {A_e, A_e'}
    auto prove = [&](double c0, double c1, double M[2][2]) -> bool {
      try {
        for (int it = 0; it < nmax; it++) {
          {
            I z0 = I(c0) - c.p, z1 = I(c1) - c.w;
            bool g = true;
            for (int s = -1; s <= 1 && g; s += 2)
              for (int t = -1; t <= 1 && g; t += 2) {
                I a = z0 + I(s) * I(M[0][0]) + I(t) * I(M[0][1]), b = z1 + I(s) * I(M[1][0]) + I(t) * I(M[1][1]);
                I u = I(L[0][0]) * a + I(L[0][1]) * b, v = I(L[1][0]) * a + I(L[1][1]) * b;
                g = (sq(u) + sq(v)).b < rho * rho;
              }
            if (g)
              return true;
          }
          // Taylor formula of degree two for b -> g(c + M b), |b_i| <= 1: value and linear part at b = 0, quadratic
          // coefficients enclosed over the set
          typedef Jet<2, I> Q;
          auto lin = [&](double a, double u, double v, const I &b) {
            Q r(I(a) + I(u) * b + I(v) * b);
            r(1, 0) = I(u);
            r(0, 1) = I(v);
            return r;
          };
          double m = 1e9;
          Q p0 = lin(c0, M[0][0], M[0][1], I(0)), w0 = lin(c1, M[1][0], M[1][1], I(0)),
            p = lin(c0, M[0][0], M[0][1], I(-1, 1)), w = lin(c1, M[1][0], M[1][1], I(-1, 1));
          fl<2>(p0, w0, eI, m);
          fl<2>(p, w, eI, m);
          double n0 = mid(p0.c[0]) + .5 * (mid(p(2, 0)) + mid(p(0, 2))),
                 n1 = mid(w0.c[0]) + .5 * (mid(w(2, 0)) + mid(w(0, 2)));
          bool near = hypot(L[0][0] * (n0 - ph) + L[0][1] * (n1 - W), L[1][0] * (n0 - ph) + L[1][1] * (n1 - W)) <
                      hypot(L1[0][0] * (n0 - P[1][0]) + L1[0][1] * (n1 - P[1][1]),
                            L1[1][0] * (n0 - P[1][0]) + L1[1][1] * (n1 - P[1][1]));
          const double(*F)[2] = near ? L : L1;
          const double(*Fi)[2] = near ? Li : L1i;
          auto fr = [&](const I &a, const I &b, int r) { return I(F[r][0]) * a + I(F[r][1]) * b; };
          I k00 = fr(p0(1, 0), w0(1, 0), 0), k10 = fr(p0(1, 0), w0(1, 0), 1), k01 = fr(p0(0, 1), w0(0, 1), 0),
            k11 = fr(p0(0, 1), w0(0, 1), 1), r0, r1;
          {
            I sqr(0, 1), prd(-1, 1);
            for (int r = 0; r < 2; r++) {
              I e0 = p0.c[0] - I(n0), e1 = w0.c[0] - I(n1);
              I t = fr(e0, e1, r) + fr(p(2, 0), w(2, 0), r) * sqr + fr(p(1, 1), w(1, 1), r) * prd +
                    fr(p(0, 2), w(0, 2), r) * sqr;
              (r ? r1 : r0) = t;
            }
          }
          double x = mid(k00), y = mid(k10);
          if (hypot(mid(k01), mid(k11)) > hypot(x, y)) {
            x = mid(k01);
            y = mid(k11);
          }
          double z = hypot(x, y);
          if (!(z > 1e-300))
            return false;
          x /= z;
          y /= z;
          double g1 = (I(0, mag(I(x) * k00 + I(y) * k10)) + I(0, mag(I(x) * k01 + I(y) * k11)) +
                       I(0, mag(I(x) * r0 + I(y) * r1)))
                          .b,
                 g2 = (I(0, mag(I(x) * k10 - I(y) * k00)) + I(0, mag(I(x) * k11 - I(y) * k01)) +
                       I(0, mag(I(x) * r1 - I(y) * r0)))
                          .b;
          g1 *= 1 + 1e-9;
          g2 = g2 * (1 + 1e-9) + 1e-9 * g1; // covers the rounding in x, y, Fi and in the products below, which are
                                            // relative errors below 1e-12
          if (g1 > 1)
            return false;
          M[0][0] = (Fi[0][0] * x + Fi[0][1] * y) * g1;
          M[1][0] = (Fi[1][0] * x + Fi[1][1] * y) * g1;
          M[0][1] = (-Fi[0][0] * y + Fi[0][1] * x) * g2;
          M[1][1] = (-Fi[1][0] * y + Fi[1][1] * x) * g2;
          c0 = n0;
          c1 = n1;
        }
      } catch (Bad &) {
      }
      return false;
    };
    // cells: squares in the coordinates y = L (z - A_e), |y_i| <= Y; and the same for A_e' with L1
    double Y = argc > 6 ? atof(argv[6]) : 0.3;
    int depth = argc > 7 ? atoi(argv[7]) : 3;
    double tot[2], fl_[2];
    long boxes = 0;
    for (int side = 0; side < 2; side++) {
      const double(*Fi)[2] = side ? L1i : Li;
      double q0 = P[side][0], v0 = P[side][1], jac = fabs(Fi[0][0] * Fi[1][1] - Fi[0][1] * Fi[1][0]);
      double area = 0, fa = 0;
      struct B {
        double a, b, h;
        int l;
      };
      std::vector<B> st;
      for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
          st.push_back({-Y + 2 * Y * (i + .5) / n, -Y + 2 * Y * (j + .5) / n, Y / n, 0});
      while (!st.empty()) {
        B b = st.back();
        st.pop_back();
        double q = q0 + Fi[0][0] * b.a + Fi[0][1] * b.b, v = v0 + Fi[1][0] * b.a + Fi[1][1] * b.b;
        bool conv = floatconv(q, v);
        // the two regions overlap: of the second one only the part outside of the first one is counted
        auto y = [&](int r, double z0, double z1) { return L[r][0] * (z0 - ph) + L[r][1] * (z1 - W); };
        if (b.l == 0 && conv && (side == 0 || std::max(fabs(y(0, q, v)), fabs(y(1, q, v))) > Y))
          fa += 4 * b.h * b.h * jac * v;
        if (side == 1) {
          bool in = true, out = false;
          for (int r = 0; r < 2; r++) {
            double lo = 1e9, hi = -1e9;
            for (int s = -1; s <= 1; s += 2)
              for (int t = -1; t <= 1; t += 2) {
                double x = y(r, q + (Fi[0][0] * s + Fi[0][1] * t) * b.h, v + (Fi[1][0] * s + Fi[1][1] * t) * b.h);
                lo = std::min(lo, x);
                hi = std::max(hi, x);
              }
            in = in && lo > -Y && hi < Y;
            out = out || lo > Y + 1e-9 || hi < -Y - 1e-9;
          }
          if (in)
            continue;
          if (!out) {
            if (b.l < depth + 1)
              for (int s = -1; s <= 1; s += 2)
                for (int t = -1; t <= 1; t += 2)
                  st.push_back({b.a + s * b.h / 2, b.b + t * b.h / 2, b.h / 2, b.l + 1});
            continue;
          }
        }
        if (conv) {
          boxes++;
          double M[2][2] = {{Fi[0][0] * b.h, Fi[0][1] * b.h}, {Fi[1][0] * b.h, Fi[1][1] * b.h}};
          if (prove(q, v, M)) {
            double vmin = v - (fabs(Fi[1][0]) + fabs(Fi[1][1])) * b.h;
            area += 4 * b.h * b.h * jac * vmin * (1 - 1e-9);
            continue;
          }
        }
        if (b.l < (conv ? depth : 1))
          for (int s = -1; s <= 1; s += 2)
            for (int t = -1; t <= 1; t += 2)
              st.push_back({b.a + s * b.h / 2, b.b + t * b.h / 2, b.h / 2, b.l + 1});
      }
      tot[side] = area;
      fl_[side] = fa;
    }
    printf("cells |y| <= %.3f, %d x %d, depth %d: area in (phi, E) from which convergence is proved: %.6f around A_e, "
           "%.6f more around A_e'; by the centers of the cells: %.6f, %.6f (%ld boxes, %.0f s)\n",
           Y, n, n, depth, tot[0], tot[1], fl_[0], fl_[1], boxes, double(clock() - t0) / CLOCKS_PER_SEC);
    return 0;
  }
  return 1;
}
