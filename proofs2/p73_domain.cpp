
// Second proof of Proposition 7.3 (b), (c), (e): interval arithmetic in double precision with directed rounding,
// forward differentiation up to order two in (beta, rho).  Written from the closed form of Theorem 7.1 only; no code of
// cap_branch.py.
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>
#pragma STDC FENV_ACCESS ON
using namespace std;
static inline double dn(double x) { return nextafter(x, -INFINITY); }
static inline double upw(double x) { return nextafter(x, INFINITY); }
static double pad(double x, int s) {
  for (int i = 0; i < 4; i++)
    x = s > 0 ? upw(x) : dn(x);
  return x;
}
struct I {
  double a, b;
  I(double x = 0) : a(x), b(x) {}
  I(double x, double y) : a(x), b(y) {}
};
// all operations are made in rounding to nearest and widened by one unit in the last place on each side
static I operator+(I x, I y) { return I(dn(x.a + y.a), upw(x.b + y.b)); }
static I operator-(I x, I y) { return I(dn(x.a - y.b), upw(x.b - y.a)); }
static I operator-(I x) { return I(-x.b, -x.a); }
static I operator*(I x, I y) {
  double p = x.a * y.a, q = x.a * y.b, r = x.b * y.a, s = x.b * y.b;
  return I(dn(min(min(p, q), min(r, s))), upw(max(max(p, q), max(r, s))));
}
struct Bad {};
static I operator/(I x, I y) {
  if (y.a <= 0 && y.b >= 0)
    throw Bad();
  double p = x.a / y.a, q = x.a / y.b, r = x.b / y.a, s = x.b / y.b;
  return I(dn(min(min(p, q), min(r, s))), upw(max(max(p, q), max(r, s))));
}
static I sq(I x) {
  double p = x.a * x.a, q = x.b * x.b;
  if (x.a <= 0 && x.b >= 0)
    return I(0, upw(max(p, q)));
  return I(max(0.0, dn(min(p, q))), upw(max(p, q)));
}
static I isqrt(I x) {
  if (x.a < 0)
    throw Bad();
  return I(max(0.0, pad(sqrt(x.a), -1)), pad(sqrt(x.b), 1));
}
static const I PI(3.141592653589793, 3.1415926535897936);
static I isin(I x) { // monotone pieces: maxima at pi/2+2k pi, minima at -pi/2+2k pi
  double lo = min(sin(x.a), sin(x.b)), hi = max(sin(x.a), sin(x.b));
  lo = pad(lo, -1);
  hi = pad(hi, 1);
  for (int k = -3; k <= 3; k++) {
    I M = PI * I(0.5 + 2 * k), m = PI * I(-0.5 + 2 * k);
    if (M.b >= x.a && M.a <= x.b)
      hi = 1;
    if (m.b >= x.a && m.a <= x.b)
      lo = -1;
  }
  return I(max(lo, -1.0), min(hi, 1.0));
}
static I icos(I x) { return isin(x + PI * I(0.5)); }
static I iasin(I x) {
  if (x.a < -1 || x.b > 1)
    throw Bad();
  return I(pad(asin(x.a), -1), pad(asin(x.b), 1));
}
static I hull(I x, I y) { return I(min(x.a, y.a), max(x.b, y.b)); }
static bool cap(I x, I y, I &z) {
  z = I(max(x.a, y.a), min(x.b, y.b));
  return z.a <= z.b;
}
// jets in the two variables b = beta, r = rho: value, d_b, d_r, d_bb, d_br, d_rr
struct J {
  I v, b, r, bb, br, rr;
  J(I x = I(0)) : v(x), b(0), r(0), bb(0), br(0), rr(0) {}
};
static J operator+(J x, J y) {
  J z;
  z.v = x.v + y.v;
  z.b = x.b + y.b;
  z.r = x.r + y.r;
  z.bb = x.bb + y.bb;
  z.br = x.br + y.br;
  z.rr = x.rr + y.rr;
  return z;
}
static J operator-(J x) {
  J z;
  z.v = -x.v;
  z.b = -x.b;
  z.r = -x.r;
  z.bb = -x.bb;
  z.br = -x.br;
  z.rr = -x.rr;
  return z;
}
static J operator-(J x, J y) { return x + (-y); }
static J operator*(J x, J y) {
  J z;
  z.v = x.v * y.v;
  z.b = x.b * y.v + x.v * y.b;
  z.r = x.r * y.v + x.v * y.r;
  z.bb = x.bb * y.v + I(2) * x.b * y.b + x.v * y.bb;
  z.br = x.br * y.v + x.b * y.r + x.r * y.b + x.v * y.br;
  z.rr = x.rr * y.v + I(2) * x.r * y.r + x.v * y.rr;
  return z;
}
static J fun(J x, I f, I f1, I f2) {
  J z;
  z.v = f;
  z.b = f1 * x.b;
  z.r = f1 * x.r;
  z.bb = f2 * sq(x.b) + f1 * x.bb;
  z.br = f2 * x.b * x.r + f1 * x.br;
  z.rr = f2 * sq(x.r) + f1 * x.rr;
  return z;
}
static J inv(J x) {
  I q = I(1) / x.v;
  return fun(x, q, -(sq(q)), I(2) * q * sq(q));
}
static J operator/(J x, J y) { return x * inv(y); }
static J Sin(J x) {
  I s = isin(x.v), c = icos(x.v);
  return fun(x, s, c, -s);
}
static J Cos(J x) {
  I s = isin(x.v), c = icos(x.v);
  return fun(x, c, -s, -c);
}
static J Sqrt(J x) {
  I s = isqrt(x.v);
  if (s.a <= 0)
    throw Bad();
  I h = I(0.5) / s;
  return fun(x, s, h, -(I(0.25) / (s * x.v)));
}
static J Asin(J x) {
  I c2 = I(1) - sq(x.v);
  I c = isqrt(c2);
  if (c.a <= 0)
    throw Bad();
  return fun(x, iasin(x.v), I(1) / c, x.v / (c * c2));
}
// sin(x)/x with its two derivatives, |x| <= 1.6, by the power series; the alternating tails are bounded by the first
// term left out
static J Sinc(J x) {
  I y = x.v;
  double m = max(fabs(y.a), fabs(y.b));
  if (m > 1.6)
    throw Bad();
  I y2 = sq(y), s(0), s1(0), s2(0);
  double f = 1;
  int N = 14;
  // sum (-1)^n y^(2n)/(2n+1)!, derivative sum (-1)^n 2n y^(2n-1)/(2n+1)!, second derivative sum (-1)^n 2n(2n-1)
  // y^(2n-2)/(2n+1)!
  vector<I> c(N);
  c[0] = I(1);
  for (int n = 1; n < N; n++)
    c[n] = -(c[n - 1] / I((2.0 * n) * (2 * n + 1)));
  for (int n = N - 1; n >= 0; n--)
    s = s * y2 + c[n];
  for (int n = N - 1; n >= 1; n--)
    s1 = s1 * y2 + c[n] * I(2.0 * n);
  s1 = s1 * y;
  for (int n = N - 1; n >= 1; n--)
    s2 = s2 * y2 + c[n] * I(2.0 * n * (2 * n - 1));
  double t = 1e-22;
  I e(-t, t);
  return fun(x, s + e, s1 + e, s2 + e);
} // first omitted terms: 1.6^28*28*27/29! < 1e-22
struct Q {
  J m, ka, T;
};
static Q eval(I be, I rh) {
  J b(be), r(rh);
  b.b = I(1);
  r.r = I(1);
  J two(I(2)), pi(PI), one(I(1));
  J sp = pi * b / (two * Cos(r));
  J ps = Asin(sp);
  J cp = Sqrt(one - sp * sp);
  J sc = Sinc(r);
  J K = pi * pi * sc * J(I(0.5)) - two * Cos(r) - two * r * Sin(r);
  J Wh = pi * cp * sc * J(I(0.5));
  J W = Wh + b * r, WL = Wh - b * r;
  J ph = ps - r;                                         // rho > 0 here; the trace is even in rho
  J aR = two * Cos(ph) / W, aL = two * Cos(ps + r) / WL; // cos(phi+delta) = -cos(psi+rho)
  Q q;
  q.ka = cp * K;
  q.m = Wh - cp * Sin(r) - Sqrt(one - b * b) + b * (ps - Asin(b));
  q.T = two - two * pi * (aL + aR) + aL * aR * (pi * pi - J(I(4)) * r * r);
  return q;
}
static int mval(I be, I rh, I &out) {
  I sp = PI * be / (I(2) * icos(rh));
  if (sp.a > 1)
    return 2;
  sp.b = min(sp.b, 1.0);
  sp.a = max(sp.a, 0.0);
  I c2 = I(1) - sq(sp);
  c2.a = max(c2.a, 0.0);
  I cp = isqrt(c2);
  I ps(pad(asin(sp.a), -1), pad(asin(sp.b), 1));
  J r(rh);
  I sc = Sinc(r).v;
  out = PI * cp * sc * I(0.5) - cp * isin(rh) - isqrt(I(1) - sq(be)) + be * (ps - iasin(be));
  return 1;
}
static double wid(I x) { return x.b - x.a; }
static double md(I x) { return (x.a + x.b) / 2; }
// zero of m(beta,.) for beta in an interval: interval Newton with the mean value form in beta
static bool rend(I be, I &out, double g) {
  double R = max(1e-9, 4 * wid(be));
  for (int k = 0; k < 30; k++) {
    I r(g - R, g + R);
    if (r.a < 0)
      r.a = 0;
    try {
      Q q = eval(be, r);
      if (q.m.r.b < 0) {
        Q c = eval(I(md(be)), I(g));
        I h = be - I(md(be));
        I val = c.m.v + eval(be, I(g)).m.b * h;
        I n = I(g) - val / q.m.r;
        if (n.a > r.a && n.b < r.b) {
          out = n;
          return true;
        }
      }
    } catch (Bad) {
    }
    R *= 2;
  }
  return false;
}
static double rfl(double b) {
  double lo = 1e-6, hi = acos(M_PI * b / 2) - 1e-9;
  for (int i = 0; i < 80; i++) {
    double m = (lo + hi) / 2;
    Q q = eval(I(b), I(m));
    if (md(q.m.v) > 0)
      lo = m;
    else
      hi = m;
  }
  return (lo + hi) / 2;
}
int main() {
  setbuf(stdout, 0);
  // beta_x: zero of m(beta,0+) = (kappa_pf-kappa_1)/pi
  double lo = 0.6, hi = 0.63;
  for (int i = 0; i < 60; i++) {
    double m = (lo + hi) / 2;
    if (md(eval(I(m), I(0)).m.v) > 0)
      lo = m;
    else
      hi = m;
  }
  double bx = lo;
  I M = eval(I(bx - 1e-9, bx + 1e-9), I(0)).m.b;
  I s1 = eval(I(bx - 1e-9), I(0)).m.v, s2 = eval(I(bx + 1e-9), I(0)).m.v;
  printf("beta_x in [%.9f, %.9f]: signs %d %d, slope < 0: %d\n", bx - 1e-9, bx + 1e-9, s1.a > 0, s2.b < 0, M.b < 0);
  // (b) kappa_end decreasing.  On [0.02, beta_x]: sign of kappa_end' ; near beta = 0: second derivative in beta of beta
  // -> kappa_A(beta, rho_end(beta))
  int N = 30000;
  bool ok = true;
  double worst = -1e9;
  double b0 = 0.02;
  for (int i = 0; i < N; i++) {
    I be(b0 + (bx + 1e-9 - b0) * i / N, b0 + (bx + 1e-9 - b0) * (i + 1) / N);
    be.a = dn(be.a);
    be.b = upw(be.b);
    double g = md(be) < bx - 1e-7 ? rfl(min(md(be), bx - 1e-8)) : 1e-7;
    I r;
    // close to beta_x the zero tends to 0 like a square root; there use the hull [0, rho_end at the left end]
    bool good = rend(be, r, g);
    if (!good) {
      if (be.b > bx - 2e-3) {
        I r2;
        double ba = be.a;
        if (ba < bx - 1e-7 && rend(I(ba), r2, rfl(ba))) {
          r = I(0, r2.b);
          good = true;
        }
      }
    }
    if (!good) {
      printf("rho_end fails at %.6f\n", be.a);
      ok = false;
      continue;
    }
    Q q = eval(be, r);
    I num = q.ka.b * q.m.r - q.ka.r * q.m.b; // kappa_end' = num/m_r with m_r < 0
    // m_r and kappa_r vanish at rho = 0 (even functions): divide both by rho through the mean value theorem
    if (r.a <= 1e-3) {
      Q w = eval(be, I(0, r.b));
      num = q.ka.b * w.m.rr - w.ka.rr * q.m.b;
      if (!(num.a > 0)) {
        ok = false;
        printf("num near the end %.6f [%g,%g]\n", be.a, num.a, num.b);
      }
      I d = num / w.m.rr;
      worst = max(worst, d.b);
      if (!(w.m.rr.b < 0))
        ok = false;
      continue;
    }
    if (!(q.m.r.b < 0 && num.a > 0)) {
      ok = false;
      printf("fails at %.6f\n", be.a);
    }
    I d = num / q.m.r;
    worst = max(worst, d.b);
  }
  printf("(b) kappa_end' <= %.4f on [0.02, beta_x], %d intervals: %d\n", worst, N, ok);
  // on [0, 0.02]: second derivative
  {
    double w1 = -1e9, w2 = 1e9;
    bool o2 = true;
    int n = 400;
    for (int i = 0; i < n; i++) {
      I be(0.02 * i / n, 0.02 * (i + 1) / n);
      I r;
      if (!rend(be, r, rfl(md(be) + 1e-12))) {
        o2 = false;
        continue;
      }
      Q q = eval(be, r);
      I r1 = -(q.m.b / q.m.r);
      I r2 = -((q.m.bb + I(2) * q.m.br * r1 + q.m.rr * sq(r1)) / q.m.r);
      I d2 = q.ka.bb + I(2) * q.ka.br * r1 + q.ka.rr * sq(r1) + q.ka.r * r2;
      w1 = max(w1, d2.b);
      w2 = min(w2, d2.a);
    }
    printf("    second derivative of kappa_end on [0, 0.02] in [%.3f, %.3f]: negative %d\n", w2, w1, o2 && w1 < 0);
  }
  {
    I r;
    rend(I(0), r, M_PI / 6);
    printf(
        "    rho_end(0) in [%.12f, %.12f] (pi/6 = %.12f), kappa_end(0) in [%.12f, %.12f] (4 pi/3 - sqrt 3 = %.12f)\n",
        r.a, r.b, M_PI / 6, eval(I(0), r).ka.v.a, eval(I(0), r).ka.v.b, 4 * M_PI / 3 - sqrt(3.));
  }
  // (c) d_r T < 0 on the part of [0,beta_x] x (0, 0.5248] where m >= 0
  {
    struct B {
      double a, b, c, d;
    };
    vector<B> st;
    int nb = 40, nr = 40;
    for (int i = 0; i < nb; i++)
      for (int j = 0; j < nr; j++)
        st.push_back({(bx + 1e-9) * i / nb, (bx + 1e-9) * (i + 1) / nb, 0.5248 * j / nr, 0.5248 * (j + 1) / nr});
    long n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    bool o = true;
    while (!st.empty()) {
      B x = st.back();
      st.pop_back();
      bool done = false;
      I mv;
      int st_ = mval(I(x.a, x.b), I(x.c, x.d), mv);
      if (st_ == 2) {
        n0++;
        continue;
      }
      if (mv.b < 0) {
        n1++;
        continue;
      }
      try {
        Q q = eval(I(x.a, x.b), I(x.c, x.d));
        if (q.m.v.b < 0) {
          n1++;
          done = true;
        } else if (x.c == 0) {
          if (q.T.rr.b < 0) {
            n3++;
            done = true;
          }
        } else if (q.T.r.b < 0) {
          n2++;
          done = true;
        }
      } catch (Bad) {
      }
      if (!done) {
        if (x.b - x.a < 1e-7) {
          o = false;
          printf("  box fails %.6f %.6f\n", x.a, x.c);
          break;
        }
        double mb = (x.a + x.b) / 2, mr = (x.c + x.d) / 2;
        if ((x.b - x.a) > (x.d - x.c)) {
          st.push_back({x.a, mb, x.c, x.d});
          st.push_back({mb, x.b, x.c, x.d});
        } else {
          st.push_back({x.a, x.b, x.c, mr});
          st.push_back({x.a, x.b, mr, x.d});
        }
      }
    }
    double rm = 0;
    for (int i = 0; i < 200; i++)
      rm = max(rm, rfl(bx * i / 200));
    printf("(c) d_rho T < 0: boxes outside the domain sin(psi) <= 1: %ld, with m < 0: %ld, with d_rho T < 0: %ld, "
           "touching rho = 0 with d_rho^2 T < 0: %ld: %d; largest rho_end %.6f\n",
           n0, n1, n2, n3, o, rm);
  }
  // T+2 along the end curve
  {
    int n = 20000;
    int st = 0;
    double z1a = 0, z1b = 0, z2a = 0, z2b = 0;
    bool o = true;
    int phase = 0; // 0 positive, 1 decreasing through zero, 2 negative, 3 increasing, 4 positive
    for (int i = 0; i < n; i++) {
      I be((bx - 1e-3) * i / n, (bx - 1e-3) * (i + 1) / n);
      be.b = upw(be.b);
      I r;
      if (!rend(be, r, rfl(md(be)))) {
        o = false;
        printf("  r fails\n");
        break;
      }
      Q q = eval(be, r);
      I t = q.T.v + I(2);
      I d = q.T.b - q.T.r * q.m.b / q.m.r;
      if (phase == 0) {
        if (t.a > 0)
          continue;
        if (d.b < 0) {
          phase = 1;
          z1a = be.a;
        } else {
          o = false;
          printf("  phase 0 at %.6f\n", be.a);
          break;
        }
      }
      if (phase == 1) {
        if (t.b < 0) {
          phase = 2;
          z1b = be.a;
          continue;
        }
        if (!(d.b < 0)) {
          o = false;
          printf("  phase 1 at %.6f\n", be.a);
          break;
        }
        continue;
      }
      if (phase == 2) {
        if (t.b < 0)
          continue;
        if (d.a > 0) {
          phase = 3;
          z2a = be.a;
        } else {
          o = false;
          printf("  phase 2 at %.6f\n", be.a);
          break;
        }
      }
      if (phase == 3) {
        if (t.a > 0) {
          phase = 4;
          z2b = be.a;
          continue;
        }
        if (!(d.a > 0)) {
          o = false;
          printf("  phase 3 at %.6f\n", be.a);
          break;
        }
        continue;
      }
      if (phase == 4) {
        if (!(t.a > 0)) {
          o = false;
          printf("  phase 4 at %.6f\n", be.a);
          break;
        }
      }
    }
    // last piece up to beta_x: rho in [0, rho_end(bx-1e-3)]
    I r;
    rend(I(bx - 1e-3), r, rfl(bx - 1e-3));
    I be(bx - 1e-3, bx + 1e-9);
    I t(1e9, -1e9);
    for (int k = 0; k < 200; k++) {
      I rr(r.b * k / 200, r.b * (k + 1) / 200);
      rr.b = upw(rr.b);
      t = hull(t, eval(be, rr).T.v);
    }
    // zeros
    auto bisect = [&](double a, double b, int sg) {
      for (int i = 0; i < 60; i++) {
        double m = (a + b) / 2;
        I q;
        rend(I(m), q, rfl(m));
        I w = eval(I(m), q).T.v + I(2);
        if (sg * md(w) > 0)
          a = m;
        else
          b = m;
      }
      return (a + b) / 2;
    };
    double B1 = bisect(z1a - 1e-4, z1b + 1e-4, 1), B2 = bisect(z2a - 1e-4, z2b + 1e-4, -1);
    bool sg = true;
    for (int k = 0; k < 2; k++) {
      double B = k ? B2 : B1;
      I q;
      rend(I(B - 1e-11), q, rfl(B));
      I u = eval(I(B - 1e-11), q).T.v + I(2);
      rend(I(B + 1e-11), q, rfl(B));
      I w = eval(I(B + 1e-11), q).T.v + I(2);
      sg = sg && (k ? (u.b < 0 && w.a > 0) : (u.a > 0 && w.b < 0));
    }
    I q1;
    rend(I(B1), q1, rfl(B1));
    I q2;
    rend(I(B2), q2, rfl(B2));
    printf("    T+2 on the end curve: + , zero, - , zero, +: %d (phase %d); T on the last piece >= %.4f\n    beta_1 = "
           "%.12f, beta_2 = %.12f (within 1e-11: %d); kappa there %.6f, %.6f\n",
           o, phase, t.a, B1, B2, sg, md(eval(I(B1), q1).ka.v), md(eval(I(B2), q2).ka.v));
    // kappa_pd decreasing, and its distance to the end
    int n3 = 3000;
    bool o3 = true;
    double w = -1e9;
    for (int i = 0; i < n3; i++) {
      I be(B1 + (B2 - B1) * i / n3, B1 + (B2 - B1) * (i + 1) / n3);
      be.a = dn(be.a);
      be.b = upw(be.b);
      double m = md(be);
      double lo = 1e-3, hi = rfl(m);
      for (int k = 0; k < 60; k++) {
        double x = (lo + hi) / 2;
        if (md(eval(I(m), I(x)).T.v) > -2)
          lo = x;
        else
          hi = x;
      }
      double g = (lo + hi) / 2;
      double R = 1e-6;
      I r;
      bool f = false;
      for (int k = 0; k < 20 && !f; k++) {
        I rr(g - R, g + R);
        Q q = eval(be, rr);
        if (q.T.r.b < 0) {
          I val = eval(I(m), I(g)).T.v + I(2) + eval(be, I(g)).T.b * (be - I(m));
          I nn = I(g) - val / q.T.r;
          if (nn.a > rr.a && nn.b < rr.b) {
            r = nn;
            f = true;
          }
        }
        R *= 2;
      }
      if (!f) {
        o3 = false;
        continue;
      }
      Q q = eval(be, r);
      I d = q.ka.b - q.ka.r * q.T.b / q.T.r;
      w = max(w, d.b);
      I e;
      double bb = m - 0.013;
      I be2(be.a - 0.013, be.b - 0.013);
      if (!rend(be2, e, rfl(bb)))
        o3 = false;
      else {
        I k2 = eval(be2, e).ka.v;
        if (!(k2.a > q.ka.v.b)) {
          o3 = false;
          printf("  distance fails at %.6f\n", be.a);
        }
      }
    }
    printf("    kappa_pd' <= %.4f on [beta_1, beta_2] and kappa_end(beta - 0.013) > kappa_pd(beta), %d intervals: %d\n",
           w, n3, o3);
  }
  // (e) kappa = 2
  {
    auto bof = [&](double r) {
      double lo = 1e-4, hi = 2 / M_PI * cos(r) - 1e-9;
      for (int i = 0; i < 70; i++) {
        double m = (lo + hi) / 2;
        if (md(eval(I(m), I(r)).ka.v) > 2)
          lo = m;
        else
          hi = m;
      }
      return (lo + hi) / 2;
    };
    double lo = 0.3, hi = 0.6;
    for (int i = 0; i < 60; i++) {
      double m = (lo + hi) / 2;
      if (md(eval(I(bof(m)), I(m)).m.v) > 0)
        lo = m;
      else
        hi = m;
    }
    double re = lo;
    int n = 4000;
    bool o = true;
    double mT = 1e9, mp = 1e9;
    for (int i = 0; i < n; i++) {
      I r((re + 1e-10) * i / n, (re + 1e-10) * (i + 1) / n);
      r.b = upw(r.b);
      double m = md(r), g = bof(m), R = 1e-6;
      I b;
      bool f = false;
      for (int k = 0; k < 20 && !f; k++) {
        I bb(g - R, g + R);
        Q q = eval(bb, r);
        if (q.ka.b.b < 0) {
          I val = eval(I(g), I(m)).ka.v - I(2) + eval(I(g), r).ka.r * (r - I(m));
          I nn = I(g) - val / q.ka.b;
          if (nn.a > bb.a && nn.b < bb.b) {
            b = nn;
            f = true;
          }
        }
        R *= 2;
      }
      if (!f) {
        o = false;
        printf("  beta(rho) fails %.4f\n", m);
        continue;
      }
      Q q = eval(b, r);
      mT = min(mT, q.T.v.a);
      if (i < n - 1)
        mp = min(mp, q.m.v.a);
      I db, dT;
      if (r.a == 0 || m < 0.02) {
        Q z = eval(b, I(0, r.b)); // divided by rho
        I kr = z.ka.rr, Tr = z.T.rr;
        db = -(kr / q.ka.b);
        dT = Tr + q.T.b * db;
      } else {
        db = -(q.ka.r / q.ka.b);
        dT = q.T.r + q.T.b * db;
      }
      if (!(db.b < 0 && dT.b < 0)) {
        o = false;
        printf("  sign fails at rho %.5f: [%g,%g] [%g,%g]\n", m, db.a, db.b, dT.a, dT.b);
      }
    }
    double be = bof(re), bs = bof(0);
    I b1(be - 1e-12, be + 1e-12);
    printf("(e) kappa = 2: rho_end = %.12f, beta from %.12f to %.12f; d beta/d rho < 0 and d T/d rho < 0 (divided by "
           "rho near 0): %d; T >= %.4f\n    limit of the rotation number at the end %.9f\n",
           re, bs, be, o, mT, acos(md(eval(I(be), I(re)).T.v) / 2) / (2 * M_PI));
  }
}
