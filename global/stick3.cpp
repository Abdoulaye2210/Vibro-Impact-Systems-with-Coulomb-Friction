// The stick map Gamma(s, beta) at kappa = 2: orbits of period three for 0.3895 <= beta <= 0.4 (interval arithmetic,
// ival.hpp).
//
// For the release at rest at s at the time -a, a = arccos(beta), the particle hits the right, the left and the right
// wall, reverses its velocity and comes to rest at x; Gamma = -x.  Jets of degree 4 in (s, beta) are enclosed on boxes,
// with mean value forms around the center of the box for all intermediate quantities.  The program proves, with u =
// Gamma^3(s) - s, s0 = -0.663872169003682, b0 = 0.391222975455436 (the saddle-node point of cap_stick_measure.py):
//  1. on |s - s0| <= 0.004, |beta - b0| <= 0.0004: u_ss < 0 and u_beta < 0;
//  2. for every beta in [0.3895, 0.4]: on the core [Gamma(c), Gamma^2(c)] the sequence of events is the one above, the
//  core is invariant,
//     Gamma has one critical point c there (Gamma' < 0 to the left, > 0 to the right, Gamma'' > 0 near c), and Gamma(s)
//     < s for s >= c;
//  3. for b0 - 1e-12 <= beta <= 0.4: on [p, p'] (p the fixed point, p' > c its other preimage) u = 0 only at p and in
//  the box of 1;
//  4. for 0.3895 <= beta <= b0: u(s0 + 0.02) < 0, and u(s0) > 0 if beta <= b0 - 0.0002.
// Build: g++ -O2 -ffp-contract=off -o stick3 stick3.cpp      Run: ./stick3 > ../logs/stick3.log
#include "ival.hpp"
#include <ctime>
static const int N = 4;
typedef Jet<N> J;
static I Is(const I &x) { return isin(x); }
static I Ic(const I &x) { return icos(x); }
static const double S0 = -0.663872169003682, B0 = 0.391222975455436;

template <class T, class Sn, class Cs>
static T posn(const T &t, const T &t0, const T &x0, const T &v0, const T &eb2, Sn sn, Cs cs) {
  T d = t - t0;
  return x0 + d * v0 - cs(t) + cs(t0) - d * sn(t0) - d * d * eb2;
}
template <class T, class Sn> static T vel(const T &t, const T &t0, const T &v0, const T &eb, Sn sn) {
  return v0 + sn(t) - sn(t0) - (t - t0) * eb;
}

struct Keep {
  int mode;
  std::vector<J> v;
  size_t pos;
  I ds, db;
} K = {0, {}, 0, I(0), I(0)};
static J keep(const J &q) { // mean value form of all coefficients of order < N around the center of the box
  if (K.mode == 1) {
    K.v.push_back(q);
    return q;
  }
  if (K.mode != 2)
    return q;
  const J &m = K.v[K.pos++];
  J r = q;
  for (int n = N - 1; n >= 0; n--)
    for (int i = 0; i <= n; i++) {
      int j = n - i;
      r(i, j) = meet(r(i, j), m(i, j) + I(i + 1) * r(i + 1, j) * K.ds + I(j + 1) * r(i, j + 1) * K.db);
    }
  return r;
}
static void floats(double s, double b, double *out) { // approximate event times
  double r = 1, a = acos(b), t0 = -a, x0 = s, v0 = 0;
  int e[5] = {1, -1, 1, -1, 1};
  for (int k = 0; k < 5; k++) {
    double eb = e[k] * b, S = sin(t0), C = cos(t0);
    auto f = [&](double t) {
      double d = t - t0;
      return k < 3 ? x0 + d * v0 - cos(t) + C - d * S - d * d * eb / 2 - r * e[k] : v0 + sin(t) - S - d * eb;
    };
    double u = t0 + 1e-6, fu = f(u);
    bool found = false;
    while (u < t0 + 12) {
      double w = u + 0.02, fw = f(w);
      if (fu * fw <= 0) {
        double lo = u, hi = w;
        for (int i = 0; i < 48; i++) {
          double m = (lo + hi) / 2;
          if ((f(m) > 0) == (fu > 0))
            lo = m;
          else
            hi = m;
        }
        u = (lo + hi) / 2;
        found = true;
        break;
      }
      u = w;
      fu = fw;
    }
    if (!found)
      throw Bad{"float"};
    double d = u - t0;
    out[k] = u;
    if (k < 3) {
      double v = v0 + sin(u) - S - d * eb;
      x0 = r * e[k];
      v0 = -v;
      t0 = u;
    } else {
      x0 = x0 + d * v0 - cos(u) + C - d * S - d * d * eb / 2;
      v0 = 0;
      t0 = u;
    }
  }
}
static void speed_positive(const I &t0, const I &v0, const I &t1, int e, const I &b, const I &a, bool start0) {
  // e v > 0 strictly between t0 and t1: minima of e v where e cos t = b, e sin t < 0
  for (int n = -2; n < 6; n++) {
    I t = (e > 0 ? -a : PI - a) + I(2 * n) * PI;
    if (t.b < t0.a || t.a > t1.b)
      continue;
    if (start0 && !has0(t - t0)) {
    } else if (start0)
      continue;
    I w = vel(t, t0, v0, b * I(e), Is) * I(e);
    if (!(w.a > 0))
      throw Bad{"speed"};
  }
  if (!start0 && !((v0 * I(e)).a > 0))
    throw Bad{"speed at the start"};
}
static J gamma_jet(const J &sj, const J &bj) {
  I s = sj.c[0], b = bj.c[0], a = iacos(b);
  double g[5];
  floats(mid(s), mid(b), g);
  auto js = [](const J &x) { return jsin<N, I>(x); };
  auto jc = [](const J &x) { return jcos<N, I>(x); };
  J aj = keep(implicit_time<N, I>([&](const J &t) { return jc(t) - bj; }, -isin(a), a));
  a = aj.c[0];
  J t0j = -aj, x0j = sj, v0j;
  I t0 = -a, x0 = s, v0(0);
  int es[5] = {1, -1, 1, -1, 1};
  for (int k = 0; k < 5; k++) {
    int e = es[k];
    I eb = b * I(e), eb2 = eb * I(0.5);
    J ebj = scale(bj, I(e)), eb2j = scale(bj, I(0.5 * e));
    I T;
    J tj;
    if (k < 3) {
      I w(e);
      T = newton([&](const I &t) { return posn(t, t0, x0, v0, eb2, Is, Ic) - w; },
                 [&](const I &t) { return vel(t, t0, v0, eb, Is); }, g[k]);
      for (int rep = 0; rep < 2; rep++) {
        tj = keep(implicit_time<N, I>([&](const J &t) { return posn(t, t0j, x0j, v0j, eb2j, js, jc) - J(w); },
                                      vel(T, t0, v0, eb, Is), T));
        T = tj.c[0];
      }
      J vj = keep(vel(tj, t0j, v0j, ebj, js));
      speed_positive(t0, v0, T, e, b, a, k == 0);
      if (!((vj.c[0] * I(e)).a > 0))
        throw Bad{"impact speed"};
      t0j = tj;
      x0j = J(w);
      v0j = -vj;
      t0 = T;
      x0 = w;
      v0 = v0j.c[0];
    } else {
      auto acc = [&](const I &t) { return icos(t) - eb; };
      T = newton([&](const I &t) { return vel(t, t0, v0, eb, Is); }, acc, g[k]);
      for (int rep = 0; rep < 2; rep++) {
        tj = keep(implicit_time<N, I>([&](const J &t) { return vel(t, t0j, v0j, ebj, js); }, acc(T), T));
        T = tj.c[0];
      }
      I c = icos(T);
      if (k == 3) {
        if (!(c.a > b.b))
          throw Bad{"reversal"};
      } else if (!(mag(c) < b.a && isin(T).a > 0 && T.a > (I(2) * PI + a).b && T.b < (I(3) * PI - a).a))
        throw Bad{"stick"};
      speed_positive(t0, v0, T, e, b, a, k == 4);
      J xj = keep(posn(tj, t0j, x0j, v0j, eb2j, js, jc));
      if (!(mag(xj.c[0]) < 1))
        throw Bad{"position"};
      t0j = tj;
      x0j = xj;
      v0j = J(I(0));
      t0 = T;
      x0 = xj.c[0];
      v0 = I(0);
    }
  }
  return -x0j;
}
static J gam(const I &s, const I &b) { // on a box: center pass, then the box with mean value forms
  double sm = mid(s), bm = mid(b);
  try {
    K.mode = 1;
    K.v.clear();
    gamma_jet(J::var(0, I(sm)), J::var(1, I(bm)));
    K.mode = 2;
    K.pos = 0;
    K.ds = s - I(sm);
    K.db = b - I(bm);
    J r = gamma_jet(J::var(0, s), J::var(1, b));
    K.mode = 0;
    return r;
  } catch (Bad &) {
    K.mode = 0;
    throw;
  }
}
static J comp(const J &g, const J &in) { // g(in(s, beta), beta)
  J u = in.tail(), w = J::var(1, I(0)), out(g.c[0]);
  std::vector<J> pu(N + 1, J(I(1))), pw(N + 1, J(I(1)));
  for (int i = 1; i <= N; i++) {
    pu[i] = pu[i - 1] * u;
    pw[i] = pw[i - 1] * w;
  }
  for (int n = 1; n <= N; n++)
    for (int j = 0; j <= n; j++)
      out = out + scale(pu[n - j] * pw[j], g(n - j, j));
  return out;
}
struct U {
  I v, us, ub, uss;
};
static U u3(const I &s, const I &b) {
  J g1 = gam(s, b), x2 = comp(gam(g1.c[0], b), g1), w = comp(gam(x2.c[0], b), x2);
  I sm(mid(s)), bm(mid(b));
  I y = gam(gam(gam(sm, bm).c[0], bm).c[0], bm).c[0];
  U r;
  r.us = w(1, 0) - I(1);
  r.ub = w(0, 1);
  r.uss = I(2) * w(2, 0);
  r.v = y - sm + r.us * (s - sm) + r.ub * (b - bm);
  return r;
}
static I critical(const I &b, double c0) { // the critical point for beta in b
  double m = c0;
  for (int i = 0; i < 6; i++) {
    J g = gam(I(m), I(mid(b)));
    m -= mid(g(1, 0)) / (2 * mid(g(2, 0)));
  }
  double r = 1e-12 + 4 * wid(b);
  for (int i = 0; i < 40; i++, r *= 1.5) {
    I C(m - r, m + r);
    I Y = I(m) - gam(I(m), b)(1, 0) / (I(2) * gam(C, b)(2, 0));
    if (inside(Y, C))
      return Y;
  }
  throw Bad{"critical point"};
}
static I fixedp(const I &b, double p0) {
  double m = p0;
  for (int i = 0; i < 6; i++) {
    J g = gam(I(m), I(mid(b)));
    m -= (mid(g(0, 0)) - m) / (mid(g(1, 0)) - 1);
  }
  double r = 1e-12 + 4 * wid(b);
  for (int i = 0; i < 40; i++, r *= 1.5) {
    I C(m - r, m + r);
    I Y = I(m) - (gam(I(m), b)(0, 0) - I(m)) / (gam(C, b)(1, 0) - I(1));
    if (inside(Y, C))
      return Y;
  }
  throw Bad{"fixed point"};
}
struct B {
  double s1, s2, x, y;
};
static bool split(std::vector<B> &st, const B &q, double ratio = 1.2) {
  if (q.s2 - q.s1 < 1e-9)
    return false;
  if (q.s2 - q.s1 > ratio * (q.y - q.x)) {
    double m = (q.s1 + q.s2) / 2;
    st.push_back({q.s1, m, q.x, q.y});
    st.push_back({m, q.s2, q.x, q.y});
  } else {
    double m = (q.x + q.y) / 2;
    st.push_back({q.s1, q.s2, q.x, m});
    st.push_back({q.s1, q.s2, m, q.y});
  }
  return true;
}
int main() {
  setbuf(stdout, 0);
  clock_t t0 = clock();
  auto sec = [&]() { return double(clock() - t0) / CLOCKS_PER_SEC; };
  J g = gam(I(-0.60038458830979), I(0.4));
  printf("check at beta = 0.4: Gamma(c) in [%.13f, %.13f], Gamma'(c) in [%.2e, %.2e], Gamma''(c)/2 in [%.8f, %.8f]\n",
         g(0, 0).a, g(0, 0).b, g(1, 0).a, g(1, 0).b, g(2, 0).a, g(2, 0).b);
  U q0 = u3(I(S0), I(B0));
  printf("at (s0, b0): u in [%.2e, %.2e], u_s in [%.2e, %.2e], u_beta in [%.6f, %.6f], u_ss in [%.5f, %.5f]\n", q0.v.a,
         q0.v.b, q0.us.a, q0.us.b, q0.ub.a, q0.ub.b, q0.uss.a, q0.uss.b);
  { // 1
    std::vector<B> st(1, B{S0 - 0.004, S0 + 0.004, B0 - 0.0004, B0 + 0.0004});
    long n = 0;
    bool ok = true;
    double m1 = -1e9, m2 = -1e9;
    while (!st.empty() && ok) {
      B q = st.back();
      st.pop_back();
      n++;
      bool good = false;
      try {
        U r = u3(I(q.s1, q.s2), I(q.x, q.y));
        if (r.uss.b < 0 && r.ub.b < 0) {
          good = true;
          m1 = std::max(m1, r.uss.b);
          m2 = std::max(m2, r.ub.b);
        }
      } catch (Bad &) {
      }
      if (!good && !split(st, q)) {
        ok = false;
        printf("  not decided near %.8f %.8f\n", q.s1, q.x);
      }
    }
    printf("1. u_ss <= %.2f and u_beta <= %.3f on the box: %d (%ld boxes, %.0f s)\n", m1, m2, ok, n, sec());
  }
  { // 2 and 3
    int nb = 42;
    double lo = 0.3895, hi = 0.4;
    bool ok2 = true, ok3 = true;
    long n2 = 0, n3 = 0, k1 = 0, k2 = 0, k3 = 0;
    double worst = 1e9;
    for (int i = 0; i < nb; i++) {
      double x0 = lo + (hi - lo) * i / nb, y0 = i == nb - 1 ? hi : lo + (hi - lo) * (i + 1) / nb;
      I b(x0, y0);
      double d = (x0 + y0) / 2 - 0.4;
      I c, p, L, H, G4;
      // the slab is divided until the enclosures of c, p and of the end points of the core exist
      double Lm = 1e9, Um = -1e9, c1 = 1e9, c2 = -1e9, p1 = 1e9, p2 = -1e9;
      bool inv = true;
      int parts = 8;
      double pr = 1e9;
      for (int k = 0; k < parts; k++) {
        I bk(x0 + (y0 - x0) * k / parts, k == parts - 1 ? y0 : x0 + (y0 - x0) * (k + 1) / parts);
        double dk = mid(bk) - 0.4;
        c = critical(bk, -0.600385 + 6.05 * dk);
        p = fixedp(bk, -0.684323 + 5.55 * dk);
        L = gam(c, bk).c[0];
        H = gam(L, bk).c[0];
        G4 = gam(H, bk).c[0];
        inv = inv && L.b < p.a && p.b < c.a && c.b < H.a && G4.b < H.a && G4.a > p.b;
        Lm = std::min(Lm, L.a);
        Um = std::max(Um, H.b);
        c1 = std::min(c1, c.a);
        c2 = std::max(c2, c.b);
        p1 = std::min(p1, p.a);
        p2 = std::max(p2, p.b);
      }
      if (!inv) {
        ok2 = false;
        printf("  core not invariant near beta = %.6f\n", x0);
      }
      std::vector<B> st;
      int m = 40;
      for (int k = 0; k < m; k++)
        st.push_back({Lm + (Um - Lm) * k / m, k == m - 1 ? Um : Lm + (Um - Lm) * (k + 1) / m, x0, y0});
      while (!st.empty() && ok2) {
        B q = st.back();
        st.pop_back();
        n2++;
        bool good = false;
        try {
          J r = gam(I(q.s1, q.s2), I(q.x, q.y));
          I g1 = r(1, 0), g2 = r(2, 0);
          good = q.s2 <= c1 ? g1.b < 0 : (q.s1 >= c2 ? g1.a > 0 : g2.a > 0);
          if (good && q.s2 > c1) {
            I df = r(0, 0) - I(q.s1, q.s2);
            good = df.b < 0;
            if (good)
              worst = std::min(worst, -df.b);
          }
        } catch (Bad &) {
        }
        if (!good && !split(st, q)) {
          ok2 = false;
          printf("  2 not decided near %.8f %.8f\n", q.s1, q.x);
        }
      }
      if (y0 < B0 - 1e-12)
        continue;
      double xx = std::max(x0, B0 - 1e-12);
      I bb(xx, y0);
      double q1 = c2 + 0.005;
      for (int k = 0; k < 60; k++) {
        bool good = false;
        try {
          bool all = true;
          for (int w = 0; w < parts; w++) {
            I bk(xx + (y0 - xx) * w / parts, w == parts - 1 ? y0 : xx + (y0 - xx) * (w + 1) / parts);
            if (!(gam(I(q1), bk).c[0].a > p2)) {
              all = false;
              break;
            }
          }
          good = all;
        } catch (Bad &) {
        }
        if (good)
          break;
        q1 += 0.002;
      }
      st.clear();
      double q00 = p1 - 1e-4;
      m = 60;
      for (int k = 0; k < m; k++)
        st.push_back({q00 + (q1 - q00) * k / m, k == m - 1 ? q1 : q00 + (q1 - q00) * (k + 1) / m, xx, y0});
      while (!st.empty() && ok3) {
        B q = st.back();
        st.pop_back();
        n3++;
        if (q.s1 >= S0 - 0.004 && q.s2 <= S0 + 0.004 && q.y <= B0 + 0.0004) {
          k3++;
          continue;
        }
        bool good = false;
        try {
          U r = u3(I(q.s1, q.s2), I(q.x, q.y));
          if (r.v.a > 0 || r.v.b < 0) {
            k1++;
            good = true;
          } else if (r.us.b < 0 && q.s1 > p1 - 0.004 && q.s2 < p2 + 0.004) {
            k2++;
            good = true;
          }
        } catch (Bad &) {
        }
        if (!good && !split(st, q)) {
          ok3 = false;
          printf("  3 not decided near %.8f %.8f\n", q.s1, q.x);
        }
      }
    }
    printf("2. 0.3895 <= beta <= 0.4: core invariant, one critical point, Gamma(s) < s - %.4f for s >= c: %d (%ld "
           "boxes)\n",
           worst, ok2, n2);
    printf("3. b0 <= beta <= 0.4: u = 0 on [p, p'] only at p and in the box of 1: %d (%ld boxes: %ld with u != 0, %ld "
           "with u_s < 0 near p, %ld in the box of 1; %.0f s)\n",
           ok3, n3, k1, k2, k3, sec());
  }
  { // 4
    std::vector<B> st;
    st.push_back({0, 1, 0.3895, B0 + 1e-12});
    long n = 0;
    bool ok = true;
    while (!st.empty() && ok) {
      B q = st.back();
      st.pop_back();
      n++;
      bool good = false;
      try {
        I b(q.x, q.y);
        good = u3(I(S0 + 0.02), b).v.b < 0 && (q.x >= B0 - 0.0002 || u3(I(S0), b).v.a > 0);
      } catch (Bad &) {
      }
      if (!good) {
        if (q.y - q.x < 1e-9) {
          ok = false;
          printf("  4 not decided near %.8f\n", q.x);
        }
        double m = (q.x + q.y) / 2;
        if (q.x < B0 - 0.0002 && q.y > B0 - 0.0002)
          m = B0 - 0.0002;
        st.push_back({0, 1, q.x, m});
        st.push_back({0, 1, m, q.y});
      }
    }
    printf("4. 0.3895 <= beta <= b0: u(s0 + 0.02) < 0, and u(s0) > 0 for beta <= b0 - 0.0002: %d (%ld intervals, %.0f "
           "s)\n",
           ok, n, sec());
  }
}
