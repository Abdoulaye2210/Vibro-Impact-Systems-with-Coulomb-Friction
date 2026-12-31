// A horseshoe of the reduced map g around the saddle S1 with loops of 1, 7 and 9 flights (interval arithmetic).
//
// Coordinates (u, s): (phi, E) = (phi_1, E_1) + u e_u + s e_s with S1 = (phi_1, E_1) and eigenvectors e_u, e_s of
// Dg(S1), all taken at the center of the parameter box.  Six nodes Q = {s0 <= s <= s1, L(s) <= u <= R(s)}, L and R
// piecewise linear, and seventeen transitions Q -> Q' of n = 1, 7 or 9 flights.  For each transition the program
// chooses in floating point a strip of Q between two polygonal lines, over the whole range of s, and proves for all
// parameters |beta - b0| <= db, |kappa - k0| <= dk:
//   (i)   the n flights that start in the strip are free of velocity zeros;
//   (ii)  g^n maps the two lines to different sides of Q': u' > R'(s') on one of them and u' < L'(s') on the other;
//   (iii) the points of the image of the strip with L'(s') <= u' <= R'(s') have s0' < s' < s1';
//   (iv)  the strips of one node are pairwise disjoint and lie strictly between L and R.
// The entropy per flight is the number h for which the matrix with the entries sum e^{-h n} over the transitions has
// the spectral radius 1. Build: g++ -O2 -std=c++17 -ffp-contract=off -o horse horse.cpp      Run: ./horse b0 k0 db dk
#include "ival.hpp"
#include <cstdlib>
#include <ctime>
#include <string>
typedef Jet<2, I> J;
struct Keep {
  int mode;
  std::vector<J> v;
  size_t pos;
  I d1, d2;
} K = {0, {}, 0, I(0), I(0)};
static J keep(const J &q) {
  if (K.mode == 1) {
    K.v.push_back(q);
    return q;
  }
  if (K.mode != 2)
    return q;
  const J &m = K.v[K.pos++];
  J r = q;
  for (int n = 1; n >= 0; n--)
    for (int i = 0; i <= n; i++) {
      int j = n - i;
      r(i, j) = meet(r(i, j), m(i, j) + I(i + 1) * r(i + 1, j) * K.d1 + I(j + 1) * r(i, j + 1) * K.d2);
    }
  return r;
}
static I BE, KA;                                // parameters
static double PH1, E1, P11, P12, P21, P22, DET; // S1 and the eigenvectors
// ------------------------------------------------------------------ floating point version
static bool fstep(double &ph, double &W, double b, double k) {
  double lo = 0, a = acos(b), sp = sin(ph), cp = cos(ph), first = fmod(M_PI - a - ph, 2 * M_PI);
  if (first <= 1e-14)
    first += 2 * M_PI;
  double s1 = first;
  for (int it = 0; it < 60; it++) {
    double u1 = W - sin(ph + s1) + sp - b * s1, d1 = W * s1 + cos(ph + s1) - cp + s1 * sp - .5 * b * s1 * s1;
    if (u1 > 0 && d1 < k) {
      lo = s1;
      s1 += 2 * M_PI;
      continue;
    }
    double hi = s1;
    if (u1 <= 0) {
      double m = std::max(s1 - (2 * M_PI - 2 * a), lo);
      if (W - sin(ph + m) + sp - b * m <= 0)
        return false;
      double x0 = m, x1 = s1;
      for (int i = 0; i < 50; i++) {
        double x = .5 * (x0 + x1);
        if (W - sin(ph + x) + sp - b * x > 0)
          x0 = x;
        else
          x1 = x;
      }
      hi = x0;
      if (W * hi + cos(ph + hi) - cp + hi * sp - .5 * b * hi * hi < k)
        return false;
    }
    double s = .5 * (lo + hi);
    for (int i = 0; i < 100; i++) {
      double f = W * s + cos(ph + s) - cp + s * sp - .5 * b * s * s - k;
      if (f > 0)
        hi = s;
      else
        lo = s;
      double u = W - sin(ph + s) + sp - b * s, sn = u > 1e-12 ? s - f / u : .5 * (lo + hi);
      if (!(sn > lo && sn < hi))
        sn = .5 * (lo + hi);
      if (fabs(sn - s) < 1e-15) {
        s = sn;
        break;
      }
      s = sn;
    }
    double u = W - sin(ph + s) + sp - b * s;
    if (u <= 0)
      return false;
    ph += s - M_PI;
    W = u;
    return true;
  }
  return false;
}
static bool fmap(double u, double s, int n, double b, double k, double &u2, double &s2) {
  double ph = PH1 + P11 * u + P12 * s, E = E1 + P21 * u + P22 * s;
  if (E <= 0)
    return false;
  double W = sqrt(2 * E);
  for (int i = 0; i < n; i++)
    if (!fstep(ph, W, b, k))
      return false;
  double x = ph - PH1, y = W * W / 2 - E1;
  u2 = (P22 * x - P12 * y) / DET;
  s2 = (P11 * y - P21 * x) / DET;
  return true;
}
// derivative of the map (u, s) -> (u2, s2) of n flights
static bool fder(double u, double s, int n, double b, double k, double &u2, double &s2, double D[2][2]) {
  double ph = PH1 + P11 * u + P12 * s, E = E1 + P21 * u + P22 * s, A[2][2] = {{P11, P12}, {P21, P22}};
  if (E <= 0)
    return false;
  double W = sqrt(2 * E);
  for (int i = 0; i < n; i++) {
    double p0 = ph, W0 = W;
    if (!fstep(ph, W, b, k))
      return false;
    double th = ph - p0 + M_PI, c1 = cos(p0 + th), Fp = sin(p0) - sin(p0 + th) + th * cos(p0), tp = -Fp / W,
           tw = -th / W, G[2][2];
    G[0][0] = 1 + tp;
    G[0][1] = tw / W0;
    G[1][0] = W * (-c1 * (1 + tp) + cos(p0) - b * tp);
    G[1][1] = W * (1 - c1 * tw - b * tw) / W0;
    double B[2][2];
    for (int q = 0; q < 2; q++)
      for (int r = 0; r < 2; r++)
        B[q][r] = G[q][0] * A[0][r] + G[q][1] * A[1][r];
    for (int q = 0; q < 2; q++)
      for (int r = 0; r < 2; r++)
        A[q][r] = B[q][r];
  }
  double x = ph - PH1, y = W * W / 2 - E1;
  u2 = (P22 * x - P12 * y) / DET;
  s2 = (P11 * y - P21 * x) / DET;
  for (int r = 0; r < 2; r++) {
    D[0][r] = (P22 * A[0][r] - P12 * A[1][r]) / DET;
    D[1][r] = (P11 * A[1][r] - P21 * A[0][r]) / DET;
  }
  return true;
}
// ------------------------------------------------------------------ interval version: jets of degree 2 in (u, s)
static double lowspeed(const I &p, const I &W, const I &len) {
  double m = std::min(W.a, (W - (isin(p + len) - isin(p)) - BE * len).a);
  I cc = iacos(-BE);
  for (int k = -1; k <= 2; k++)
    for (int s = -1; s <= 1; s += 2) {
      I u = I(s) * cc + I(2 * k) * PI, th = u - p;
      if (th.b < 0 || th.a > len.b)
        continue;
      m = std::min(m, (W - (isin(u) - isin(p)) - BE * th).a);
    }
  return m;
}
static double LOW, PHL, PHH; // smallest speed; smallest and largest phase of an impact
struct Cell {
  double s0, s1, l0, l1, r0, r1;
}; // the part s0 <= s <= s1 of a strip: u = l(s) + t (r(s) - l(s)), l and r linear
static void gjet(const I &t, const I &s, const Cell &c, int n, J &U, J &S) {
  J js = J::var(1, s), al = scale(js - J(I(c.s0)), I(1) / (I(c.s1) - I(c.s0))),
    jl = J(I(c.l0)) + scale(al, I(c.l1) - I(c.l0)), jr = J(I(c.r0)) + scale(al, I(c.r1) - I(c.r0)),
    ju = jl + J::var(0, t) * (jr - jl), ph = keep(J(I(PH1)) + scale(ju, I(P11)) + scale(js, I(P12))),
    E = J(I(E1)) + scale(ju, I(P21)) + scale(js, I(P22)), W = keep(jsqrt<2, I>(scale(E, I(2))));
  I hb = BE * I(0.5);
  for (int i = 0; i < n; i++) {
    I p = ph.c[0], w = W.c[0], sp = isin(p), cp = icos(p);
    double fp = mid(p), fw = mid(w);
    if (!fstep(fp, fw, mid(BE), mid(KA)))
      throw Bad{"float"};
    double g = fp + M_PI - mid(p);
    I T = newton([&](const I &t) { return w * t + icos(p + t) - cp + t * sp - sq(t) * hb - KA; },
                 [&](const I &t) { return w - isin(p + t) + sp - BE * t; }, g);
    J s0, c0;
    jsc<2, I>(ph, s0, c0);
    J th;
    for (int rep = 0; rep < 2; rep++) {
      I dv = w - isin(p + T) + sp - BE * T;
      th = keep(implicit_time<2, I>(
          [&](const J &t) { return W * t + jcos<2, I>(ph + t) - c0 + t * s0 - scale(t * t, hb) - J(KA); }, dv, T));
      T = th.c[0];
    }
    PHL = std::min(PHL, p.a);
    PHH = std::max(PHH, p.b);
    double m = lowspeed(p, w, T);
    if (!(m > 0))
      throw Bad{"speed"};
    LOW = std::min(LOW, m);
    J W2 = keep(W - jsin<2, I>(ph + th) + s0 - scale(th, BE));
    ph = keep(ph + th - J(PI));
    W = W2;
  }
  J x = ph - J(I(PH1)), y = scale(W * W, I(0.5)) - J(I(E1));
  I det = I(P11) * I(P22) - I(P12) * I(P21);
  U = keep(scale(scale(x, I(P22)) - scale(y, I(P12)), I(1) / det));
  S = keep(scale(scale(y, I(P11)) - scale(x, I(P21)), I(1) / det));
}
static double NRM;
static I DU, DS, EU, ES;
static void image(const I &t, const I &s, const Cell &c, int n, I &U,
                  I &S) { // enclosure of g^n of the set of all (u(t, s), s)
  I tm(mid(t)), sm(mid(s));
  J a, b;
  try {
    K.mode = 1;
    K.v.clear();
    gjet(tm, sm, c, n, a, b);
    K.mode = 2;
    K.pos = 0;
    K.d1 = t - tm;
    K.d2 = s - sm;
    gjet(t, s, c, n, a, b);
    K.mode = 0;
  } catch (Bad &) {
    K.mode = 0;
    throw;
  }
  U = a.c[0];
  S = b.c[0];
  I al = (s - I(c.s0)) / (I(c.s1) - I(c.s0)), dl = (I(c.l1) - I(c.l0)) / (I(c.s1) - I(c.s0)),
    dr = (I(c.r1) - I(c.r0)) / (I(c.s1) - I(c.s0)),
    w = I(c.r0) - I(c.l0) + al * (I(c.r1) - I(c.r0) - I(c.l1) + I(c.l0));
  I Uu = a(1, 0) / w, Su = b(1, 0) / w, us = dl + t * (dr - dl), Us = a(0, 1) - Uu * us, Ss = b(0, 1) - Su * us;
  DU = Uu;
  DS = Us;
  EU = Su;
  ES = Ss;
  NRM = std::max(mag(Uu) + mag(Us), mag(Su) + mag(Ss)) * (1 + 1e-12); // d(u', s')/d(u, s) and its sup norm
}
// ------------------------------------------------------------------ nodes and transitions
struct Node {
  const char *name;
  std::vector<double> s, L, R;
}; // {s.front() <= s <= s.back(), L(s) <= u <= R(s)}, L and R piecewise linear
static double pl(const std::vector<double> &s, const std::vector<double> &y, double x) {
  int i = 0, n = s.size();
  if (x <= s[0])
    return y[0];
  if (x >= s[n - 1])
    return y[n - 1];
  while (i + 2 < n && x > s[i + 1])
    i++;
  double t = (x - s[i]) / (s[i + 1] - s[i]);
  return y[i] + t * (y[i + 1] - y[i]);
}
static double plext(const std::vector<double> &s, const std::vector<double> &y, const I &v, int sgn) {
  double m = std::max(sgn * pl(s, y, v.a), sgn * pl(s, y, v.b));
  for (size_t i = 0; i < s.size(); i++)
    if (s[i] >= v.a && s[i] <= v.b)
      m = std::max(m, sgn * y[i]);
  return sgn * (m + 1e-12);
}
struct Trans {
  int from, n, to;
  double guess;
  int side;
  double lo, hi;
  std::vector<double> l, r;
}; // side = +1: the left line of the strip goes to the right of the target
static double b_, k_, MG = 0.0012, SPL = 20;
// the line (one u for each s) on which the image leaves the target on the right (right = true) or on the left
static bool line(const std::vector<double> &s, int n, const Node &T, double guess, bool right, int dirn,
                 std::vector<double> &out, double hs, const std::vector<double> *near = 0) {
  int M = s.size() - 1;
  out.assign(M + 1, 0);
  int i0 = 0;
  for (int i = 0; i <= M; i++)
    if (fabs(s[i]) < fabs(s[i0]))
      i0 = i;
  for (int dir = -1; dir <= 1; dir += 2) {
    double c = guess;
    for (int i = i0; i >= 0 && i <= M; i += dir) {
      double x, y;
      auto h = [&](double u) {
        return fmap(u, s[i], n, b_, k_, x, y) ? (right ? x - pl(T.s, T.R, y) - MG : x - pl(T.s, T.L, y) + MG) : NAN;
      };
      double u = near ? (*near)[i] : c, fu = h(u);
      bool found = false;
      if (std::isnan(fu))
        return false;
      for (int k = 0; k < 6000 && !found; k++)
        for (int sd = (near ? dirn : -1); sd <= (near ? dirn : 1); sd += 2) {
          double w0 = u + sd * k * hs, w1 = w0 + sd * hs, f0 = h(w0), f1 = h(w1);
          if (std::isnan(f0) || std::isnan(f1))
            continue;
          if (f0 * f1 <= 0) {
            double p = w0, q = w1;
            for (int it = 0; it < 50; it++) {
              double m = (p + q) / 2;
              if (h(m) * f0 > 0)
                p = m;
              else
                q = m;
            }
            out[i] = q;
            found = true;
            break;
          }
        }
      if (!found)
        return false;
      c = out[i];
    }
  }
  return true;
}
// ------------------------------------------------------------------ periodic orbits (floating point): one line
// "steps flights log|multiplier|" for each closed path
static bool fjac(double u, double s, int n, double &u2, double &s2,
                 double D[2][2]) { // g^n and its derivative in the coordinates (u, s)
  double ph = PH1 + P11 * u + P12 * s, E = E1 + P21 * u + P22 * s, W = sqrt(2 * E),
         M[2][2] = {{P11, P12}, {P21 / W, P22 / W}};
  for (int i = 0; i < n; i++) {
    double p = ph, w = W, sp = sin(p), cp = cos(p);
    if (!fstep(ph, W, b_, k_))
      return false;
    double th = ph + M_PI - p, sq_ = sin(p + th), cq = cos(p + th), xp = -sq_ + sp + th * cp, tp = -xp / W,
           tw = -th / W;
    double a = 1 + tp, b = tw, c = -cq * (1 + tp) + cp - b_ * tp, d = 1 - cq * tw - b_ * tw;
    for (int j = 0; j < 2; j++) {
      double x = M[0][j], y = M[1][j];
      M[0][j] = a * x + b * y;
      M[1][j] = c * x + d * y;
    }
  }
  double x = ph - PH1, y = W * W / 2 - E1;
  u2 = (P22 * x - P12 * y) / DET;
  s2 = (P11 * y - P21 * x) / DET;
  for (int j = 0; j < 2; j++) {
    double dx = M[0][j], dy = W * M[1][j];
    D[0][j] = (P22 * dx - P12 * dy) / DET;
    D[1][j] = (P11 * dy - P21 * dx) / DET;
  }
  return true;
}
static int orbits(const std::vector<Node> &N, const std::vector<Trans> &tr, int mmax) {
  long bad = 0;
  for (int m = 1; m <= mmax; m++)
    for (size_t q0 = 0; q0 < N.size(); q0++) {
      std::vector<int> path;
      std::vector<size_t> it(1, 0);
      while (!it.empty()) {
        int q = path.empty() ? q0 : tr[path.back()].to;
        size_t &e = it.back();
        while (e < tr.size() && tr[e].from != q)
          e++;
        if (e >= tr.size() || (int)path.size() == m) {
          if ((int)path.size() == m && tr[path.back()].to == (int)q0) {
            std::vector<double> u(m, 0), s(m);
            for (int i = 0; i < m; i++) {
              const Node &A = N[tr[path[i]].from];
              s[i] = (A.s.front() + A.s.back()) / 2;
            }
            for (int sweep = 0; sweep < 8; sweep++)
              for (int i = 0; i < m; i++) {
                const Trans &t = tr[path[i]];
                const Node &A = N[t.from];
                double x, y, lo = pl(A.s, t.l, s[i]), hi = pl(A.s, t.r, s[i]), goal = u[(i + 1) % m];
                for (int k = 0; k < 40; k++) {
                  double c = (lo + hi) / 2;
                  if (!fmap(c, s[i], t.n, b_, k_, x, y))
                    break;
                  if ((x > goal) == (t.side > 0))
                    lo = c;
                  else
                    hi = c;
                }
                u[i] = (lo + hi) / 2;
                if (fmap(u[i], s[i], t.n, b_, k_, x, y))
                  s[(i + 1) % m] = y;
              }
            double err = 1;
            int n = 2 * m, fl = 0;
            std::vector<double> J(4 * m);
            for (int rep = 0; rep < 8; rep++) {
              std::vector<std::vector<double>> A(n, std::vector<double>(n + 1, 0.0));
              err = 0;
              for (int i = 0; i < m; i++) {
                double x, y, D[2][2];
                if (!fjac(u[i], s[i], tr[path[i]].n, x, y, D)) {
                  err = 1;
                  break;
                }
                int k = (i + 1) % m;
                for (int a = 0; a < 2; a++) {
                  for (int b = 0; b < 2; b++) {
                    A[2 * i + a][2 * i + b] += D[a][b];
                    J[4 * i + 2 * a + b] = D[a][b];
                  }
                  A[2 * i + a][2 * k + a] -= 1;
                }
                A[2 * i][n] = u[k] - x;
                A[2 * i + 1][n] = s[k] - y;
                err = std::max(err, std::max(fabs(u[k] - x), fabs(s[k] - y)));
              }
              for (int c = 0; c < n; c++) {
                int p = c;
                for (int r = c + 1; r < n; r++)
                  if (fabs(A[r][c]) > fabs(A[p][c]))
                    p = r;
                std::swap(A[p], A[c]);
                for (int r = 0; r < n; r++)
                  if (r != c) {
                    double f = A[r][c] / A[c][c];
                    if (f != 0)
                      for (int z = c; z <= n; z++)
                        A[r][z] -= f * A[c][z];
                  }
              }
              for (int i = 0; i < m; i++) {
                u[i] += A[2 * i][n] / A[2 * i][2 * i];
                s[i] += A[2 * i + 1][n] / A[2 * i + 1][2 * i + 1];
              }
            }
            double v0 = 1, v1 = 0, lg = 0;
            for (int rep = 0; rep < 12; rep++) {
              lg = 0;
              for (int i = 0; i < m; i++) {
                double a = J[4 * i] * v0 + J[4 * i + 1] * v1, b = J[4 * i + 2] * v0 + J[4 * i + 3] * v1,
                       z = hypot(a, b);
                v0 = a / z;
                v1 = b / z;
                lg += log(z);
              }
            }
            for (int i = 0; i < m; i++)
              fl += tr[path[i]].n;
            bool in = err < 1e-9;
            for (int i = 0; i < m && in; i++) {
              const Trans &t = tr[path[i]];
              const Node &A = N[t.from];
              in =
                  u[i] >= pl(A.s, t.l, s[i]) && u[i] <= pl(A.s, t.r, s[i]) && s[i] >= A.s.front() && s[i] <= A.s.back();
            }
            if (!in)
              bad++;
            printf("%d %d %.10f %d\n", m, fl, lg, in);
          }
          it.pop_back();
          if (!path.empty()) {
            path.pop_back();
            it.back()++;
          }
          continue;
        }
        path.push_back((int)e);
        it.push_back(0);
      }
    }
  printf("# orbits outside their strips or not found: %ld\n", bad);
  return 0;
}
// 0: the box U x V meets no strip of the target; 1: it meets some, and the cone of the strip t is mapped into the
// interior of the cones of all of them; 2: not decided. The strips that are met are marked in hit.
static int cones(const I &U, const I &V, const Trans &t, const Node &T, const std::vector<Trans> &tr,
                 std::vector<char> &hit) {
  int res = 0;
  I p1 = DU + I(t.lo) * DS, p2 = DU + I(t.hi) * DS, q1 = EU + I(t.lo) * ES,
    q2 = EU + I(t.hi) * ES; // images of (1, lo) and (1, hi)
  bool pos = p1.a > 0 && p2.a > 0, neg = p1.b < 0 && p2.b < 0;
  if (neg) {
    p1 = I(0) - p1;
    p2 = I(0) - p2;
    q1 = I(0) - q1;
    q2 = I(0) - q2;
  }
  for (size_t k = 0; k < tr.size(); k++) {
    const Trans &w = tr[k];
    hit[k] = 0;
    if (w.from == t.to && U.a <= plext(T.s, w.r, V, 1) && U.b >= plext(T.s, w.l, V, -1)) {
      hit[k] = 1;
      if (!(pos || neg)) {
        res = 2;
        continue;
      }
      bool in = true;
      for (int i = 0; i < 2; i++) {
        I p = i ? p2 : p1, q = i ? q2 : q1;
        in = in && (q - I(w.lo) * p).a > 0 && (I(w.hi) * p - q).a > 0;
      }
      if (!in)
        res = 2;
      else if (res == 0)
        res = 1;
    }
  }
  return res;
}
static double entropy(int N,
                      const std::vector<Trans> &tr) { // largest h with spectral radius 1 of the matrix sum e^{-h n}
  double lo = 0, hi = 2;
  for (int it = 0; it < 80; it++) {
    double h = (lo + hi) / 2;
    std::vector<double> v(N, 1.0);
    double rho = 0;
    for (int k = 0; k < 400; k++) {
      std::vector<double> w(N, 0.0);
      for (auto &t : tr)
        w[t.from] += exp(-h * t.n) * v[t.to];
      rho = 0;
      for (double x : w)
        rho = std::max(rho, x);
      for (int i = 0; i < N; i++)
        v[i] = w[i] / rho;
    }
    if (rho > 1)
      lo = h;
    else
      hi = h;
  }
  return lo;
}
int main(int argc, char **argv) {
  setbuf(stdout, 0);
  double b0 = argc > 1 ? atof(argv[1]) : 0.4, k0 = argc > 2 ? atof(argv[2]) : 2.0, db = argc > 3 ? atof(argv[3]) : 0,
         dk = argc > 4 ? atof(argv[4]) : 0;
  bool verbose = !(argc > 5) || std::string(argv[5]) == "ranges";
  clock_t t0 = clock();
  b_ = b0;
  k_ = k0;
  BE = I(b0) + I(-db, db);
  KA = I(k0) + I(-dk, dk);
  {
    double ph = asin(M_PI * b0 / 2), C = cos(ph), W = (k0 + 2 * C) / M_PI;
    PH1 = ph;
    E1 = W * W / 2;
    double h = 1e-6, A[2][2];
    for (int j = 0; j < 2; j++) {
      double z[2][2];
      for (int q = 0; q < 2; q++) {
        double p = ph + (j == 0 ? (q ? h : -h) : 0), e = E1 + (j == 1 ? (q ? h : -h) : 0), w = sqrt(2 * e);
        fstep(p, w, b0, k0);
        z[q][0] = p;
        z[q][1] = w * w / 2;
      }
      A[0][j] = (z[1][0] - z[0][0]) / (2 * h);
      A[1][j] = (z[1][1] - z[0][1]) / (2 * h);
    }
    double tr = A[0][0] + A[1][1], de = A[0][0] * A[1][1] - A[0][1] * A[1][0], q = sqrt(tr * tr / 4 - de),
           mu = tr / 2 - q, ms = tr / 2 + q;
    if (fabs(mu) < fabs(ms))
      std::swap(mu, ms);
    double y1 = (mu - A[0][0]) / A[0][1], y2 = (ms - A[0][0]) / A[0][1];
    P11 = -1;
    P21 = -y1;
    P12 = 1;
    P22 = y2;
    DET = P11 * P22 - P12 * P21;
    if (verbose)
      printf("S1 = (%.10f, %.10f), multipliers %.8f, %.8f, e_u = (-1, %.10f), e_s = (1, %.10f)\n", PH1, E1, mu, ms, P21,
             P22);
  }
  auto grid = [](double a, double b, int M) {
    std::vector<double> s(M + 1);
    for (int i = 0; i <= M; i++)
      s[i] = a + (b - a) * i / M;
    s[M] = b;
    return s;
  };
  auto shift = [](std::vector<double> v, double d) {
    for (double &x : v)
      x += d;
    return v;
  };
  enum { QA, QAs, QM, QH, QHs, Q9 };
  const int NN = 6;
  int FI = getenv("FI") ? atoi(getenv("FI")) : 4;
  if (getenv("SPL"))
    SPL = atof(getenv("SPL"));
  std::vector<Node> N(NN);
  double UR = 0.1090, pad = 0.0006;
  bool ok = true;
  N[QA] = {"Q1", grid(-0.106, 0.026, 24 * FI), {}, {}};
  N[QAs] = {"Q2", grid(-0.098, -0.030, 12 * FI), {}, {}};
  N[QM] = {"Q3", grid(-0.030, 0.078, 16 * FI), {}, {}};
  N[QH] = {"Q4", grid(0.066, 0.092, 12 * FI), {}, {}};
  N[QHs] = {"Q5", grid(0.069, 0.094, 12 * FI), {}, {}};
  N[Q9] = {"Q6", grid(0.053, 0.075, 12 * FI), {}, {}};
  for (int q : {QH, QHs, Q9})
    N[q].R.assign(12 * FI + 1, UR);
  N[QHs].L.assign(12 * FI + 1, -0.121);
  N[QH].L.assign(12 * FI + 1, -0.15);
  std::vector<double> v;
  ok = ok && line(N[QA].s, 7, N[QH], 0.1060, true, 0, v, 5e-5);
  N[QA].R = shift(v, pad);
  ok = ok && line(N[QM].s, 7, N[QHs], 0.1060, true, 0, v, 5e-5);
  N[QM].R = shift(v, pad);
  if (!ok) {
    printf("%.6f %.6f: right sides not found\n", b0, k0);
    return 1;
  }
  ok = ok && line(N[QA].s, 1, N[QM], -0.10, true, 0, v, 1e-3);
  N[QA].L = shift(v, -0.002);
  ok = ok && line(N[QM].s, 1, N[QA], -0.10, true, 0, v, 1e-3);
  N[QM].L = shift(v, -0.002);
  ok = ok && line(N[QH].s, 1, N[QA], -0.13, true, 0, v, 1e-3);
  N[QH].L = shift(v, -pad);
  ok = ok && line(N[Q9].s, 1, N[QA], -0.12, true, 0, v, 1e-3);
  N[Q9].L = shift(v, -0.001);
  if (!ok) {
    printf("%.6f %.6f: left sides not found\n", b0, k0);
    return 1;
  }
  ok = ok && line(N[QAs].s, 9, N[Q9], 0.0860, false, 0, v, 5e-5);
  N[QAs].R = shift(v, pad);
  N[QAs].L.assign(12 * FI + 1, 0);
  for (int i = 0; i <= 12 * FI; i++)
    N[QAs].L[i] = pl(N[QA].s, N[QA].L, N[QAs].s[i]);
  if (!ok) {
    printf("%.6f %.6f: right side of Q2 not found\n", b0, k0);
    return 1;
  }
  // from, flights, to, first guess of the strip, orientation, cone lo <= ds/du <= hi of directions on the strip
  std::vector<Trans> tr = {{QA, 1, QM, 0, 1, -1.97, 2.51},         {QA, 7, QH, 0.1020, -1, -6.00, 2.15},
                           {QA, 9, Q9, 0.0845, 1, -3.21, 2.08},    {QM, 1, QA, 0, 1, -1.50, 3.04},
                           {QM, 7, QHs, 0.1025, -1, -2.82, 1.94},  {QM, 9, Q9, 0.0845, 1, -2.14, 3.71},
                           {QH, 1, QA, 0, 1, -0.48, 1.23},         {QH, 7, QHs, 0.1030, -1, -0.25, 0.98},
                           {QH, 9, Q9, 0.0880, 1, -0.26, 1.60},    {QHs, 1, QAs, 0, 1, -0.87, 0.89},
                           {QHs, 7, QHs, 0.1030, -1, -0.72, 1.37}, {QHs, 9, Q9, 0.0880, 1, -0.73, 1.37},
                           {QAs, 1, QM, 0, 1, -2.28, 1.55},        {QAs, 9, Q9, 0.0790, 1, -6.00, 2.09},
                           {Q9, 1, QA, 0, 1, -0.84, 2.14},         {Q9, 7, QHs, 0.1030, -1, -0.77, 1.03},
                           {Q9, 9, Q9, 0.0870, 1, -0.77, 2.90}};
  // center lines of the strips, then their two sides
  std::vector<double> c7, c9;
  for (auto &t : tr) {
    const Node &A = N[t.from];
    double hs = t.n == 1 ? 1e-3 : 2e-5;
    std::vector<double> mid_(A.s.size(), 0.0);
    if (t.n > 1) {
      Node Z = N[t.to];
      Z.R.assign(Z.R.size(), -MG);
      if (!line(A.s, t.n, Z, t.guess, true, 0, mid_, hs)) {
        printf("%.6f %.6f: %s -> %s (%d) not found\n", b0, k0, A.name, N[t.to].name, t.n);
        return 1;
      }
    }
    if (!line(A.s, t.n, N[t.to], 0, t.side > 0, -1, t.l, hs, &mid_) ||
        !line(A.s, t.n, N[t.to], 0, t.side < 0, 1, t.r, hs, &mid_)) {
      printf("%.6f %.6f: strip %s -> %s (%d) not found\n", b0, k0, A.name, N[t.to].name, t.n);
      return 1;
    }
  }
  // the strips of one node are disjoint and inside the node
  for (int q = 0; q < NN && ok; q++) {
    std::vector<const Trans *> a;
    for (auto &t : tr)
      if (t.from == q)
        a.push_back(&t);
    std::sort(a.begin(), a.end(), [](const Trans *x, const Trans *y) { return x->l[0] < y->l[0]; });
    for (size_t i = 0; i < N[q].s.size(); i++) {
      double last = N[q].L[i];
      for (auto t : a) {
        if (!(t->l[i] > last && t->r[i] > t->l[i])) {
          ok = false;
          if (verbose)
            printf("node %s, s = %.4f: strips of %d flights: %.5f after %.5f\n", N[q].name, N[q].s[i], t->n, t->l[i],
                   last);
          break;
        }
        last = t->r[i];
      }
      if (ok && !(last < N[q].R[i])) {
        ok = false;
        if (verbose)
          printf("node %s, s = %.4f: right side %.5f, last strip %.5f\n", N[q].name, N[q].s[i], N[q].R[i], last);
      }
      if (!ok)
        break;
    }
  }
  double tot = 0;
  LOW = 1e9;
  std::vector<double> logn;
  double hh = entropy(NN, tr);
  if (verbose)
    for (auto &n : N)
      printf("node %-2s: s in [%.4f, %.4f], left side from %.5f to %.5f, right side from %.5f to %.5f\n", n.name,
             n.s.front(), n.s.back(), n.L.front(), n.L.back(), n.R.front(), n.R.back());
  if (argc > 6 && std::string(argv[5]) == "orbits")
    return orbits(N, tr, atoi(argv[6])); // periodic orbits of the horseshoe in floating point arithmetic
  if (argc > 5 &&
      std::string(argv[5]) == "polygons") { // sides of nodes and strips, edges of the images, for the graphs
    auto row = [](const char *w, const std::vector<double> &v) {
      printf("%s", w);
      for (double x : v)
        printf(" %.7f", x);
      printf("\n");
    };
    printf("S1 %.12f %.12f %.12f %.12f %.12f %.12f\n", PH1, E1, P11, P21, P12, P22);
    for (auto &n : N) {
      printf("node %s\n", n.name);
      row("s", n.s);
      row("L", n.L);
      row("R", n.R);
    }
    for (auto &t : tr) {
      const Node &A = N[t.from];
      printf("strip %s %d %s\n", A.name, t.n, N[t.to].name);
      row("s", A.s);
      row("l", t.l);
      row("r", t.r);
      std::vector<double> U, V;
      const int M = 600;
      auto put = [&](double u, double sv) {
        double x, y;
        if (fmap(u, sv, t.n, b_, k_, x, y)) {
          U.push_back(x);
          V.push_back(y);
        }
      };
      for (int i = 0; i <= M; i++)
        put(t.l[0] + (t.r[0] - t.l[0]) * i / M, A.s[0]);
      for (size_t i = 1; i < A.s.size(); i++)
        put(t.r[i], A.s[i]);
      for (int i = M; i >= 0; i--)
        put(t.l.back() + (t.r.back() - t.l.back()) * i / M, A.s.back());
      for (size_t i = A.s.size() - 1; i-- > 0;)
        put(t.l[i], A.s[i]);
      row("u'", U);
      row("s'", V);
    }
    return 0;
  }
  if (argc > 8 && std::string(argv[5]) == "samples") { // derivatives at points of the strips, for the choice of cones
    std::vector<std::vector<double>> zr(tr.size(), std::vector<double>(2));
    FILE *fr = fopen(argv[6], "r");
    for (auto &z : zr)
      if (fscanf(fr, "%lf %lf", &z[0], &z[1]) != 2)
        return 1;
    fclose(fr);
    FILE *fo = fopen(argv[7], "wb");
    int M = atoi(argv[8]);
    for (size_t e = 0; e < tr.size(); e++) {
      const Trans &t = tr[e];
      const Node &A = N[t.from];
      for (int i = 0; i <= 80; i++)
        for (int k = 0; k <= M; k++) {
          double s = zr[e][0] + (zr[e][1] - zr[e][0]) * i / 80, l = pl(A.s, t.l, s), r = pl(A.s, t.r, s),
                 u = l + (r - l) * k / M, x, y, D[2][2];
          if (!fder(u, s, t.n, b_, k_, x, y, D))
            continue;
          for (size_t w = 0; w < tr.size(); w++)
            if (tr[w].from == t.to && y >= zr[w][0] - 1e-3 && y <= zr[w][1] + 1e-3 && x >= pl(N[t.to].s, tr[w].l, y) &&
                x <= pl(N[t.to].s, tr[w].r, y)) {
              double rec[8] = {double(e), double(w), u, s, D[0][0], D[0][1], D[1][0], D[1][1]};
              fwrite(rec, sizeof(double), 8, fo);
            }
        }
    }
    fclose(fo);
    return 0;
  }
  if (argc > 5 && std::string(argv[5]) == "ranges") {
    for (auto &t : tr) {
      const Node &A = N[t.from], &T = N[t.to];
      double lo = 1e9, hi = -1e9;
      for (size_t i = 0; i < A.s.size(); i++)
        for (int k = 0; k <= 300; k++) {
          double u = t.l[i] + (t.r[i] - t.l[i]) * k / 300, x, y;
          if (!fmap(u, A.s[i], t.n, b_, k_, x, y)) {
            printf("lost\n");
            continue;
          }
          if (x <= pl(T.s, T.R, y) && x >= pl(T.s, T.L, y)) {
            lo = std::min(lo, y);
            hi = std::max(hi, y);
          }
        }
      printf("  %-2s -> %-2s, %d flights: s' from %.5f to %.5f, node %.4f to %.4f, width of the strip %.5f to %.5f\n",
             A.name, T.name, t.n, lo, hi, T.s.front(), T.s.back(), t.r[0] - t.l[0], t.r.back() - t.l.back());
    }
    printf("ok %d entropy %.6f\n", ok, hh);
    return 0;
  }
  // pass 1: coverings.  In all passes: for every strip e and every strip w of its target the range of s' of the
  // images of e in w.  Passes 2 to LAST - 1: these ranges again, with s in the strip e restricted to the ranges found
  // so far (loops with 7 and 9 flights only in the pass FULL).  Pass LAST: cones, with s in the final ranges.
  const int LAST = 14, FULL = 7;
  size_t NT = tr.size();
  std::vector<std::vector<double>> E0(NT, std::vector<double>(NT, 1e9)), E1_(NT, std::vector<double>(NT, -1e9));
  std::vector<double> Z0(NT), Z1(NT);
  std::vector<char> hit(NT);
  for (int pass = 1; pass <= LAST && ok; pass++) {
    for (size_t w = 0; w < NT; w++) {
      const Node &Q = N[tr[w].from];
      if (pass == 1) {
        Z0[w] = Q.s.front();
        Z1[w] = Q.s.back();
      } else {
        double a = 1e9, b = -1e9;
        for (size_t e = 0; e < NT; e++) {
          a = std::min(a, E0[e][w]);
          b = std::max(b, E1_[e][w]);
        }
        Z0[w] = std::max(a, Z0[w]);
        Z1[w] = std::min(b, Z1[w]);
        if (verbose && pass == LAST)
          printf("strip %-2s -> %-2s, %d flights: images in it have s in [%.5f, %.5f]\n", Q.name, N[tr[w].to].name,
                 tr[w].n, Z0[w], Z1[w]);
      }
    }
    if (pass == LAST) {
      PHL = 1e9;
      PHH = -1e9;
    }
    for (size_t e = 0; e < NT; e++) {
      const Trans &t = tr[e];
      if (pass > 1 && pass < LAST && pass != FULL && t.n > 1)
        continue;
      std::vector<double> r0(NT, 1e9), r1(NT, -1e9);
      if (!ok)
        break;
      const Node &A = N[t.from], &T = N[t.to];
      double smin = 1e9, smax = -1e9, e1 = 1e9, e2 = 1e9, nrm = 0;
      long nb = 0;
      int M = A.s.size() - 1;
      double s0 = T.s.front(), s1 = T.s.back();
      struct C {
        int kind;
        double t0, t1, s0, s1;
        int i;
      };
      std::vector<C> stack;
      for (int i = 0; i < M; i++) {
        double a = std::max(A.s[i], Z0[e]), b = std::min(A.s[i + 1], Z1[e]);
        if (a > b)
          continue;
        if (pass == 1) {
          stack.push_back({1, 0, 0, a, b, i});
          stack.push_back({2, 1, 1, a, b, i});
        }
        for (int k = 0; k < 4; k++)
          stack.push_back({0, k / 4., (k + 1) / 4., a, b, i});
      }
      while (!stack.empty() && ok) {
        C c = stack.back();
        stack.pop_back();
        nb++;
        int i = c.i;
        I s(c.s0, c.s1), U, V;
        bool done = false;
        Cell cell = {A.s[i], A.s[i + 1], t.l[i], t.l[i + 1], t.r[i], t.r[i + 1]};
        try {
          image(I(c.t0, c.t1), s, cell, t.n, U, V);
          double rr = plext(T.s, T.R, V, 1), ll = plext(T.s, T.L, V, -1);
          if (c.kind == 0) {
            if (U.a > rr || U.b < ll)
              done = true;
            else if (V.a > s0 && V.b < s1) {
              int m = cones(U, V, t, T, tr, hit);
              if (pass < LAST ? (m == 0 || V.b - V.a < (t.n == 1 ? 0.002 : pass == 1 ? 0.006 : 0.002)) : m < 2) {
                done = true;
                smin = std::min(smin, V.a);
                smax = std::max(smax, V.b);
                if (m) {
                  nrm = std::max(nrm, NRM);
                  for (size_t w = 0; w < NT; w++)
                    if (hit[w]) {
                      r0[w] = std::min(r0[w], V.a);
                      r1[w] = std::max(r1[w], V.b);
                    }
                }
              }
            }
          } else {
            bool plus = (c.kind == 1) == (t.side == 1);
            if (plus && U.a > rr) {
              done = true;
              e1 = std::min(e1, U.a - rr);
            }
            if (!plus && U.b < ll) {
              done = true;
              e2 = std::min(e2, ll - U.b);
            }
          }
        } catch (Bad &) {
        }
        if (done)
          continue;
        double ws = (c.s1 - c.s0) / (A.s[i + 1] - A.s[i]), wt = c.t1 - c.t0;
        if (ws < 1e-5 && wt < 1e-5) {
          ok = false;
          if (verbose)
            printf("  %s -> %s, %d flights, pass %d, kind %d: not decided near s = %.7f, t = %.6f: u' in [%.6f, "
                   "%.6f], s' in [%.6f, %.6f]\n",
                   A.name, T.name, t.n, pass, c.kind, c.s0, c.t0, U.a, U.b, V.a, V.b);
          break;
        }
        if (c.kind || ws > SPL * wt) {
          double m = (c.s0 + c.s1) / 2;
          stack.push_back({c.kind, c.t0, c.t1, c.s0, m, i});
          stack.push_back({c.kind, c.t0, c.t1, m, c.s1, i});
        } else {
          double m = (c.t0 + c.t1) / 2;
          stack.push_back({c.kind, c.t0, m, c.s0, c.s1, i});
          stack.push_back({c.kind, m, c.t1, c.s0, c.s1, i});
        }
        if (nb > 4000000) {
          ok = false;
          if (verbose)
            printf("  too many boxes\n");
        }
      }
      tot += nb;
      E0[e] = r0;
      E1_[e] = r1;
      if (pass == LAST)
        logn.push_back(log(nrm));
      if (verbose && pass == 1)
        printf("  %-2s -> %-2s, %d flights: %s, %ld boxes, s' in [%.5f, %.5f] in the target, sides pass the target "
               "by %.5f and %.5f\n",
               A.name, T.name, t.n, ok ? "proved" : "FAILED", nb, smin, smax, e1, e2);
      if (verbose && pass == LAST)
        printf("  %-2s -> %-2s, %d flights: cones %s with %.3f <= ds/du <= %.3f, %ld boxes, |D g^%d| <= %.3f\n", A.name,
               T.name, t.n, ok ? "proved" : "FAILED", t.lo, t.hi, nb, t.n, nrm);
    }
  }
  if (ok && verbose)
    printf("phases of all impacts in [%.4f, %.4f]\n", PHL, PHH);
  if (ok) { // Lyapunov exponent of the measure of maximal entropy, from above; dimension from below
    std::vector<double> v(NN, 1.0), w(NN, 1.0);
    for (int k = 0; k < 2000; k++) {
      std::vector<double> a(NN, 0.0), b(NN, 0.0);
      double x = 0, y = 0;
      for (auto &t : tr) {
        double q = exp(-hh * t.n);
        a[t.from] += q * v[t.to];
        b[t.to] += q * w[t.from];
      }
      for (int i = 0; i < NN; i++) {
        x = std::max(x, a[i]);
        y = std::max(y, b[i]);
      }
      for (int i = 0; i < NN; i++) {
        v[i] = a[i] / x;
        w[i] = b[i] / y;
      }
    }
    double sn = 0, sl = 0;
    for (size_t i = 0; i < tr.size(); i++) {
      double q = w[tr[i].from] * exp(-hh * tr[i].n) * v[tr[i].to];
      sn += q * tr[i].n;
      sl += q * logn[i];
    }
    printf("measure of maximal entropy: mean flights per loop from the weights, exponent per flight <= %.6f, "
           "dimension 2 h / exponent >= %.6f\n",
           sl / sn, 2 * hh / (sl / sn));
  }
  printf("beta = %.6f +- %.1e, kappa = %.6f +- %.1e: %s, entropy per flight %.6f (%.0f boxes, smallest speed >= "
         "%.4f, %.1f s)\n",
         b0, db, k0, dk, ok ? "PROVED" : "failed", hh, tot, LOW, double(clock() - t0) / CLOCKS_PER_SEC);
  return ok ? 0 : 1;
}
