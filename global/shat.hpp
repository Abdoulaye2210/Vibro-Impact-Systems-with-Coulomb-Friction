// The function Shat(beta, r) of the asymmetric motion A: b1 = -8 S P1^2/(B0^2 B1^2 sin^2 theta), Shat = (1 + 2 cos
// theta) S (see twistA.cpp).
#ifndef SHAT_HPP
#define SHAT_HPP
#include "hder.inc"
#include "ival.hpp"
static bool SWAP = false; // exchange the two sites (multiplies Shat by (P1/P0)^2)
static D s2;              // sigma^2 = 1 - cos^2(theta); numbers a + i sigma b
struct Z {
  D a, b;
  Z(const D &x = D(0.0), const D &y = D(0.0)) : a(x), b(y) {}
};
static Z operator+(const Z &x, const Z &y) { return Z(x.a + y.a, x.b + y.b); }
static Z operator-(const Z &x, const Z &y) { return Z(x.a - y.a, x.b - y.b); }
static Z operator*(const Z &x, const Z &y) { return Z(x.a * y.a - s2 * x.b * y.b, x.a * y.b + x.b * y.a); }
static Z operator*(const Z &x, const D &y) { return Z(x.a * y, x.b * y); }
static Z cj(const Z &x) { return Z(x.a, -x.b); }
static D ab2(const Z &x) { return x.a * x.a + s2 * x.b * x.b; }
static D q4(double p, double q) { return D(I(p) / I(q)); }
// sin(r)/r and (1 - sin(2r)/(2r))/r^2 as power series in r^2, r^2 <= 0.4; the terms left out are below 1e-20, their
// derivatives too
static D even(const D &r2, bool second) {
  static std::vector<I> c1, cq;
  if (c1.empty()) {
    for (int i = 0; i < 10; i++) {
      double f = factd(2 * i + 1);
      c1.push_back(I(i % 2 ? -1 : 1) / I(f));
    }
    I p(1);
    for (int i = 0; i < 16; i++) {
      p = i ? p * I(4) / (I(2 * i + 2) * I(2 * i + 3)) : I(4) / I(6);
      cq.push_back(i % 2 ? -p : p);
    }
  }
  const std::vector<I> &c = second ? cq : c1;
  if (r2.v.b > 0.4)
    throw Bad{"series"};
  D s(0.0);
  for (int i = (int)c.size() - 1; i >= 0; i--)
    s = s * r2 + D(c[i]);
  return s + D(I(-1e-18, 1e-18), I(-1e-16, 1e-16));
}
struct Outside {}; // thrown if cos(theta) < -1 on the whole box
struct Out {
  D rest, fac, f, Ja;
  Z Jb;
  D c, E;
};
static Out parts(const D &be, const D &r) {
  D cr = icos(r), sr = isin(r), t = be * D(PIO2) / cr, C2 = D(1.0) - t * t, C = isqrt(C2), psi = iasin(t), r2 = r * r,
    s1 = even(r2, false), qq = even(r2, true);
  D kap = C * (s1 * D(PI * PIO2) - D(2.0) * cr - D(2.0) * r * sr), d[2][12];
  hder<D>(psi + r, D(PI) - D(2.0) * r, kap, be, d[0]);
  hder<D>(psi - r, D(PI) + D(2.0) * r, kap, be, d[1]);
  if (SWAP)
    for (int i = 0; i < 12; i++)
      std::swap(d[0][i], d[1][i]);
  D Wh = C * s1 * D(PIO2), W = Wh - be * r, WL = Wh + be * r;
  I pi2 = sq(PI);
  D E = (C2 * qq * D(-(I(2) * pi2)) + s1 * s1 * D(I(2) * pi2) + D(8.0) * (C2 - sr * sr) - D(8.0) * t * t * s1 * cr) /
        (W * WL),
    c = D(1.0) - r2 * E;
  s2 = D(1.0) - c * c;
  if (c.v.b < -1)
    throw Outside();
  D B0 = d[0][1], B1 = d[1][1], P0 = d[0][0] + d[1][2], P1 = d[0][2] + d[1][0];
  Z z(c, D(1.0)), zb = cj(z), v0(D(1.0)), v1 = (z * B1 + Z(B0)) * (D(-1.0) / P1), am[2][2] = {{v0, v1}, {v1, v0 * z}};
  D G[2] = {D(0.0), D(0.0)}, K4(0.0);
  Z Q[2];
  D q(0.25), e38(0.375);
  for (int j = 0; j < 2; j++) {
    Z u = am[j][0], w = am[j][1];
    D *h = d[j];
    D ruw = (u * cj(w)).a, uu = ab2(u), ww = ab2(w);
    Z u2 = u * u, w2 = w * w, uw = u * w;
    D two(2.0);
    D g1 = (h[3] * uu + two * h[4] * ruw + h[5] * ww) * q, g2 = (h[4] * uu + two * h[5] * ruw + h[6] * ww) * q;
    Z q1 = (u2 * h[3] + uw * (two * h[4]) + w2 * h[5]) * q, q2 = (u2 * h[4] + uw * (two * h[5]) + w2 * h[6]) * q;
    int a = j == 0 ? 0 : 1, b = 1 - a;
    G[a] = G[a] + g1;
    G[b] = G[b] + g2;
    Q[a] = Q[a] + q1;
    Q[b] = Q[b] + (j == 0 ? q2 : q2 * zb * zb);
    K4 = K4 + (h[7] * uu * uu * e38 + D(4.0) * h[8] * uu * ruw * e38 +
               D(6.0) * h[9] * (uu * ww * q + (cj(u2) * w2).a * D(0.125)) + D(4.0) * h[10] * ww * ruw * e38 +
               h[11] * ww * ww * e38) *
                  q4(1, 24);
  }
  Out o;
  o.Ja = P0 * G[1] - (B0 + B1) * G[0];
  o.Jb = Q[1] * P0 - (z * z * B1 + Z(B0)) * Q[0];
  o.f = D(1.0) + D(2.0) * c;
  o.c = c;
  o.E = E;
  o.rest = (K4 - G[0] * G[0] / (D(2.0) * P0) - ab2(Q[0]) / (D(4.0) * P0)) * o.f;
  o.fac = D(1.0) / (D(4.0) * P0 * B0 * B1 * E);
  return o;
}
static D shat(const D &beta, const D &r, bool small, I &c) {
  if (small) { // J(0) = 0: J(r)/r is a value of J' on [0, r]; sigma^2/r^2 = E (2 - r^2 E)
    I da, db;
    const int m = 16;
    for (int k = 0; k < m; k++) {
      Out p = parts(beta, D(I(r.v.b * k / m, k == m - 1 ? r.v.b : r.v.b * (k + 1) / m), I(1)));
      da = k ? hull(da, p.Ja.d) : p.Ja.d;
      db = k ? hull(db, p.Jb.a.d) : p.Jb.a.d;
    }
    Out o = parts(beta, r);
    c = o.c.v;
    I ja = da, jb = sq(db) + o.E.v * (I(2) - sq(r.v) * o.E.v) * sq(o.Jb.b.v);
    return D(o.rest.v + o.fac.v * (sq(ja) * o.f.v - jb * I(0.5)));
  }
  Out o = parts(beta, r);
  c = o.c.v;
  D ja = o.Ja / r, jb = ab2(o.Jb) / (r * r);
  return o.rest + o.fac * (ja * ja * o.f - jb * D(0.5));
}
#endif
