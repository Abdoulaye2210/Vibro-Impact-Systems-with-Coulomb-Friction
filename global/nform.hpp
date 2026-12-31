// Birkhoff normal form of an area-preserving map at an elliptic fixed point up to degree five, for coefficients T = I
// (intervals) or T = D (dual numbers with interval components).  Second implementation of the routine birkhoff5 of
// balljet.py (Appendices E and F.1).
#ifndef NFORM_HPP
#define NFORM_HPP
#include "ival.hpp"
template <class T> struct Cx {
  T re, im;
  Cx(double x = 0) : re(x), im(0.0) {}
  Cx(const T &x) : re(x), im(0.0) {}
  Cx(const T &x, const T &y) : re(x), im(y) {}
};
template <class T> static inline Cx<T> operator+(const Cx<T> &x, const Cx<T> &y) {
  return Cx<T>(x.re + y.re, x.im + y.im);
}
template <class T> static inline Cx<T> operator-(const Cx<T> &x, const Cx<T> &y) {
  return Cx<T>(x.re - y.re, x.im - y.im);
}
template <class T> static inline Cx<T> operator-(const Cx<T> &x) { return Cx<T>(-x.re, -x.im); }
template <class T> static inline Cx<T> operator*(const Cx<T> &x, const Cx<T> &y) {
  return Cx<T>(x.re * y.re - x.im * y.im, x.re * y.im + x.im * y.re);
}
template <class T> static inline bool isz(const Cx<T> &x) { return isz(x.re) && isz(x.im); }
template <class T> static inline Cx<T> cj(const Cx<T> &x) { return Cx<T>(x.re, -x.im); }
template <class T> static inline T ab2(const Cx<T> &x) { return x.re * x.re + x.im * x.im; }
template <class T> static inline Cx<T> operator/(const Cx<T> &x, const Cx<T> &y) {
  T n = T(1) / ab2(y);
  Cx<T> z = x * cj(y);
  return Cx<T>(z.re * n, z.im * n);
}

template <int N, class T> struct Nform {
  T cos, b1, b2, area;
  Cx<T> lam, g02, d03;
};
template <int N, class T> using Pz = Jet<N, Cx<T>>; // polynomial in z, conj z: coefficient (j, k) of z^j conj(z)^k
template <int N, class T> static Pz<N, T> pconj(const Pz<N, T> &p) {
  Pz<N, T> r;
  for (int n = 0; n <= N; n++)
    for (int k = 0; k <= n; k++)
      r(k, n - k) = cj(p(n - k, k));
  return r;
}
template <int N, class T> static Pz<N, T> pcompose(const Pz<N, T> &F, const Pz<N, T> &P) {
  Pz<N, T> Q = pconj<N, T>(P);
  std::vector<Pz<N, T>> a(N + 1), b(N + 1);
  a[0] = Pz<N, T>(Cx<T>(1.0));
  b[0] = a[0];
  for (int i = 1; i <= N; i++) {
    a[i] = a[i - 1] * P;
    b[i] = b[i - 1] * Q;
  }
  Pz<N, T> r;
  for (int n = 1; n <= N; n++)
    for (int k = 0; k <= n; k++)
      if (!isz(F(n - k, k)))
        r = r + scale(a[n - k] * b[k], F(n - k, k));
  return r;
}
template <int N, class T> static Pz<N, T> pinverse(const Pz<N, T> &Ph) { // inverse of w -> w + h(w)
  Pz<N, T> h = Ph, id, w;
  h(1, 0) = Cx<T>(0.0);
  id(1, 0) = Cx<T>(1.0);
  w = id;
  for (int i = 0; i < N; i++)
    w = id - pcompose<N, T>(h, w);
  return w;
}
// G: jets of the map in canonical coordinates at the fixed point (constant terms are dropped).  keep4: do not remove
// the term conj(z)^3 (used at the resonance of order four, where lambda is set equal to i)
template <int N, class T> static Nform<N, T> birkhoff(Jet<N, T> G0, Jet<N, T> G1, bool order4 = false) {
  G0 = G0.tail();
  G1 = G1.tail();
  if (val(G1(1, 0)).b < 0)
    for (int n = 1; n <= N; n++)
      for (int j = 0; j <= n; j++) {
        if (j % 2)
          G0(n - j, j) = -G0(n - j, j);
        else
          G1(n - j, j) = -G1(n - j, j);
      }
  T a = G0(1, 0), c = G1(1, 0), d = G1(0, 1);
  if (!(val(c).a > 0))
    throw Bad{"orientation"};
  T ct = (a + d) * T(0.5);
  if (order4)
    ct = T(0.0);
  const double ct_low = val(ct).a, ct_high = val(ct).b;
  if (!(ct_high < 1 && ct_low > -1))
    throw Bad{"not elliptic"};
  T st = isqrt(T(1) - ct * ct), s = isqrt(st / c), P00 = s, P01 = (a - ct) * s / st, P11 = c * s / st, dP = P00 * P11;
  Jet<N, T> Y1, Y2;
  Y1(1, 0) = P00;
  Y1(0, 1) = P01;
  Y2(0, 1) = P11;
  std::vector<Jet<N, T>> p1(N + 1, Jet<N, T>(T(1))), p2(N + 1, Jet<N, T>(T(1)));
  for (int i = 1; i <= N; i++) {
    p1[i] = p1[i - 1] * Y1;
    p2[i] = p2[i - 1] * Y2;
  }
  Jet<N, T> H0, H1;
  for (int n = 1; n <= N; n++)
    for (int j = 0; j <= n; j++) {
      Jet<N, T> m = p1[n - j] * p2[j];
      H0 = H0 + scale(m, G0(n - j, j));
      H1 = H1 + scale(m, G1(n - j, j));
    }
  Jet<N, T> S0 = scale(H0, P11 / dP) - scale(H1, P01 / dP), S1 = scale(H1, P00 / dP);
  Pz<N, T> y1, y2;
  y1(1, 0) = Cx<T>(0.5);
  y1(0, 1) = Cx<T>(0.5);
  y2(1, 0) = Cx<T>(T(0.0), T(-0.5));
  y2(0, 1) = Cx<T>(T(0.0), T(0.5));
  std::vector<Pz<N, T>> q1(N + 1, Pz<N, T>(Cx<T>(1.0))), q2(N + 1, Pz<N, T>(Cx<T>(1.0)));
  for (int i = 1; i <= N; i++) {
    q1[i] = q1[i - 1] * y1;
    q2[i] = q2[i - 1] * y2;
  }
  Pz<N, T> F;
  for (int n = 1; n <= N; n++)
    for (int j = 0; j <= n; j++)
      F = F + scale(q1[n - j] * q2[j], Cx<T>(S0(n - j, j), S1(n - j, j)));
  Nform<N, T> r;
  Cx<T> lam(ct, st), lb = cj(lam);
  F(1, 0) = lam;
  F(0, 1) = Cx<T>(0.0);
  r.cos = ct;
  r.lam = lam;
  r.g02 = F(0, 2) * Cx<T>(2.0);
  r.area = T(0.0);
  for (int n = 2; n <= N; n++) {
    Pz<N, T> h;
    h(1, 0) = Cx<T>(1.0);
    for (int k = 0; k <= n; k++) {
      int j = n - k;
      if (j - k == 1 || (order4 && n == 3 && k == 3))
        continue;
      Cx<T> den(1.0);
      for (int i = 0; i < j; i++)
        den = den * lam;
      for (int i = 0; i < k; i++)
        den = den * lb;
      h(j, k) = F(j, k) / (den - lam);
    }
    if (n == 2)
      r.area = T(4) * (ab2(h(2, 0)) - ab2(h(0, 2)));
    F = pcompose<N, T>(pinverse<N, T>(h), pcompose<N, T>(F, h));
    F(1, 0) = lam;
    F(0, 1) = Cx<T>(0.0);
    for (int k = 0; k <= n; k++)
      if (n - 2 * k != 1 && !(order4 && n == 3 && k == 3))
        F(n - k, k) = Cx<T>(0.0);
  }
  r.b1 = T(2) * (lb * F(2, 1)).im;
  r.d03 = N >= 3 ? lb * F(0, 3) : Cx<T>(0.0);
  r.b2 = N >= 5 ? T(4) * (lb * F(3, 2)).im - r.area * r.b1 : T(0.0);
  return r;
}
// f(D) with mean value forms on the interval x: center pass, then the interval
template <class Fun> static auto on_interval(Fun f, const I &x) -> decltype(f(D())) {
  double m = mid(x);
  try {
    TP.mode = 1;
    TP.v.clear();
    f(D(I(m), I(1)));
    size_t n = TP.v.size();
    TP.mode = 2;
    TP.pos = 0;
    TP.h = x - I(m);
    auto r = f(D(x, I(1)));
    TP.mode = 0;
    if (TP.pos != n)
      throw Bad{"tape"};
    return r;
  } catch (Bad &) {
    TP.mode = 0;
    throw;
  }
}
#endif
