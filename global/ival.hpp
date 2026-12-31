// Interval arithmetic in double precision and truncated Taylor series (jets) in two variables with interval
// coefficients.
//
// Every basic operation is made in rounding to nearest and widened outward.  If r is an exact result and x = fl(r),
// then |x - r| is at most 2^-53 |x| or, near underflow, 2^-1074; the numbers dn(x) and up(x) below lie beyond x by at
// least this amount.  sin and cos are computed here from their Taylor polynomials with the remainder, after a reduction
// with an enclosure of pi/2, so that no error bound of a library function is used.  Compile with -O2 -ffp-contract=off
// and without -ffast-math.
#ifndef IVAL_HPP
#define IVAL_HPP
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <vector>

struct Bad {
  const char *why;
}; // thrown if an operation is not defined on the whole interval

static inline double dn(double x) { return x - (std::fabs(x) * 2.3e-16 + 1e-300); }
static inline double up(double x) { return x + (std::fabs(x) * 2.3e-16 + 1e-300); }

struct I {
  double a, b;
  I(double x = 0) : a(x), b(x) {}
  I(double x, double y) : a(x), b(y) {}
};
static inline bool isz(const I &x) { return x.a == 0 && x.b == 0; } // the number 0 exactly
static inline I operator-(const I &x) { return I(-x.b, -x.a); }
static inline I operator+(const I &x, const I &y) {
  if (isz(x))
    return y;
  if (isz(y))
    return x;
  return I(dn(x.a + y.a), up(x.b + y.b));
}
static inline I operator-(const I &x, const I &y) {
  if (isz(y))
    return x;
  if (isz(x))
    return -y;
  return I(dn(x.a - y.b), up(x.b - y.a));
}
static inline I operator*(const I &x, const I &y) {
  if (isz(x) || isz(y))
    return I(0);
  double p = x.a * y.a, q = x.a * y.b, r = x.b * y.a, s = x.b * y.b;
  return I(dn(std::min(std::min(p, q), std::min(r, s))), up(std::max(std::max(p, q), std::max(r, s))));
}
static inline bool has0(const I &x) { return !(x.a > 0 || x.b < 0); }
static inline I operator/(const I &x, const I &y) {
  if (has0(y))
    throw Bad{"division"};
  double p = x.a / y.a, q = x.a / y.b, r = x.b / y.a, s = x.b / y.b;
  return I(dn(std::min(std::min(p, q), std::min(r, s))), up(std::max(std::max(p, q), std::max(r, s))));
}
static inline I &operator+=(I &x, const I &y) {
  x = x + y;
  return x;
}
static inline I sq(const I &x) {
  double p = x.a * x.a, q = x.b * x.b;
  if (has0(x))
    return I(0, up(std::max(p, q)));
  return I(std::max(0.0, dn(std::min(p, q))), up(std::max(p, q)));
}
static inline I isqrt(const I &x) {
  if (!(x.a >= 0))
    throw Bad{"square root"};
  return I(std::max(0.0, dn(std::sqrt(x.a))), up(std::sqrt(x.b)));
}
static inline double mid(const I &x) { return 0.5 * (x.a + x.b); }
static inline double wid(const I &x) { return up(x.b - x.a); }
static inline double mag(const I &x) { return std::max(std::fabs(x.a), std::fabs(x.b)); }
static inline I hull(const I &x, const I &y) { return I(std::min(x.a, y.a), std::max(x.b, y.b)); }
static inline bool in(const I &x, const I &y) { return x.a >= y.a && x.b <= y.b; }   // x contained in y
static inline bool inside(const I &x, const I &y) { return x.a > y.a && x.b < y.b; } // x contained in the interior of y
static inline I meet(const I &x, const I &y) { // intersection; both contain the same number, so it is not empty
  double a = std::max(x.a, y.a), b = std::min(x.b, y.b);
  return a <= b ? I(a, b) : y;
}
static const I PI(3.141592653589793, 3.1415926535897936); // the two doubles around pi
static const I PIO2(1.5707963267948966, 1.5707963267948968);

// ---- sin and cos of a number: x = k pi/2 + r, Taylor polynomials of degree 19 and 18 in r, |r| <= 0.8, with
// alternating remainder
static inline void sc_point(double x, I &S, I &C) {
  double k = std::floor(x / 1.5707963267948966 + 0.5);
  if (std::fabs(k) > 1e6)
    throw Bad{"argument"};
  I r = I(x) - I(k) * PIO2, r2 = sq(r);
  if (mag(r) > 0.8)
    throw Bad{"reduction"};
  I s(0), c(0);
  static const int n = 9;
  static double f[22];
  static bool init = false;
  if (!init) {
    f[0] = 1;
    for (int i = 1; i < 22; i++)
      f[i] = f[i - 1] * i;
    init = true;
  } // exact up to 21! < 2^66: see below
  // factorials up to 18! are exact doubles; 19!, 20!, 21! are divisible by a high power of 2 and are exact as well
  for (int i = n; i >= 0; i--) {
    s = s * r2 + I(i % 2 ? -1.0 : 1.0) / I(f[2 * i + 1]);
    c = c * r2 + I(i % 2 ? -1.0 : 1.0) / I(f[2 * i]);
  }
  double e = 1e-20; // 0.8^21/21! < 2e-22, 0.8^20/20! < 5e-21
  s = s * r + I(-e, e);
  c = c + I(-e, e);
  long q = ((long)k % 4 + 4) % 4;
  if (q == 0) {
    S = s;
    C = c;
  } else if (q == 1) {
    S = c;
    C = -s;
  } else if (q == 2) {
    S = -s;
    C = -c;
  } else {
    S = -c;
    C = s;
  }
}
static inline void sc(const I &x, I &S, I &C) {
  I s1, c1, s2, c2;
  sc_point(x.a, s1, c1);
  if (x.a == x.b) {
    S = s1;
    C = c1;
    return;
  }
  if (wid(x) > 6) {
    S = I(-1, 1);
    C = I(-1, 1);
    return;
  }
  sc_point(x.b, s2, c2);
  S = hull(s1, s2);
  C = hull(c1, c2);
  // extrema: sin at pi/2 + m pi, cos at m pi
  double k0 = std::floor(x.a / 1.5707963267948966) - 1, k1 = std::ceil(x.b / 1.5707963267948966) + 1;
  for (double k = k0; k <= k1; k++) {
    I p = I(k) * PIO2;
    if (p.b < x.a || p.a > x.b)
      continue;
    long q = ((long)k % 4 + 4) % 4;
    if (q == 0)
      C.b = 1;
    else if (q == 1)
      S.b = 1;
    else if (q == 2)
      C.a = -1;
    else
      S.a = -1;
  }
  S = meet(S, I(-1, 1));
  C = meet(C, I(-1, 1));
}
static inline I isin(const I &x) {
  I s, c;
  sc(x, s, c);
  return s;
}
static inline I icos(const I &x) {
  I s, c;
  sc(x, s, c);
  return c;
}
static inline I iacos_pt(double y) { // arccos of a number in (-1, 1), checked with sc_point
  double t = std::acos(y), d = 1e-15;
  for (int i = 0; i < 40; i++, d *= 2) {
    I s, c1, c2;
    sc_point(t - d, s, c1);
    sc_point(t + d, s, c2);
    if (c1.a > y && c2.b < y)
      return I(dn(t - d), up(t + d));
  }
  throw Bad{"arccos"};
}
static inline I iacos(const I &y) { return I(iacos_pt(y.b).a, iacos_pt(y.a).b); }

// ---- jets in two variables, coefficients c[i][j] of X^i Y^j, i + j <= N
template <int N, class T = I> struct Jet {
  static const int M = (N + 1) * (N + 2) / 2;
  T c[M];
  static inline int id(int i, int j) {
    int n = i + j;
    return n * (n + 1) / 2 + j;
  }
  Jet() {
    for (int k = 0; k < M; k++)
      c[k] = T(0);
  }
  Jet(const T &x) {
    for (int k = 0; k < M; k++)
      c[k] = T(0);
    c[0] = x;
  }
  static Jet var(int k, const T &x) {
    Jet r(x);
    r.c[k == 0 ? id(1, 0) : id(0, 1)] = T(1);
    return r;
  }
  const T &operator()(int i, int j) const { return c[id(i, j)]; }
  T &operator()(int i, int j) { return c[id(i, j)]; }
  Jet tail() const {
    Jet r(*this);
    r.c[0] = T(0);
    return r;
  }
};
template <int N, class T> static inline Jet<N, T> operator+(const Jet<N, T> &x, const Jet<N, T> &y) {
  Jet<N, T> r;
  for (int k = 0; k < r.M; k++)
    r.c[k] = x.c[k] + y.c[k];
  return r;
}
template <int N, class T> static inline Jet<N, T> operator-(const Jet<N, T> &x, const Jet<N, T> &y) {
  Jet<N, T> r;
  for (int k = 0; k < r.M; k++)
    r.c[k] = x.c[k] - y.c[k];
  return r;
}
template <int N, class T> static inline Jet<N, T> operator-(const Jet<N, T> &x) {
  Jet<N, T> r;
  for (int k = 0; k < r.M; k++)
    r.c[k] = -x.c[k];
  return r;
}
template <int N, class T> static inline Jet<N, T> scale(const Jet<N, T> &x, const T &s) {
  Jet<N, T> r;
  for (int k = 0; k < r.M; k++)
    r.c[k] = x.c[k] * s;
  return r;
}
template <int N, class T> static inline Jet<N, T> operator*(const Jet<N, T> &x, const Jet<N, T> &y) {
  Jet<N, T> r;
  for (int n = 0; n <= N; n++)
    for (int j = 0; j <= n; j++) {
      const T &u = x.c[n * (n + 1) / 2 + j];
      if (isz(u))
        continue;
      for (int m = 0; m <= N - n; m++)
        for (int q = 0; q <= m; q++) {
          const T &v = y.c[m * (m + 1) / 2 + q];
          if (isz(v))
            continue;
          int k = (n + m) * (n + m + 1) / 2 + j + q;
          r.c[k] = r.c[k] + u * v;
        }
    }
  return r;
}
template <int N, class T>
static inline Jet<N, T> series(const Jet<N, T> &t, const T *co) { // sum co[k] t^k, t without constant term
  Jet<N, T> r(co[N]);
  for (int k = N - 1; k >= 0; k--) {
    r = r * t;
    r.c[0] = r.c[0] + co[k];
  }
  return r;
}
static inline double factd(int k) {
  double f = 1;
  for (int i = 2; i <= k; i++)
    f *= i;
  return f;
}

// ---- dual numbers v + d eps (value and derivative with respect to one parameter x).  With the tape, a computation is
// made first at the center x0 of a parameter interval (mode 1, all values are recorded) and then on the interval (mode
// 2): every value v is replaced by its intersection with v(x0) + v'(interval) (x - x0).  Both contain the true value
// for every x of the interval (mean value theorem).
struct Tape {
  int mode = 0;
  std::vector<I> v;
  size_t pos = 0;
  I h;
};
static Tape TP;
struct D {
  I v, d;
  D(double x = 0) : v(x), d(0) {}
  D(const I &x) : v(x), d(0) {}
  D(const I &x, const I &y) : v(x), d(y) {}
};
static inline bool isz(const D &x) { return isz(x.v) && isz(x.d); }
static inline D mk(I v, const I &d) {
  if (TP.mode == 1)
    TP.v.push_back(v);
  else if (TP.mode == 2)
    v = meet(v, TP.v[TP.pos++] + d * TP.h);
  return D(v, d);
}
static inline D operator+(const D &x, const D &y) {
  if (isz(x))
    return y;
  if (isz(y))
    return x;
  return mk(x.v + y.v, x.d + y.d);
}
static inline D operator-(const D &x, const D &y) { return mk(x.v - y.v, x.d - y.d); }
static inline D operator-(const D &x) { return D(-x.v, -x.d); }
static inline D operator*(const D &x, const D &y) {
  if (isz(x) || isz(y))
    return D(0.0);
  return mk(x.v * y.v, x.v * y.d + x.d * y.v);
}
static inline D operator/(const D &x, const D &y) {
  I q = x.v / y.v;
  return mk(q, (x.d - q * y.d) / y.v);
}
static inline void sc(const D &x, D &S, D &C) {
  I s, c;
  sc(x.v, s, c);
  S = mk(s, c * x.d);
  C = mk(c, -(s * x.d));
}
static inline D isin(const D &x) {
  D s, c;
  sc(x, s, c);
  return s;
}
static inline D icos(const D &x) {
  D s, c;
  sc(x, s, c);
  return c;
}
static inline D isqrt(const D &x) {
  I r = isqrt(x.v);
  return mk(r, x.d / (I(2) * r));
}
static inline I iasin(const I &y) { return PIO2 - iacos(y); }
static inline D iasin(const D &y) { return mk(iasin(y.v), y.d / isqrt(I(1) - sq(y.v))); }
static inline I val(const I &x) { return x; }
static inline I val(const D &x) { return x.v; }

template <int N, class T> static inline void jsc(const Jet<N, T> &x, Jet<N, T> &S, Jet<N, T> &C) {
  T s, c;
  sc(x.c[0], s, c);
  T ks[N + 1], kc[N + 1];
  Jet<N, T> t = x.tail();
  for (int k = 0; k <= N; k++) {
    T f(I(1) / I(factd(k)));
    T u = (k % 2 ? c : s), v = (k % 2 ? -s : c);
    if ((k / 2) % 2) {
      u = -u;
      v = -v;
    }
    ks[k] = u * f;
    kc[k] = v * f;
  }
  S = series<N, T>(t, ks);
  C = series<N, T>(t, kc);
}
template <int N, class T> static inline Jet<N, T> jsin(const Jet<N, T> &x) {
  Jet<N, T> s, c;
  jsc<N, T>(x, s, c);
  return s;
}
template <int N, class T> static inline Jet<N, T> jcos(const Jet<N, T> &x) {
  Jet<N, T> s, c;
  jsc<N, T>(x, s, c);
  return c;
}
template <int N, class T> static inline Jet<N, T> jrecip(const Jet<N, T> &x) {
  T q = T(1) / x.c[0], co[N + 1];
  co[0] = q;
  for (int k = 1; k <= N; k++)
    co[k] = -(co[k - 1] * q);
  return series<N, T>(x.tail(), co);
}
template <int N, class T> static inline Jet<N, T> jsqrt(const Jet<N, T> &x) {
  if (!(val(x.c[0]).a > 0))
    throw Bad{"square root"};
  T r = isqrt(x.c[0]), q = T(1) / x.c[0], co[N + 1];
  co[0] = r;
  for (int k = 1; k <= N; k++)
    co[k] = co[k - 1] * q * T(I(1.5 - k) / I(k));
  return series<N, T>(x.tail(), co);
}
// The jet t = t0 + tau, tau(0) = 0, with F(t) = 0, where the ball t0 contains the root at every base point and dF its
// derivative there: if tau is known below degree n, the part of degree n of F(t0 + tau) is (known terms) + dF tau_n.
template <int N, class T, class Fun> static inline Jet<N, T> implicit_time(Fun F, const T &dF, const T &t0) {
  if (has0(val(dF)))
    throw Bad{"velocity"};
  T q = T(1) / dF;
  Jet<N, T> t(t0);
  for (int n = 1; n <= N; n++) {
    Jet<N, T> v = F(t);
    for (int j = 0; j <= n; j++) {
      int k = n * (n + 1) / 2 + j;
      t.c[k] = t.c[k] - v.c[k] * q;
    }
  }
  return t;
}
// interval Newton: an interval that contains, for all data in the intervals used by f and df, exactly one zero of f
// near g
template <class F, class DF> static inline I newton(F f, DF df, double g, double r0 = 1e-13) {
  double m = g;
  for (int i = 0; i < 6; i++) {
    I d = df(I(m));
    if (has0(d))
      throw Bad{"newton"};
    double s = mid(f(I(m))) / mid(d);
    m -= s;
    if (std::fabs(s) < 1e-15)
      break;
  }
  double r = r0;
  for (int i = 0; i < 60; i++, r *= 2) {
    I T(m - r, m + r), d = df(T);
    if (has0(d))
      throw Bad{"newton"};
    I Y = I(m) - f(I(m)) / d;
    if (inside(Y, T)) {
      for (int k = 0; k < 20; k++) {
        double m2 = mid(Y);
        I Z = meet(Y, I(m2) - f(I(m2)) / df(Y));
        bool stop = wid(Z) > 0.95 * wid(Y);
        Y = Z;
        if (stop)
          break;
      }
      return Y;
    }
    double w = std::max(m - Y.a, Y.b - m);
    if (w > r)
      r = std::max(r, 0.6 * w);
  }
  throw Bad{"newton"};
}
#endif
