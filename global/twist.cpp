// Second Birkhoff coefficient and the resonance of order four along the twistless curves of S1 and of A (interval
// arithmetic).
//
// S1 is described by S = sin(phi_1) = pi beta/2 and w = W/C, C = sqrt(1 - S^2), kappa = C (pi w - 2); its twist b1
// vanishes where C^2 = N2(w)/N1(w) (closed form of the paper).  A is described by beta and r = |rho| (closed form of
// the asymmetric motion).
//   ./twist S1 Smax        b2 < 0 and positive smallest speed for 0 <= S <= Smax along the zero curve of S1
//   ./twist A bmax         for 0 <= beta <= bmax: a zero r(beta) of b1(A), enclosed by a change of sign of Shat, b2 < 0
//   there, speed > 0
//   ./twist A4 bmax        along the curve cos(theta) = 0 of A: the quotient 2|d|/|b1| of the resonance of order four
//   ./twist check          values at single points
//   ./twist curves n       floating point values along the curves, for the graphs
// Build: g++ -O2 -std=c++17 -ffp-contract=off -o twist twist.cpp
#include "nform.hpp"
#include "shat.hpp"
#include <cstring>
#include <ctime>
template <int N, class T> static Jet<N, T> cst(const T &x) { return Jet<N, T>(x); }
// flight from the wall reached at the phase phi, speed W, to the other wall: time and speed as jets; dir = 1: leaves
// the right wall
template <int N, class T>
static void flight(const Jet<N, T> &phi, const Jet<N, T> &W, const T &beta, const T &kappa, const T &th0, int dir,
                   Jet<N, T> &th, Jet<N, T> &Wp) {
  Jet<N, T> s0, c0;
  jsc<N, T>(phi, s0, c0);
  T sg(dir > 0 ? 1.0 : -1.0), hb = beta * T(0.5);
  auto F = [&](const Jet<N, T> &t) {
    return W * t + scale(jcos<N, T>(phi + t) - c0 + t * s0, sg) - scale(t * t, hb) - cst<N, T>(kappa);
  };
  T v0 = W.c[0] - sg * (isin(phi.c[0] + th0) - isin(phi.c[0])) - beta * th0;
  th = implicit_time<N, T>(F, v0, th0);
  Wp = W - scale(jsin<N, T>(phi + th) - s0, sg) - scale(th, beta);
}
template <int N, class T> static void mapS1(const T &S, const T &w, Jet<N, T> &G0, Jet<N, T> &G1) {
  T C = isqrt(T(1) - S * S), beta = T(I(2) / PI) * S, W = w * C, kappa = C * (T(PI) * w - T(2)), ph = iasin(S);
  Jet<N, T> phi = Jet<N, T>::var(0, ph), Wj = jsqrt<N, T>(scale(Jet<N, T>::var(1, W * W * T(0.5)), T(2.0))), th, Wp;
  flight<N, T>(phi, Wj, beta, kappa, T(PI), 1, th, Wp);
  G0 = phi + th - cst<N, T>(T(PI) + ph);
  G1 = scale(Wp * Wp, T(0.5)) - cst<N, T>(W * W * T(0.5));
}
template <class T> struct MA {
  T phi, delta, W, WL, kappa;
};
template <class T> static MA<T> motionA(const T &beta, const T &r) { // A: rho = -r < 0
  T cr = icos(r), sr = isin(r), t = beta * T(PIO2) / cr, C = isqrt(T(1) - t * t), sc_ = sr / r, Wh = C * sc_ * T(PIO2);
  MA<T> o;
  o.kappa = C * (sc_ * T(PI * PIO2) - T(2) * cr - T(2) * r * sr);
  o.phi = iasin(t) + r;
  o.delta = T(PI) - T(2) * r;
  o.W = Wh - beta * r;
  o.WL = Wh + beta * r;
  return o;
}
template <int N, class T> static void mapA(const T &beta, const T &r, Jet<N, T> &G0, Jet<N, T> &G1) {
  MA<T> o = motionA(beta, r);
  Jet<N, T> phi = Jet<N, T>::var(0, o.phi), W = jsqrt<N, T>(scale(Jet<N, T>::var(1, o.W * o.W * T(0.5)), T(2.0))), t1,
            WL, t2, W2;
  flight<N, T>(phi, W, beta, o.kappa, o.delta, 1, t1, WL);
  Jet<N, T> p1 = phi + t1;
  flight<N, T>(p1, WL, beta, o.kappa, T(I(2) * PI) - o.delta, -1, t2, W2);
  G0 = p1 + t2 - cst<N, T>(T(I(2) * PI) + o.phi);
  G1 = scale(W2 * W2, T(0.5)) - cst<N, T>(o.W * o.W * T(0.5));
}
// smallest speed on a flight that starts at the phase p with speed W (dir = 1: from the right wall): critical points
// cos = -dir beta
static double minspeed(const I &p, const I &W, const I &len, const I &beta, int dir) {
  double m = std::min(W.a, (W - (dir > 0 ? I(1) : I(-1)) * (isin(p + len) - isin(p)) - beta * len).a);
  I cc = iacos(dir > 0 ? -beta : beta);
  for (int k = -1; k <= 2; k++)
    for (int s = -1; s <= 1; s += 2) {
      I u = I(s) * cc + I(2 * k) * PI, th = u - p;
      if (th.b < 0 || th.a > len.b)
        continue;
      I v = W - (dir > 0 ? I(1) : I(-1)) * (isin(u) - isin(p)) - beta * th;
      m = std::min(m, v.a);
    }
  return m;
}
static I N1(const I &w) {
  return I(2) * sq(PI) * w * w * w - (I(2) * PI * sq(PI) - I(4) * PI) * w * w - I(16) * w + I(2) * PI * (I(4) + sq(PI));
}
static I N2(const I &w) { return (PI * w - I(2)) * (I(5) * PI * w * w - I(4) * (sq(PI) - I(2)) * w - I(4) * PI); }
static I dN1(const I &w) { return I(6) * sq(PI) * w * w - I(2) * (I(2) * PI * sq(PI) - I(4) * PI) * w - I(16); }
static I dN2(const I &w) {
  return I(15) * sq(PI) * w * w - I(2) * (I(4) * PI * sq(PI) + I(2) * PI) * w + I(4) * sq(PI) - I(16);
}
static I w_of(const I &C2) {
  double lo = 2.34, hi = 2.54, c = mid(C2);
  for (int i = 0; i < 60; i++) {
    double m = (lo + hi) / 2;
    if (mid(N2(I(m)) - I(c) * N1(I(m))) < 0)
      lo = m;
    else
      hi = m;
  }
  return newton([&](const I &w) { return N2(w) - C2 * N1(w); }, [&](const I &w) { return dN2(w) - C2 * dN1(w); },
                (lo + hi) / 2);
}
static D zeroS1(const D &S) {
  I C2 = I(1) - sq(S.v), w = w_of(C2);
  return D(w, -(I(2) * S.v * S.d * N1(w)) / (dN2(w) - C2 * dN1(w)));
}
struct Res {
  I b2, b1;
  double speed;
};
static Res pointS1(const I &S) {
  auto f = [](const D &s) {
    Jet<5, D> a, b;
    mapS1<5, D>(s, zeroS1(s), a, b);
    return birkhoff<5, D>(a, b).b2;
  };
  Res r;
  r.b2 = on_interval(f, S).v;
  I w = w_of(I(1) - sq(S)), C = isqrt(I(1) - sq(S));
  r.speed = minspeed(iasin(S), w * C, PI, I(2) / PI * S, 1);
  return r;
}
static I b1p(double beta, double r) {
  Jet<3, I> a, b;
  mapA<3, I>(I(beta), I(r), a, b);
  return birkhoff<3, I>(a, b).b1;
}
static double guessA(double beta, double g) {
  for (int i = 0; i < 30; i++) {
    double h = 1e-7, s = mid(b1p(beta, g)) / ((mid(b1p(beta, g + h)) - mid(b1p(beta, g - h))) / (2 * h));
    g -= s;
    if (fabs(s) < 1e-13)
      break;
  }
  return g;
}
// Tube around the curve r = r(beta): r = r0 + r1 (beta - m) + eta, |eta| <= eps, for beta in an interval with the
// center m.  The numbers r0, r1, eps are chosen in floating point; that the curve lies in the tube is proved by a
// change of sign between eta = -eps and eta = eps.
struct Tube {
  double m, r0, r1, eps;
  I at(const I &b, const I &eta) const { return I(r0) + I(r1) * (b - I(m)) + eta; }
};
template <class G> static Tube tube(const I &X, double g, G guess, double add) {
  Tube t;
  t.m = mid(X);
  t.r0 = guess(t.m, g);
  double w = 0.5 * (X.b - X.a), rb = guess(X.b, t.r0), ra = guess(X.a, t.r0);
  t.r1 = w > 0 ? (rb - ra) / (2 * w) : 0;
  t.eps = 1.5 * std::max(fabs(ra - t.r0 + t.r1 * w), fabs(rb - t.r0 - t.r1 * w)) + add;
  return t;
}
template <class F>
static I along(F f, const Tube &t, const I &X, const I &eta) { // f(beta, r) on the line of the tube with the offset eta
  return on_interval([&](const D &b) { return f(b, D(t.at(b.v, eta), I(t.r1) * b.d)); }, X).v;
}
static double G_;
static D fsh(const D &b, const D &r) {
  I c;
  D v;
  try {
    v = shat(b, r, false, c);
  } catch (Outside &) {
    throw Bad{"outside the domain"};
  }
  if (!(c.a > -0.5))
    throw Bad{"resonance of order three"};
  return v;
} // sign of -b1 for cos(theta) > -1/2
static D fb2(const D &b, const D &r) {
  Jet<5, D> x, y;
  mapA<5, D>(b, r, x, y);
  return birkhoff<5, D>(x, y).b2;
}
static double speedA(const I &beta, const I &r) {
  MA<I> o = motionA(beta, r);
  return std::min(minspeed(o.phi, o.W, o.delta, beta, 1),
                  minspeed(o.phi + o.delta, o.WL, I(2) * PI - o.delta, beta, -1));
}
template <class F>
static bool signs(F f, const Tube &t, const I &X, int s0, int s1,
                  int depth = 0) { // sign of f on the two sides of the tube
  try {
    I u = along(f, t, X, I(-t.eps)), v = along(f, t, X, I(t.eps));
    if ((s0 > 0 ? u.a > 0 : u.b < 0) && (s1 > 0 ? v.a > 0 : v.b < 0))
      return true;
    if ((s0 > 0 ? u.b < 0 : u.a > 0) || (s1 > 0 ? v.b < 0 : v.a > 0))
      return false;
  } catch (Bad &) {
  }
  if (depth > 9)
    return false;
  double m = mid(X);
  return signs(f, t, I(X.a, m), s0, s1, depth + 1) && signs(f, t, I(m, X.b), s0, s1, depth + 1);
}
static Res pointA(const I &X) {
  Res q;
  q.b2 = I(1);
  q.speed = -1;
  for (double add : {1e-8, 1e-9, 1e-10}) {
    Tube t = tube(X, G_, guessA, add);
    if (!signs(fsh, t, X, 1, -1))
      continue;
    I e(-t.eps, t.eps);
    q.b2 = along(fb2, t, X, e);
    q.speed = speedA(X, t.at(X, e));
    q.b1 = t.at(X, e);
    if (q.b2.b < 0)
      return q;
    if (t.eps > 5 * add)
      break;
  }
  return q;
}
// curve cos(theta) = 0 of A: trace of the return map DG as a function of r
template <class T> static T traceA(const T &beta, const T &r) {
  MA<T> o = motionA(beta, r);
  T psi = o.phi - r, aR = T(2) * icos(psi + r) / o.W, aL = T(2) * icos(psi - r) / o.WL;
  return T(2) - T(I(2) * PI) * (aL + aR) + aL * aR * (T(PI) * T(PI) - T(4) * r * r);
}
static double guess4(double beta, double g) {
  for (int i = 0; i < 30; i++) {
    D y = traceA(D(I(beta)), D(I(g), I(1)));
    double d = mid(y.v) / mid(y.d);
    g -= d;
    if (fabs(d) < 1e-14)
      break;
  }
  return g;
}
static D T4(const Cx<D> &d, const D &b1) { return D(4) * ab2(d) / (b1 * b1); } // (2|d|/b1)^2
static D fq4(const D &b, const D &r) {
  Jet<3, D> u, v;
  mapA<3, D>(b, r, u, v);
  Nform<3, D> z = birkhoff<3, D>(u, v, true);
  return T4(z.d03, z.b1);
}
static D ftr(const D &b, const D &r) { return traceA(b, r); }
int main(int argc, char **argv) {
  setbuf(stdout, 0);
  clock_t t0 = clock();
  auto sec = [&]() { return double(clock() - t0) / CLOCKS_PER_SEC; };
  const char *what = argc > 1 ? argv[1] : "check";
  if (!strcmp(what, "check")) {
    for (double S : {0.0, 0.5, 0.9, 0.95, 0.98, 0.99, 0.9916}) {
      Res r = pointS1(I(S));
      printf("S1, S = %.4f: b2 in [%.8g, %.8g], smallest speed %.7f\n", S, r.b2.a, r.b2.b, r.speed);
    }
    double g = 0.36233756144743334;
    for (double b : {0.4, 0.40002856294586}) {
      Jet<5, I> x, y;
      g = guessA(0.40002856294586, g);
      mapA<5, I>(I(b), I(b == 0.4 ? 0.36233756144743334 : g), x, y);
      Nform<5, I> n = birkhoff<5, I>(x, y);
      MA<I> o = motionA(I(b), I(b == 0.4 ? 0.36233756144743334 : g));
      printf(
          "A, beta = %.14f: kappa in [%.12f, %.12f], b1 in [%.8g, %.8g], b2 in [%.8g, %.8g], cos in [%.10f, %.10f]\n",
          b, o.kappa.a, o.kappa.b, n.b1.a, n.b1.b, n.b2.a, n.b2.b, n.cos.a, n.cos.b);
    }
    printf("%.2f s\n", sec());
    return 0;
  }
  if (!strcmp(what,
              "curves")) { // beta, kappa, cos(theta), b2 on the zero curves of b1; beta, kappa on the curves cos(theta)
                           // = c of A
    int n = atoi(argv[2]);
    for (int i = 0; i <= n; i++) {
      double S = 0.9916 * sin(M_PI / 2 * i / n), C = sqrt(1 - S * S), w = mid(w_of(I(1) - sq(I(S))));
      printf("S1 %.10f %.10f %.10f %.8g\n", 2 * S / M_PI, C * (M_PI * w - 2), 1 - M_PI / w, mid(pointS1(I(S)).b2));
    }
    double g = guessA(1e-9, 0.4964), b0 = 1e-9;
    for (int i = 0; i <= n; i++) {
      double b = 1e-9 + 0.6 * i / n;
      while (b0 < b) {
        b0 = std::min(b, b0 + 5e-4);
        g = guessA(b0, g);
      }
      Jet<5, I> x, y;
      mapA<5, I>(I(b), I(g), x, y);
      Nform<5, I> z = birkhoff<5, I>(x, y);
      printf("A %.10f %.10f %.10f %.8g\n", b, mid(motionA(I(b), I(g)).kappa), mid(z.cos), mid(z.b2));
    }
    for (double c : {0.0, -0.5, -1.0}) {
      for (int i = 0; i <= n; i++) {
        double b = 1e-9 + 0.617 * i / n, lo = 1e-3, hi = std::min(1.2, acos(M_PI * b / 2) - 1e-7);
        for (int j = 0; j < 60; j++) {
          double m = (lo + hi) / 2;
          if (mid(traceA(I(b), I(m))) > 2 * c)
            lo = m;
          else
            hi = m;
        }
        double v = -1;
        try {
          v = speedA(I(b), I(lo));
        } catch (Bad &) {
        }
        printf("C%g %.10f %.10f %.6f\n", c, b, mid(motionA(I(b), I(lo)).kappa), v);
      }
    }
    return 0;
  }
  double top = atof(argv[2]);
  if (!strcmp(what, "S1") || !strcmp(what, "A")) {
    bool isA = what[0] == 'A';
    double x = 0, h = 1e-4, worst = -1e300, sp = 1e9, hmin = 1;
    long n = 0;
    bool ok = true;
    G_ = guessA(1e-9, 0.4964);
    double g = G_, next = 0.05;
    while (x < top) {
      double y = std::min(top, x + h);
      bool good = false;
      Res r;
      try {
        I X(x, y);
        if (isA) {
          G_ = guessA((x + y) / 2, g);
          r = pointA(X);
        } else
          r = pointS1(X);
        good = r.b2.b < 0 && r.speed > 0;
      } catch (Bad &) {
      }
      if (!good) {
        h *= 0.5;
        if (h < 1e-13) {
          ok = false;
          printf("  not decided near %.12f\n", x);
          break;
        }
        continue;
      }
      if (isA)
        g = G_;
      n++;
      worst = std::max(worst, r.b2.b);
      sp = std::min(sp, r.speed);
      hmin = std::min(hmin, y - x);
      x = y;
      h *= 1.3;
      if (x > next) {
        printf("   %.6f reached: %ld intervals, b2 in [%.6g, %.6g]%s, %.0f s\n", x, n, r.b2.a, r.b2.b, isA ? "" : "",
               sec());
        next += 0.05;
      }
    }
    if (isA) {
      MA<I> o = motionA(I(top), I(guessA(top, g)));
      printf("A: 0 <= beta <= %.6f: zero of b1 with b2 <= %.6g and smallest speed >= %.6f: %d (%ld intervals, smallest "
             "%.1e, %.0f s); at the end r = %.8f, kappa = %.8f\n",
             top, worst, sp, ok, n, hmin, sec(), guessA(top, g), mid(o.kappa));
    } else
      printf("S1: 0 <= S <= %.6f (beta <= %.8f): b2 <= %.6g and smallest speed >= %.6f: %d (%ld intervals, smallest "
             "%.1e, %.0f s)\n",
             top, 2 * top / M_PI, worst, sp, ok, n, hmin, sec());
  }
  if (!strcmp(what, "A4")) {
    double x = argc > 3 ? atof(argv[3]) : 0, h = 1e-4, qa = 1e9, qb = -1e9, sp = 1e9, g = 0;
    long n = 0;
    bool ok = true;
    {
      double lo = 1e-3, hi = 0.52;
      for (int i = 0; i < 60; i++) {
        double m = (lo + hi) / 2;
        if (mid(traceA(I(x + 1e-9), I(m))) > 0)
          lo = m;
        else
          hi = m;
      }
      g = lo;
    }
    double next = x + 0.05;
    while (x < top) {
      double y = std::min(top, x + h);
      bool good = false;
      I q;
      double s = 0;
      try {
        I X(x, y);
        Tube t = tube(X, g, guess4, 1e-12);
        I e(-t.eps, t.eps);
        if (!signs(ftr, t, X, 1, -1))
          throw Bad{"zero of the trace"};
        q = along(fq4, t, X, e);
        s = speedA(X, t.at(X, e));
        if (y - x < 1e-3)
          g = t.r0;
        good = s > 0 && (q.b < 1 || q.a > 1);
      } catch (Bad &) {
      }
      if (!good) {
        h *= 0.5;
        if (h < 1e-12) {
          ok = false;
          printf("  not decided near %.12f: quotient^2 in [%.6g, %.6g], speed %.4g\n", x, q.a, q.b, s);
          break;
        }
        continue;
      }
      n++;
      qa = std::min(qa, q.a);
      qb = std::max(qb, q.b);
      sp = std::min(sp, s);
      x = y;
      h *= 1.3;
      if (x > next) {
        printf(
            "   %.6f reached: %ld intervals, quotient^2 in [%.6g, %.6g], r = %.6f, kappa = %.6f, speed %.4f, %.0f s\n",
            x, n, q.a, q.b, g, mid(motionA(I(x), I(g)).kappa), s, sec());
        next += 0.05;
      }
    }
    printf("A4: beta <= %.6f: (2|d|/b1)^2 in [%.6g, %.6g], smallest speed >= %.5f: %d (%ld intervals, %.0f s)\n", x, qa,
           qb, sp, ok, n, sec());
  }
}
