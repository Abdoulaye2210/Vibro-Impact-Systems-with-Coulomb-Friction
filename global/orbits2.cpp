// Second proof of the certified motions of higher order and of the motions of period 2T (interval arithmetic,
// ival.hpp).
//
// For each orbit the program proves that g^n has exactly one fixed point (phase, speed) in a small box, by the method
// of Krawczyk in these two coordinates, encloses the trace of D g^n, a lower bound of the speed on all n flights and,
// for elliptic orbits, the first Birkhoff coefficient b1 of g^n in the canonical coordinates (phi, E = W^2/2), with cos
// theta. It is independent of cap_orbits.py and cap_doubling.py, which work with ball arithmetic in the n phases.
//
// Units: amplitude and frequency of the force one.  g(phi, W) = (phi + th - pi, W - sin(phi + th) + sin phi - beta th),
// where the crossing time th solves W th + cos(phi + th) - cos phi + th sin phi - beta th^2/2 = kappa. Build: g++ -O2
// -std=c++17 -ffp-contract=off -o orbits2 orbits2.cpp      Run: ./orbits2 > ../logs/orbits2.log
#include "ival.hpp"
#include "nform.hpp"

struct Case {
  const char *name;
  double b, k;
  int n, half; // flights, half periods
  double p0, p1;
};

static I dec(double x) { return I(dn(x), up(x)); }

// ---- floating point
static bool fflight(double &p, double &w, double b, double k, double D[2][2]) {
  double s = 0, h = 0.02;
  auto dist = [&](double t) { return w * t + cos(p + t) - cos(p) + t * sin(p) - 0.5 * b * t * t - k; };
  auto vel = [&](double t) { return w - sin(p + t) + sin(p) - b * t; };
  while (dist(s) < 0) {
    if (vel(s) <= 0 || s > 60)
      return false;
    s += h;
  }
  for (int i = 0; i < 50; i++) {
    double d = dist(s) / vel(s);
    s -= d;
    if (fabs(d) < 1e-15)
      break;
  }
  double u = vel(s), tp = -(sin(p) - sin(p + s) + s * cos(p)) / u, tw = -s / u, c = cos(p + s);
  double A[2][2] = {{1 + tp, tw}, {-c * (1 + tp) + cos(p) - b * tp, 1 - c * tw - b * tw}}, B[2][2];
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++)
      B[i][j] = A[i][0] * D[0][j] + A[i][1] * D[1][j];
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++)
      D[i][j] = B[i][j];
  p = p + s - M_PI;
  w = u;
  return u > 0;
}

// ---- intervals
static double lowest(const I &p, const I &w, const I &b, const I &T) { // smallest speed on [0, T]
  double m = std::min(w.a, (w - isin(p + T) + isin(p) - b * T).a);
  I crit = PI - iacos(b); // cos = -b at +-crit
  for (int j = (int)floor(p.a / (2 * M_PI)) - 1; j <= (int)ceil((p.b + T.b) / (2 * M_PI)) + 1; j++)
    for (int s = -1; s <= 1; s += 2) {
      I u = I(s) * crit + I(2 * j) * PI, t = u - p;
      if (t.b < 0 || t.a > T.b)
        continue;
      m = std::min(m, (w - isin(u) + isin(p) - b * t).a);
    }
  return m;
}
static I crossing(const I &p, const I &w, const I &b, const I &k) {
  double pm = mid(p), wm = mid(w), bm = mid(b), km = mid(k), s = 0;
  while (wm * s + cos(pm + s) - cos(pm) + s * sin(pm) - 0.5 * bm * s * s < km)
    s += 0.02;
  I sp = isin(p), cp = icos(p);
  auto f = [&](const I &t) { return w * t + icos(p + t) - cp + t * sp - b * sq(t) * I(0.5) - k; };
  auto df = [&](const I &t) { return w - isin(p + t) + sp - b * t; };
  return newton(f, df, s, 1e-13);
}
static double flight(I &p, I &w, const I &b, const I &k, I D[2][2]) {
  I T = crossing(p, w, b, k);
  double m = lowest(p, w, b, T);
  I u = w - isin(p + T) + isin(p) - b * T, tp = I(0) - (isin(p) - isin(p + T) + T * icos(p)) / u, tw = I(0) - T / u,
    c = icos(p + T);
  I A[2][2] = {{I(1) + tp, tw}, {I(0) - c * (I(1) + tp) + icos(p) - b * tp, I(1) - c * tw - b * tw}}, B[2][2];
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++)
      B[i][j] = A[i][0] * D[0][j] + A[i][1] * D[1][j];
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++)
      D[i][j] = B[i][j];
  p = p + T - PI;
  w = u;
  return m;
}
// F(x) = g^n(x) - x - ((half - n) pi, 0) and its derivative; returns the smallest speed
static double residual(const Case &c, const I x[2], I F[2], I D[2][2]) {
  I p = x[0], w = x[1], b = dec(c.b), k = dec(c.k);
  double m = 1e9;
  D[0][0] = D[1][1] = I(1);
  D[0][1] = D[1][0] = I(0);
  for (int i = 0; i < c.n; i++)
    m = std::min(m, flight(p, w, b, k, D));
  F[0] = p - x[0] - I(c.half - c.n) * PI;
  F[1] = w - x[1];
  return m;
}

static bool certify(const Case &c) {
  double p = c.p0, w = 0, D[2][2];
  { // speed at the first phase from the two first phases
    double t = M_PI + c.p1 - c.p0;
    w = (c.k + cos(c.p0) - cos(c.p0 + t)) / t - sin(c.p0) + 0.5 * c.b * t;
  }
  for (int it = 0; it < 12; it++) {
    double q = p, v = w;
    D[0][0] = D[1][1] = 1;
    D[0][1] = D[1][0] = 0;
    for (int i = 0; i < c.n; i++)
      if (!fflight(q, v, c.b, c.k, D)) {
        printf("%s: lost\n", c.name);
        return false;
      }
    double f0 = q - p - (c.half - c.n) * M_PI, f1 = v - w, a = D[0][0] - 1, b = D[0][1], e = D[1][0], d = D[1][1] - 1,
           det = a * d - b * e;
    p -= (d * f0 - b * f1) / det;
    w -= (a * f1 - e * f0) / det;
  }
  double a = D[0][0] - 1, b = D[0][1], e = D[1][0], d = D[1][1] - 1, det = a * d - b * e;
  I Y[2][2] = {{I(d / det), I(-b / det)}, {I(-e / det), I(a / det)}};
  I X[2], F[2], J[2][2];
  // the operator of Krawczyk on the box X, with the center m
  auto krawczyk = [&](const I x[2], const I m[2], I K[2]) {
    I Fm[2], Jm[2][2], G[2], M[2][2];
    residual(c, m, Fm, Jm);
    residual(c, x, G, M);
    M[0][0] = M[0][0] - I(1);
    M[1][1] = M[1][1] - I(1);
    for (int i = 0; i < 2; i++) {
      K[i] = m[i] - (Y[i][0] * Fm[0] + Y[i][1] * Fm[1]);
      for (int j = 0; j < 2; j++)
        K[i] = K[i] + (I(i == j ? 1 : 0) - (Y[i][0] * M[0][j] + Y[i][1] * M[1][j])) * (x[j] - m[j]);
    }
  };
  bool ok = false;
  double low = 0, r = 1e-7;
  for (int attempt = 0; attempt < 14 && !ok; attempt++, r *= 0.3) {
    I m[2] = {I(p), I(w)}, K[2];
    X[0] = I(p - r, p + r);
    X[1] = I(w - r, w + r);
    try {
      krawczyk(X, m, K);
      ok = inside(K[0], X[0]) && inside(K[1], X[1]);
      for (int k = 0; ok && k < 5; k++) { // the same operator on the smaller box
        X[0] = meet(X[0], K[0]);
        X[1] = meet(X[1], K[1]);
        I q[2] = {I(mid(X[0])), I(mid(X[1]))};
        krawczyk(X, q, K);
      }
    } catch (Bad &) {
    }
  }
  printf("%s, beta = %g, kappa = %g, %d flights in %d half periods: exactly one fixed point of g^%d in a box of radius "
         "%.1e "
         "around (%.12f, %.12f): %d\n",
         c.name, c.b, c.k, c.n, c.half, c.n, r / 0.3, p, w, ok);
  if (!ok)
    return false;
  low = residual(c, X, F, J);
  I tr = J[0][0] + J[1][1];
  printf("  phase [%.12f, %.12f], speed [%.12f, %.12f], smallest speed >= %.6f, trace in [%.9f, %.9f]\n", X[0].a,
         X[0].b, X[1].a, X[1].b, low, tr.a, tr.b);
  if (tr.a > -2 && tr.b < 2) {
    typedef Jet<3> Q;
    I bb = dec(c.b), kk = dec(c.k), E0 = sq(X[1]) * I(0.5);
    Q ph = Q::var(0, X[0]), E = Q::var(1, E0), W = jsqrt<3, I>(scale(E, I(2)));
    I pp = X[0], ww = X[1];
    for (int i = 0; i < c.n; i++) {
      I T0 = crossing(pp, ww, bb, kk), u = ww - isin(pp + T0) + isin(pp) - bb * T0;
      Q sp = jsin<3, I>(ph), cp = jcos<3, I>(ph);
      auto f = [&](const Q &t) { return W * t + jcos<3, I>(ph + t) - cp + t * sp - scale(t * t, bb * I(0.5)) - Q(kk); };
      Q t = implicit_time<3, I>(f, u, T0);
      W = W - jsin<3, I>(ph + t) + sp - scale(t, bb);
      ph = ph + t - Q(PI);
      pp = pp + T0 - PI;
      ww = u;
    }
    Q G0 = ph, G1 = scale(W * W, I(0.5));
    auto R = birkhoff<3, I>(G0, G1);
    printf("  elliptic, cos theta in [%.9f, %.9f], b1 in [%.8g, %.8g], b1 != 0: %d\n", R.cos.a, R.cos.b, R.b1.a, R.b1.b,
           R.b1.a > 0 || R.b1.b < 0);
  }
  return ok && low > 0;
}

int main() {
  std::vector<Case> cs = {
      {"type 3", 0.1, 60, 1, 3, 0.49069488916393783, 0.49069488916393783 + 2 * M_PI},
      {"type 3, partner", 0.1, 60, 1, 3, -3.6322875427537316, -3.6322875427537316 + 2 * M_PI},
      {"type 2", 0.05, 40, 2, 4, 0.5211749867425219, 3.3263827476160674},
      {"type 2, partner", 0.05, 40, 2, 4, 1.5882354219197412, 3.8971420534195613},
      {"type 5/3", 0.02, 50, 3, 5, 0.511179406897682, 2.615494103976602},
      {"type 5/3, partner", 0.02, 50, 3, 5, 1.054455546018403, 2.8859701211607014},
      {"type 7/3", 0.02, 60, 3, 7, 0.5290807000487173, 4.048477977389529},
      {"type 7/3, partner", 0.02, 60, 3, 7, 1.1279231376010797, 4.366781190376285},
      {"type 3/2", 0.005, 60, 4, 6, 0.28158766761227844, 2.138558219875175},
      {"type 3/2, partner", 0.005, 60, 4, 6, 0.9277297991803558, 2.4863603178912506},
      {"type 1/3", 0.005, 0.8, 3, 1, 0.11592979492759634, -2.121539052051126},
      {"type 1/3, partner", 0.005, 0.8, 3, 1, 1.0714015003638244, -1.2899873757723415},
      {"type 1/2, partner", 0.0001, 4, 4, 2, -0.29579680565735694, -2.0265968542054402},
      {"type 1/2", 0.0001, 4, 4, 2, 1.207125548563137, -0.6391246852983439},
      {"period 2T", 0.42, 1.78, 4, 4, 1.28613803646, 0.374369084288},
      {"period 2T", 0.45, 1.68, 4, 4, 1.22784499995, 0.481539302064},
      {"period 2T", 0.5, 1.49, 4, 4, 1.29675869319, 0.646451208581},
      {"period 2T", 0.5, 1.48, 4, 4, 1.40120637063, 0.636594532009},
      {"period 2T", 0.5, 1.465, 4, 4, 1.42836247706, 0.635820648422},
      {"period 2T", 0.55, 1.21, 4, 4, 1.46057086886, 0.836269023834},
      {"period 2T", 0.57, 1.08, 4, 4, 1.46756780834, 0.929924881084},
  };
  int good = 0;
  for (auto &c : cs)
    good += certify(c);
  printf("%d of %d orbits proved\n", good, (int)cs.size());
}
