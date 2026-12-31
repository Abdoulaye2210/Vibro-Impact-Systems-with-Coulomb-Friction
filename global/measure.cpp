// Upper bounds for the measure of the conservative set, by exclusion of boxes (interval arithmetic).
//
// Let S be the set of the pairs (phi, E) of the reduced phase and the energy E = W^2/2 of a departure whose motion
// never has a velocity zero.  Almost every pair of S belongs to a motion that is free of velocity zeros in the past
// as well and whose speed never exceeds V2.  The program divides the rectangle 0 <= phi <= 2 pi, 0 <= W <= V2 into
// boxes and drops a box if it proves that every motion that starts in it
//   - has a velocity zero in one of the next flights, or
//   - followed backward, reaches the speed zero in one of the earlier flights or departs with a speed above V2.
// The backward flights are flights with the friction -beta at the phase -phi, because the inverse of the reduced map
// is conjugate to the map with friction -beta by (phi, E) -> (-phi, E).  A box that is not decided is divided until
// its sides are smaller than the given limits; the boxes that are left cover S up to a null set.
// Output: the area of these boxes in the plane of (phi, E), a bound for Leb(S), and the bound
//   Leb(Omega) = (1/pi) int_S theta dphi dE
// for the measure of the conservative set in the state space (theta = duration of the flight).
//
// Build: g++ -O2 -std=c++17 -ffp-contract=off -o measure measure.cpp
// Run:   ./measure beta kappa level [wmax [file]]
// The smallest boxes have the sides 2 pi/2^level in phi and V/2^level in W, where V is V2 or, if it is given, the bound
// wmax, which the program proves first.  The boxes that are left are written to the file.
#include "ival.hpp"
#include <cstdlib>
#include <ctime>

enum Result { FREE, ZERO, OPEN };
struct Pair {
  I p, w;
};
static I KAPPA;

static double distance(double p, double w, double b, double s) {
  return w * s + cos(p + s) - cos(p) + s * sin(p) - 0.5 * b * s * s;
}
static double speed(double p, double w, double b, double s) { return w - sin(p + s) + sin(p) - b * s; }

// smallest speed on [0, len] for all pairs of the box: the speed has its minima at the ends or where cos = -b
static double low_speed(const Pair &x, const I &b, const I &crit, const I &len) {
  double m = std::min(x.w.a, (x.w - (isin(x.p + len) - isin(x.p)) - b * len).a);
  int k0 = (int)std::floor(x.p.a / (2 * M_PI)) - 1, k1 = (int)std::ceil((x.p.b + len.b) / (2 * M_PI)) + 1;
  for (int k = k0; k <= k1; k++)
    for (int s = -1; s <= 1; s += 2) {
      I u = I(s) * crit + I(2 * k) * PI, th = u - x.p;
      if (th.b < 0 || th.a > len.b)
        continue;
      m = std::min(m, (x.w - (isin(u) - isin(x.p)) - b * th).a);
    }
  return m;
}

// one flight of all pairs of the box; time and derivative of (phi, W) if all flights are free of velocity zeros
static Result flight(const Pair &x, const I &b, const I &crit, I &T, I A[2][2]) {
  double p = mid(x.p), w = mid(x.w), bb = mid(b), ka = mid(KAPPA), s = 0, h = 0.04;
  bool zero = false;
  if (!(x.w.a > 0)) { // speeds near zero: the flight ends at once if the acceleration is negative
    if (x.w.b <= 0)
      return ZERO;
  }
  for (int i = 0; i < 4000; i++) {
    double s2 = s + h;
    if (speed(p, w, bb, s2) <= 0) {
      zero = true;
      s = s2;
      break;
    }
    if (distance(p, w, bb, s2) >= ka) {
      s = s2;
      break;
    }
    s = s2;
  }
  I sp, cp;
  sc(x.p, sp, cp);
  auto dist = [&](const I &t) { return x.w * t + icos(x.p + t) - cp + t * sp - I(0.5) * b * sq(t) - KAPPA; };
  auto vel = [&](const I &t) { return x.w - isin(x.p + t) + sp - b * t; };
  if (zero) {
    // try a few times after the zero of the center
    for (int i = 0; i < 40; i++) {
      double t = s + 0.03 * i;
      if (vel(I(t)).b < 0) {
        const int n = 24;
        bool ok = true;
        for (int k = 0; k < n && ok; k++)
          ok = dist(I(t * k / n, t * (k + 1) / n)).b < 0;
        return ok ? ZERO : OPEN;
      }
    }
    return OPEN;
  }
  for (int i = 0; i < 40; i++) {
    double d = (distance(p, w, bb, s) - ka) / speed(p, w, bb, s);
    s -= d;
    if (fabs(d) < 1e-13)
      break;
  }
  try {
    double u = speed(p, w, bb, s), r = std::max(1e-13, 1.2 * (0.5 * wid(x.p) * (1 + s) + 0.5 * wid(x.w) * s) / u);
    if (!(r < 0.5))
      return OPEN;
    T = newton(dist, vel, s, r);
  } catch (Bad &) {
    return OPEN;
  }
  if (!(T.a > 0) || low_speed(x, b, crit, T) <= 0)
    return OPEN;
  I u1 = vel(T), c1 = icos(x.p + T), tp = -(sp - isin(x.p + T) + T * cp) / u1, tw = -T / u1;
  A[0][0] = I(1) + tp;
  A[0][1] = tw;
  A[1][0] = cp - c1 * A[0][0] - b * tp;
  A[1][1] = I(1) - (c1 + b) * tw;
  return FREE;
}

static bool image(const Pair &x, const I &b, const I &T, Pair &y) {
  y.p = x.p + T - PI;
  y.w = x.w - isin(x.p + T) + isin(x.p) - b * T;
  return true;
}

// follows the box for at most n flights; true if it is excluded
static bool excluded(const Pair &box, const I &b, const I &crit, double v2, int n, double &tmax) {
  Pair c, x = box;
  c.p = I(mid(box.p));
  c.w = I(mid(box.w));
  I dp = box.p - c.p, dw = box.w - c.w, M[2][2] = {{I(1), I(0)}, {I(0), I(1)}};
  for (int k = 0; k < n; k++) {
    I T, A[2][2];
    Result r = flight(x, b, crit, T, A);
    if (r == ZERO)
      return true;
    if (r == OPEN)
      return false;
    if (k == 0)
      tmax = std::min(tmax, T.b);
    Pair y;
    image(x, b, T, y);
    I Tc, Ac[2][2];
    if (flight(c, b, crit, Tc, Ac) != FREE)
      return false;
    Pair cy;
    image(c, b, Tc, cy);
    c = cy;
    I N[2][2];
    for (int i = 0; i < 2; i++)
      for (int j = 0; j < 2; j++)
        N[i][j] = A[i][0] * M[0][j] + A[i][1] * M[1][j];
    for (int i = 0; i < 2; i++)
      for (int j = 0; j < 2; j++)
        M[i][j] = N[i][j];
    x.p = meet(y.p, c.p + M[0][0] * dp + M[0][1] * dw);
    x.w = meet(y.w, c.w + M[1][0] * dp + M[1][1] * dw);
    if (x.w.a > v2)
      return true;
    if (wid(x.p) > 1.5)
      return false;
  }
  return false;
}

// Upper bound for the speed after n flights, for a small box in which some flights may have a velocity zero: every time
// at which the distance kappa can be reached is taken into account.
static double fastest(const Pair &x, const I &b, int n) {
  if (n == 0)
    return x.w.b;
  double best = 0, end = up((x.w.b + 2) / b.a);
  I sp, cp;
  sc(x.p, sp, cp);
  for (double t = 0; t < end; t += 0.01) {
    I S(t, t + 0.0100001), d = x.w * S + icos(x.p + S) - cp + S * sp - I(0.5) * b * sq(S) - KAPPA;
    if (d.a > 0 || d.b < 0)
      continue;
    I u = x.w - isin(x.p + S) + sp - b * S;
    if (u.b <= 0)
      continue;
    Pair y;
    y.p = x.p + S - PI;
    y.w = I(std::max(u.a, 0.0), u.b);
    best = std::max(best, fastest(y, b, n - 1));
  }
  return best;
}

// Proves for all phases: two flights that start with a speed in [wmax, v2] end with a smaller speed, and two flights
// that start with a speed in (0, wmax] end with a speed of at most wmax (if they are free of velocity zeros).  Then
// almost every motion that is free of velocity zeros for all times departs from the walls with speeds of at most wmax
// only, by recurrence.
static bool drift(double wmax, double v2, const I &b, const I &crit, long &boxes) {
  struct C {
    double p0, p1, w0, w1;
  };
  std::vector<C> st;
  double top = up(2 * PI.b);
  for (int i = 0; i < 64; i++) {
    double p0 = top * i / 64, p1 = top * (i + 1) / 64;
    st.push_back({p0, p1, 0.0, wmax});
    for (int j = 0; j < 16; j++)
      st.push_back({p0, p1, wmax + (v2 - wmax) * j / 16, j == 15 ? v2 : wmax + (v2 - wmax) * (j + 1) / 16});
  }
  while (!st.empty()) {
    C c = st.back();
    st.pop_back();
    if (++boxes > 20000000)
      return false;
    Pair x, z;
    x.p = I(c.p0, c.p1);
    x.w = I(c.w0, c.w1);
    z.p = I(mid(x.p));
    z.w = I(mid(x.w));
    I dp = x.p - z.p, dw = x.w - z.w, M[2][2] = {{I(1), I(0)}, {I(0), I(1)}};
    bool upper = c.w0 >= wmax, done = false, open = false;
    for (int k = 0; k < 2 && !done && !open; k++) {
      I T, A[2][2], Tc, Ac[2][2];
      Result r = flight(x, b, crit, T, A);
      if (r == ZERO)
        done = true;
      else if (r == OPEN || flight(z, b, crit, Tc, Ac) != FREE)
        open = true;
      else {
        Pair y, cy;
        image(x, b, T, y);
        image(z, b, Tc, cy);
        z = cy;
        I N[2][2];
        for (int i = 0; i < 2; i++)
          for (int j = 0; j < 2; j++)
            N[i][j] = A[i][0] * M[0][j] + A[i][1] * M[1][j];
        for (int i = 0; i < 2; i++)
          for (int j = 0; j < 2; j++)
            M[i][j] = N[i][j];
        x.p = meet(y.p, z.p + M[0][0] * dp + M[0][1] * dw);
        x.w = meet(y.w, z.w + M[1][0] * dp + M[1][1] * dw);
      }
    }
    if (!done && !open) {
      if (upper) // the difference W2 - W
        done = ((z.w - I(0.5 * (c.w0 + c.w1))) + M[1][0] * dp + (M[1][1] - I(1)) * dw).b < 0;
      else
        done = x.w.b <= wmax;
    }
    if (!done && open && c.p1 - c.p0 < 0.03 && c.w1 - c.w0 < 0.03) {
      Pair y;
      y.p = I(c.p0, c.p1);
      y.w = I(c.w0, c.w1);
      done = upper ? fastest(y, b, 2) < c.w0 : fastest(y, b, 2) <= wmax;
    }
    if (done)
      continue;
    if (c.p1 - c.p0 < 1e-7 && c.w1 - c.w0 < 1e-7)
      return false;
    double mp = 0.5 * (c.p0 + c.p1), mw = 0.5 * (c.w0 + c.w1);
    if (c.p1 - c.p0 > c.w1 - c.w0) {
      st.push_back({c.p0, mp, c.w0, c.w1});
      st.push_back({mp, c.p1, c.w0, c.w1});
    } else {
      st.push_back({c.p0, c.p1, c.w0, mw});
      st.push_back({c.p0, c.p1, mw, c.w1});
    }
  }
  return true;
}

int main(int argc, char **argv) {
  double beta = atof(argv[1]), kappa = atof(argv[2]);
  int level = atoi(argv[3]), nmax = 40;
  // the parameters are the decimal numbers given on the command line, enclosed
  I b(dn(beta), up(beta)), ka(dn(kappa), up(kappa));
  KAPPA = ka;
  // V1 = max(2 kappa/beta, sqrt(2 (1 + beta) kappa/beta)), V2 = V1 + 3 (1 + beta) kappa/V1 (Theorem on Omega)
  I q1 = I(2) * ka / b, q2 = isqrt(I(2) * (I(1) + b) * ka / b);
  I V1(std::max(q1.a, q2.a), std::max(q1.b, q2.b)), V2 = V1 + I(3) * (I(1) + b) * ka / V1;
  double v2 = V2.b, wmax = argc > 4 ? atof(argv[4]) : 0;
  I cf = iacos(-b), cb = iacos(b);
  if (wmax > 0) {
    long nb = 0;
    if (!drift(wmax, v2, b, cf, nb)) {
      printf("the bound %.4f for the speeds is not proved (%ld boxes)\n", wmax, nb);
      return 1;
    }
    printf("speeds of recurrent motions at the departures <= %.4f: proved, %ld boxes (V2 = %.4f)\n", wmax, nb, v2);
    v2 = wmax;
  }
  struct Box {
    int i, j, l; // phi = 2 pi i/2^l, W = v2 j/2^l
  };
  std::vector<Box> stack;
  const int l0 = 6;
  for (int i = 0; i < (1 << l0); i++)
    for (int j = 0; j < (1 << l0); j++)
      stack.push_back({i, j, l0});
  FILE *f = argc > 5 ? fopen(argv[5], "w") : nullptr;
  double area = 0, meas = 0;
  long n = 0, left = 0;
  std::vector<double> byl(level + 1, 0.0);
  clock_t t0 = clock();
  while (!stack.empty()) {
    Box c = stack.back();
    stack.pop_back();
    n++;
    double s = 1.0 / (1 << c.l);
    I tp = I(2) * PI;
    Pair x;
    x.p = I((tp * I(c.i * s)).a, (tp * I((c.i + 1) * s)).b);
    x.w = I(dn(v2 * (c.j * s)), up(v2 * ((c.j + 1) * s)));
    if (c.j == 0)
      x.w.a = 0;
    double a = up(wid(x.p) * up(0.5 * up(up(x.w.b * x.w.b) - dn(x.w.a * x.w.a)))), tmax = up((x.w.b + 2) / b.a);
    byl[c.l] += a;
    if (excluded(x, b, cf, 1e9, nmax, tmax))
      continue;
    Pair y;
    y.p = -x.p;
    y.w = x.w;
    double dummy = 1e9;
    if (excluded(y, -b, cb, v2, nmax, dummy))
      continue;
    if (c.l == level) {
      left++;
      area = up(area + a);
      meas = up(meas + up(a * tmax));
      if (f)
        fprintf(f, "%d %d\n", c.i, c.j);
      continue;
    }
    for (int k = 0; k < 4; k++)
      stack.push_back({2 * c.i + (k & 1), 2 * c.j + (k >> 1), c.l + 1});
  }
  if (f)
    fclose(f);
  printf("beta = %.10g, kappa = %.10g, speeds up to %.6f, smallest boxes %.3e x %.3e\n", beta, kappa, v2,
         2 * M_PI / (1 << level), v2 / (1 << level));
  for (int l = l0; l <= level; l++)
    printf("  level %2d: area of the boxes that were examined %.6f\n", l, byl[l]);
  printf("Leb(S) <= %.6f, Leb(Omega) <= %.6f  (%ld boxes left of %ld, %.1f s)\n", up(area), up(up(meas) * up(1 / PI.a)),
         left, n, double(clock() - t0) / CLOCKS_PER_SEC);
  return 0;
}
