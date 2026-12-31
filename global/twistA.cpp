// The first Birkhoff coefficient of the asymmetric motion A vanishes exactly on one curve (interval arithmetic).
//
// A is described by beta and r = |rho|: phases psi + r at the right wall and pi + psi - r at the left wall, sin(psi) =
// pi beta/(2 cos r), crossing times pi - 2r and pi + 2r.  With the averaged action of the invariant curves near A,
//      b1 = -8 S P1^2/(B0^2 B1^2 sin^2 theta),   Shat = (1 + 2 cos theta) S,
// where S is an explicit expression in the derivatives of the generating function h of the reduced map (hder.inc).  In
// Shat the factors r that vanish at r = 0 are divided out.  The program proves on the closed domain {0 <= beta <=
// 0.6181, m(beta, r) >= 0, cos theta >= -1}, m the smallest speed:   0. m < 0 at r = 0.53;   1. Shat > 0 for r <= 0.05;
// 2. d Shat/dr < 0 or Shat < 0 on every box with r >= 0.05, so that Shat has a negative derivative at each of its zeros
// and hence at most one zero for each beta.  Near cos theta = -1 the number P1 can be very small; there the sign of
// Shat is found with the amplitude normalized at the other site. Build: python3 gen_hder.py; g++ -O2 -std=c++17
// -ffp-contract=off -o twistA twistA.cpp      Run: ./twistA
#include "ival.hpp"
#include "shat.hpp"
#include <ctime>
// upper bound of the smallest speed on the box; -1 if there is no motion A (sin(psi) > 1)
static double mupper(const I &beta, const I &r) {
  I t = beta * PIO2 / icos(r);
  if (t.a > 1)
    return -1;
  double tl = std::max(t.a, 0.0);
  I C = isqrt(I(std::max(0.0, dn(1 - up(tl * tl))), up(1 - dn(tl * tl))));
  double at = t.b < 1 ? iasin(I(t.b)).b : PIO2.b;
  I s1 = has0(r) ? I((isin(I(r.b)) / I(r.b)).a, 1) : isin(r) / r,
    a0 = beta.a > 0 ? iasin(beta) : I(0, iasin(I(beta.b)).b);
  I v = I(C.b) * I((s1 * PIO2 - isin(r)).b) - isqrt(I(1) - sq(beta)) + beta * (I(at) - a0);
  return v.b;
}
int main() {
  setbuf(stdout, 0);
  clock_t t0 = clock();
  auto sec = [&]() { return double(clock() - t0) / CLOCKS_PER_SEC; };
  I c;
  D v = shat(D(I(0.4)), D(I(0.36233756144743334), I(1)), false, c);
  printf("check at (0.4, 0.36233756...): Shat in [%.14g, %.14g], d Shat/dr in [%.10g, %.10g], cos theta in [%.10f, "
         "%.10f]\n",
         v.v.a, v.v.b, v.d.a, v.d.b, c.a, c.b);
  { // the domain ends before r = 0.53: m(beta, r) decreases in r, and m(beta, 0.53) < 0
    double most = -1e9;
    for (int i = 0; i < 2000; i++)
      most = std::max(most, mupper(I(dn(0.6181 * i / 2000), up(0.6181 * (i + 1) / 2000)), I(0.53)));
    printf("0. m(beta, 0.53) <= %.5f < 0 for 0 <= beta <= 0.6181: %d\n", most, most < 0);
  }
  struct B {
    double b0, b1, r0, r1;
  };
  for (int kind = 1; kind <= 2; kind++) {
    std::vector<B> st;
    double bm = 0.6181, R0 = 0.05, rm = 0.53;
    int nb = 62, nr = kind == 1 ? 25 : 48;
    double ra = kind == 1 ? 0 : R0, rb = kind == 1 ? R0 : rm;
    for (int i = 0; i < nb; i++)
      for (int j = 0; j < nr; j++)
        st.push_back({bm * i / nb, i == nb - 1 ? bm : bm * (i + 1) / nb, ra + (rb - ra) * j / nr,
                      j == nr - 1 ? rb : ra + (rb - ra) * (j + 1) / nr});
    long n = 0, out = 0, good_ = 0, neg = 0;
    double ext = 1e300, tiny = 1;
    bool ok = true;
    while (!st.empty() && ok) {
      B q = st.back();
      st.pop_back();
      n++;
      I b(q.b0, q.b1), r(q.r0, q.r1);
      bool done = false;
      try {
        if (mupper(b, r) < 0) {
          out++;
          continue;
        }
        D y = shat(D(b), D(r, I(1)), kind == 1 && q.r1 <= 0.0020001, c);
        if (c.b < -1) {
          out++;
          continue;
        }
        if (kind == 1 && y.v.a > 0) {
          done = true;
          ext = std::min(ext, y.v.a);
        }
        if (kind == 2 && y.d.b < 0) {
          done = true;
          ext = std::min(ext, -y.d.b);
        } else if (kind == 2 && y.v.b < 0) {
          done = true;
          neg++;
        }
      } catch (Bad &) {
      } catch (Outside &) {
        out++;
        continue;
      }
      if (!done && kind == 2) {
        SWAP = true;
        try {
          D y = shat(D(b), D(r, I(1)), false, c);
          if (y.v.b < 0) {
            done = true;
            neg++;
          }
        } catch (Bad &) {
        } catch (Outside &) {
        }
        SWAP = false;
      }
      if (done) {
        good_++;
        tiny = std::min(tiny, q.b1 - q.b0);
        continue;
      }
      double w1 = q.b1 - q.b0, w2 = q.r1 - q.r0;
      if (w1 < 1e-8 && w2 < 1e-8) {
        ok = false;
        printf("  not decided near %.9f %.9f\n", q.b0, q.r0);
        break;
      }
      if (w1 > w2) {
        double m = (q.b0 + q.b1) / 2;
        st.push_back({q.b0, m, q.r0, q.r1});
        st.push_back({m, q.b1, q.r0, q.r1});
      } else {
        double m = (q.r0 + q.r1) / 2;
        st.push_back({q.b0, q.b1, q.r0, m});
        st.push_back({q.b0, q.b1, m, q.r1});
      }
      if (n % 2000000 == 0)
        printf("  ... %ld boxes, %ld waiting, at %.6f %.6f, %.0f s\n", n, (long)st.size(), q.b0, q.r0, sec());
    }
    if (kind == 1)
      printf("1. Shat >= %.4f for 0 <= r <= 0.05: %d (%ld boxes, %ld decided, %ld outside the domain, %.0f s)\n", ext,
             ok, n, good_, out, sec());
    else
      printf("2. d Shat/dr <= -%.4f or Shat < 0 on every box for r >= 0.05 in the domain: %d (%ld boxes, %ld decided, "
             "%ld of them by Shat < 0, %ld outside the domain, smallest width %.1e, %.0f s)\n",
             ext, ok, n, good_, neg, out, tiny, sec());
  }
}
