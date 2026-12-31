/* Life time of the motions near S1 when the speed after every impact is multiplied by 1 + sigma xi, xi standard normal
   and independent: number of flights until the first velocity zero, for M realizations started at S1.
   usage: noise beta kappa sigma M nmax seed ;  compile: gcc -O3 -march=native -o noise noise.c -lm */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static double b, k;
static uint64_t s[2];
static inline uint64_t rotl(uint64_t x, int q) { return (x << q) | (x >> (64 - q)); }
static inline uint64_t next(void) {
  uint64_t a = s[0], c = s[1], r = a + c;
  c ^= a;
  s[0] = rotl(a, 24) ^ c ^ (c << 16);
  s[1] = rotl(c, 37);
  return r;
}
static double uni(void) { return ((next() >> 11) + 0.5) * 0x1.0p-53; }
static double gauss(void) {
  static int h = 0;
  static double g;
  if (h) {
    h = 0;
    return g;
  }
  double r = sqrt(-2 * log(uni())), a = 2 * M_PI * uni();
  g = r * sin(a);
  h = 1;
  return r * cos(a);
}
static double flight(double ph, double W, double *W1) {
  double th = 0, sp = sin(ph), cp = cos(ph);
  for (int it = 0; it < 100000; it++) {
    double sa = sin(ph + th), ca = cos(ph + th), u = W - (sa - sp) - b * th, up = -ca - b;
    double d = k - (W * th + (ca - cp) + th * sp - b * th * th / 2);
    if (u <= 0)
      return -1;
    if (d < 0)
      d = 0;
    double q = sqrt(up * up + 2 * u), hu = up >= 0 ? up + q : 2 * u / (q - up),
           hd = 2 * d / (sqrt(u * u + 2 * (1 + b) * d) + u), st = hu < hd ? hu : hd;
    if (st < 1e-15 * (th > 1 ? th : 1) || (hd <= hu && st < 1e-13)) {
      if (hd <= hu) {
        th += (k - (W * th + (ca - cp) + th * sp - b * th * th / 2)) / u;
        *W1 = W - (sin(ph + th) - sp) - b * th;
        return th;
      }
      return -1;
    }
    th += st;
  }
  return -1;
}
static int cmp(const void *a, const void *c) {
  double x = *(double *)a, y = *(double *)c;
  return (x > y) - (x < y);
}
int main(int argc, char **argv) {
  b = atof(argv[1]);
  k = atof(argv[2]);
  double sig = atof(argv[3]);
  int M = atoi(argv[4]);
  long N = atol(argv[5]);
  s[0] = 0x9E3779B97F4A7C15ull * (uint64_t)atoi(argv[6]);
  s[1] = 0xD1B54A32D192ED03ull;
  for (int i = 0; i < 20; i++)
    next();
  double ps = asin(M_PI * b / 2), W0 = (k + 2 * cos(ps)) / M_PI, *T = malloc(M * sizeof(double)), m = 0;
  int lost = 0;
  for (int i = 0; i < M; i++) {
    double ph = ps, W = W0, W1;
    long n = 0;
    for (; n < N; n++) {
      double th = flight(ph, W, &W1);
      if (th < 0)
        break;
      ph += th - M_PI;
      W = W1 * (1 + sig * gauss());
      if (W <= 0)
        break;
    }
    T[i] = n;
    m += n;
    if (n < N)
      lost++;
  }
  qsort(T, M, sizeof(double), cmp);
  printf("beta %g kappa %g sigma %g: %d realizations, %d lost before %ld flights; mean life %.1f flights, median %.1f, "
         "5%% %.1f, 95%% %.1f; mean x sigma^2 = %.4f, median x sigma^2 = %.4f\n",
         b, k, sig, M, lost, N, m / M, T[M / 2], T[M / 20], T[M - M / 20 - 1], m / M * sig * sig, T[M / 2] * sig * sig);
  return 0;
}
