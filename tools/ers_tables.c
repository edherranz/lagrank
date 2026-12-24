/* Null laws of the ERS and Dickey-Fuller statistics for Gaussian random walks (no lagged differences).
 *
 * For each series length L and each replication, a random walk x_1..x_L with N(0,1) increments
 * is drawn and seven statistics are computed with the definitions of the lagrank package:
 *   tau_none, tau_const, tau_trend : Dickey-Fuller t-ratios (dx_t on x_{t-1} and the deterministic terms)
 *   dfgls_const, dfgls_trend       : DF-GLS t-ratios after local-to-unity GLS detrending
 *   ptest_const, ptest_trend       : ERS point-optimal statistics [S(a) - a S(1)] / s2
 * Output: quantiles as JSON on stdout.   Build: gcc -O3 -march=native -o ers_tables ers_tables.c -lm
 * Usage:  ers_tables <reps> <seed>            quantile tables
 *         ers_tables dump <L> <paths> <seed>  paths and their statistics as CSV (for checking)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t s[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t next_u64(void) {            /* xoshiro256** */
  uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
  s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
  return r;
}
static void seed_rng(uint64_t x) {                 /* splitmix64 */
  for (int i = 0; i < 4; i++) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    s[i] = z ^ (z >> 31);
  }
}
static inline double unif(void) { return ((double)(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static int have_spare = 0; static double spare;
static inline double gauss(void) {                 /* Marsaglia polar method */
  if (have_spare) { have_spare = 0; return spare; }
  double u, v, q;
  do { u = 2 * unif() - 1; v = 2 * unif() - 1; q = u * u + v * v; } while (q >= 1 || q == 0);
  q = sqrt(-2 * log(q) / q); spare = v * q; have_spare = 1; return u * q;
}

/* OLS with c <= 3 regressors: returns coefficients, residual sum of squares, [0][0] of (X'X)^{-1}. */
static void ols(int m, int c, const double *X, const double *y, double *b, double *ssr, double *v00) {
  double A[3][4] = {{0}}, I[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int t = 0; t < m; t++)
    for (int i = 0; i < c; i++) {
      for (int j = 0; j < c; j++) A[i][j] += X[t * 3 + i] * X[t * 3 + j];
      A[i][3] += X[t * 3 + i] * y[t];
    }
  for (int i = 0; i < c; i++) {                    /* Gauss-Jordan with partial pivoting */
    int piv = i;
    for (int r = i + 1; r < c; r++) if (fabs(A[r][i]) > fabs(A[piv][i])) piv = r;
    for (int j = 0; j < 4; j++) { double tmp = A[i][j]; A[i][j] = A[piv][j]; A[piv][j] = tmp; }
    for (int j = 0; j < 3; j++) { double tmp = I[i][j]; I[i][j] = I[piv][j]; I[piv][j] = tmp; }
    double d = A[i][i];
    for (int j = 0; j < 4; j++) A[i][j] /= d;
    for (int j = 0; j < 3; j++) I[i][j] /= d;
    for (int r = 0; r < c; r++) if (r != i) {
      double f = A[r][i];
      for (int j = 0; j < 4; j++) A[r][j] -= f * A[i][j];
      for (int j = 0; j < 3; j++) I[r][j] -= f * I[i][j];
    }
  }
  for (int i = 0; i < c; i++) b[i] = A[i][3];
  double e2 = 0;
  for (int t = 0; t < m; t++) {
    double e = y[t];
    for (int i = 0; i < c; i++) e -= b[i] * X[t * 3 + i];
    e2 += e * e;
  }
  *ssr = e2; *v00 = I[0][0];
}

#define NSTAT 7
static const char *NAMES[NSTAT] = {"tau_none", "tau_const", "tau_trend", "dfgls_const", "dfgls_trend", "ptest_const", "ptest_trend"};

static void stats(int L, const double *x, double *X, double *y, double *xd, double *out) {
  int m = L - 1;
  double b[3], ssr, v00, s2[3];
  for (int t = 0; t < m; t++) { y[t] = x[t + 1] - x[t]; X[t * 3] = x[t]; X[t * 3 + 1] = 1.0; X[t * 3 + 2] = t + 1.0; }
  for (int c = 1; c <= 3; c++) {                   /* Dickey-Fuller: none, const, trend */
    ols(m, c, X, y, b, &ssr, &v00);
    s2[c - 1] = ssr / (m - c);
    out[c - 1] = b[0] / sqrt(s2[c - 1] * v00);
  }
  for (int d = 0; d < 2; d++) {                    /* d = 0: constant; d = 1: constant and trend */
    double a = 1.0 + (d == 0 ? -7.0 : -13.5) / L, g[3], sa, s1 = 0, mean = 0, dummy;
    X[0] = 1.0; X[1] = 1.0; y[0] = x[0];
    for (int t = 1; t < L; t++) { X[t * 3] = 1.0 - a; X[t * 3 + 1] = (t + 1.0) - a * t; y[t] = x[t] - a * x[t - 1]; }
    ols(L, d + 1, X, y, g, &sa, &dummy);
    if (d == 1) { for (int t = 1; t < L; t++) mean += x[t] - x[t - 1]; mean /= m; }
    for (int t = 1; t < L; t++) { double e = x[t] - x[t - 1] - mean; s1 += e * e; }
    for (int t = 0; t < L; t++) xd[t] = x[t] - g[0] - (d == 1 ? g[1] * (t + 1.0) : 0.0);
    double num = 0, den = 0, e2 = 0;
    for (int t = 1; t < L; t++) { num += xd[t - 1] * (xd[t] - xd[t - 1]); den += xd[t - 1] * xd[t - 1]; }
    double bb = num / den;
    for (int t = 1; t < L; t++) { double e = xd[t] - xd[t - 1] - bb * xd[t - 1]; e2 += e * e; }
    out[3 + d] = bb / sqrt(e2 / (m - 1) / den);
    out[5 + d] = (sa - a * s1) / s2[1 + d];
  }
}

static int cmp(const void *p, const void *q) { double a = *(const double *)p, b = *(const double *)q; return (a > b) - (a < b); }

static const double PROBS[] = {0.001, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.075, 0.1, 0.125,
  0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.875, 0.9, 0.925, 0.94, 0.95, 0.96, 0.97, 0.975, 0.98,
  0.985, 0.99, 0.995, 0.9975, 0.999};
static const int SIZES[] = {50, 100, 200, 500, 2000};
#define NP ((int)(sizeof PROBS / sizeof PROBS[0]))
#define NS ((int)(sizeof SIZES / sizeof SIZES[0]))

int main(int argc, char **argv) {
  int maxL = 2000;
  double *x = malloc(sizeof(double) * maxL), *X = malloc(sizeof(double) * 3 * maxL),
         *y = malloc(sizeof(double) * maxL), *xd = malloc(sizeof(double) * maxL), out[NSTAT];
  if (argc >= 5 && !strcmp(argv[1], "dump")) {
    int L = atoi(argv[2]), paths = atoi(argv[3]);
    seed_rng(strtoull(argv[4], 0, 10));
    printf("path,kind,index,value\n");
    for (int r = 0; r < paths; r++) {
      double c = 0;
      for (int t = 0; t < L; t++) { c += gauss(); x[t] = c; printf("%d,x,%d,%.17g\n", r, t, c); }
      stats(L, x, X, y, xd, out);
      for (int j = 0; j < NSTAT; j++) printf("%d,%s,0,%.17g\n", r, NAMES[j], out[j]);
    }
    return 0;
  }
  if (argc < 3) { fprintf(stderr, "usage: ers_tables <reps> <seed> | ers_tables dump <L> <paths> <seed>\n"); return 1; }
  int reps = atoi(argv[1]);
  uint64_t seed = strtoull(argv[2], 0, 10);
  double *store = malloc(sizeof(double) * NSTAT * (size_t)reps);
  printf("{\"reps\": %d, \"seed\": %llu, \"probs\": [", reps, (unsigned long long)seed);
  for (int i = 0; i < NP; i++) printf("%s%.4f", i ? ", " : "", PROBS[i]);
  printf("], \"sizes\": [");
  for (int i = 0; i < NS; i++) printf("%s%d", i ? ", " : "", SIZES[i]);
  printf("], \"tables\": {");
  seed_rng(seed);
  for (int k = 0; k < NS; k++) {
    int L = SIZES[k];
    for (int r = 0; r < reps; r++) {
      double c = 0;
      for (int t = 0; t < L; t++) { c += gauss(); x[t] = c; }
      stats(L, x, X, y, xd, out);
      for (int j = 0; j < NSTAT; j++) store[(size_t)j * reps + r] = out[j];
    }
    for (int j = 0; j < NSTAT; j++) {
      double *v = store + (size_t)j * reps;
      qsort(v, reps, sizeof(double), cmp);
      printf("%s\"%s@%d\": [", (k || j) ? ", " : "", NAMES[j], L);
      for (int i = 0; i < NP; i++) {                /* linear interpolation of order statistics */
        double h = (reps - 1) * PROBS[i]; int lo = (int)floor(h); int hi = lo + 1 < reps ? lo + 1 : lo;
        printf("%s%.4f", i ? ", " : "", v[lo] + (h - lo) * (v[hi] - v[lo]));
      }
      printf("]");
    }
  }
  printf("}}\n");
  return 0;
}
