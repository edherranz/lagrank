/* Limit laws behind the asymptotic critical values and p-values of the lagrank package.
 *
 * Law for m common trends: tr{ A' S^{-1} A } with A = sum F_t e_t', S = sum F_t F_t', where
 * e_t are the N steps of an m-dimensional Gaussian random walk W and F_t is W at the left end
 * of step t, corrected for the deterministic terms (none; const: demeaned; trend: demeaned and
 * detrended). For m = 1 this is the square of the Dickey-Fuller t-ratio with known variance.
 *
 * Each path is drawn on a grid of N = 4000 steps and the statistic is also computed on the
 * grid of 1000 steps made of every fourth point of the same path, so that the effect of the
 * grid can be measured and removed (tools/make_tables.py).
 *
 * Build: gcc -O3 -march=native -o limit_tables limit_tables.c -lm
 * Usage: limit_tables <m> <reps> <seed>     JSON on stdout: quantiles on both grids
 *        (m = 1 gives none, const and trend; m >= 2 gives const only)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define MAXM 6
#define NFINE 4000
#define RATIO 4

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

/* Sums over one grid: W = level at the left end of the step, e = the step, t = 1, 2, ... */
typedef struct {
  int m, n;
  double ww[MAXM][MAXM], we[MAXM][MAXM], w0[MAXM], w1[MAXM], e0[MAXM], e1[MAXM];
} sums;

static void reset(sums *a, int m) {
  a->m = m; a->n = 0;
  for (int i = 0; i < m; i++) {
    a->w0[i] = a->w1[i] = a->e0[i] = a->e1[i] = 0;
    for (int j = 0; j < m; j++) a->ww[i][j] = a->we[i][j] = 0;
  }
}
static inline void add(sums *a, const double *w, const double *e) {
  int m = a->m; double t = (double)(++a->n);
  for (int i = 0; i < m; i++) {
    a->w0[i] += w[i]; a->w1[i] += t * w[i]; a->e0[i] += e[i]; a->e1[i] += t * e[i];
    for (int j = 0; j < m; j++) { a->ww[i][j] += w[i] * w[j]; a->we[i][j] += w[i] * e[j]; }
  }
}
/* det: 0 none, 1 const, 2 trend. Returns tr(A' S^{-1} A). */
static double stat(const sums *a, int det) {
  int m = a->m; double n = (double)a->n, S[MAXM][MAXM], A[MAXM][MAXM];
  for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) { S[i][j] = a->ww[i][j]; A[i][j] = a->we[i][j]; }
  if (det == 1) {
    for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) {
      S[i][j] -= a->w0[i] * a->w0[j] / n; A[i][j] -= a->w0[i] * a->e0[j] / n;
    }
  } else if (det == 2) {                           /* project on (1, t): G = D'D, 2 x 2 */
    double g00 = n, g01 = n * (n + 1) / 2, g11 = n * (n + 1) * (2 * n + 1) / 6, dt = g00 * g11 - g01 * g01;
    double i00 = g11 / dt, i01 = -g01 / dt, i11 = g00 / dt;
    for (int i = 0; i < m; i++) {
      double p0 = i00 * a->w0[i] + i01 * a->w1[i], p1 = i01 * a->w0[i] + i11 * a->w1[i];
      for (int j = 0; j < m; j++) {
        S[i][j] -= p0 * a->w0[j] + p1 * a->w1[j]; A[i][j] -= p0 * a->e0[j] + p1 * a->e1[j];
      }
    }
  }
  for (int i = 0; i < m; i++) {                    /* Cholesky S = L L' in place (lower) */
    for (int j = 0; j <= i; j++) {
      double v = S[i][j];
      for (int k = 0; k < j; k++) v -= S[i][k] * S[j][k];
      S[i][j] = (i == j) ? sqrt(v) : v / S[j][j];
    }
  }
  double tr = 0;                                   /* solve L Y = A, sum of squares of Y */
  for (int c = 0; c < m; c++) {
    double y[MAXM];
    for (int i = 0; i < m; i++) {
      double v = A[i][c];
      for (int k = 0; k < i; k++) v -= S[i][k] * y[k];
      y[i] = v / S[i][i]; tr += y[i] * y[i];
    }
  }
  return tr;
}

static int cmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: limit_tables <m> <reps> <seed>\n"); return 1; }
  int m = atoi(argv[1]), reps = atoi(argv[2]);
  if (m < 1 || m > MAXM || reps < 1000) { fprintf(stderr, "need 1 <= m <= 6 and reps >= 1000\n"); return 1; }
  seed_rng(strtoull(argv[3], 0, 10));
  int ndet = (m == 1) ? 3 : 1;
  static const char *NAMES[3] = {"none", "const", "trend"};
  int dets[3] = {0, 1, 2}; if (m > 1) dets[0] = 1;
  double *out[3][2];
  for (int d = 0; d < ndet; d++) for (int g = 0; g < 2; g++) out[d][g] = malloc(sizeof(double) * (size_t)reps);
  sums fine, coarse;
  for (int r = 0; r < reps; r++) {
    double w[MAXM] = {0}, wc[MAXM] = {0}, e[MAXM], ec[MAXM] = {0};
    reset(&fine, m); reset(&coarse, m);
    for (int t = 1; t <= NFINE; t++) {
      for (int i = 0; i < m; i++) { e[i] = gauss(); ec[i] += e[i]; }
      add(&fine, w, e);
      for (int i = 0; i < m; i++) w[i] += e[i];
      if (t % RATIO == 0) {
        add(&coarse, wc, ec);
        for (int i = 0; i < m; i++) { wc[i] = w[i]; ec[i] = 0; }
      }
    }
    for (int d = 0; d < ndet; d++) {             /* a coarse step has variance RATIO */
      out[d][0][r] = stat(&coarse, dets[d]) / RATIO; out[d][1][r] = stat(&fine, dets[d]);
    }
  }
  int np = 0; double probs[512];
  probs[np++] = 0.001;
  for (int i = 1; i <= 199; i++) probs[np++] = 0.005 * i;
  probs[np++] = 0.999;
  printf("{\"m\": %d, \"reps\": %d, \"steps\": [%d, %d], \"probs\": [", m, reps, NFINE / RATIO, NFINE);
  for (int i = 0; i < np; i++) printf("%s%.4f", i ? ", " : "", probs[i]);
  printf("], \"tables\": {");
  for (int d = 0; d < ndet; d++) for (int g = 0; g < 2; g++) {
    double *v = out[d][g];
    qsort(v, (size_t)reps, sizeof(double), cmp);
    printf("%s\"%s_%d@%d\": [", (d || g) ? ", " : "", NAMES[dets[d]], m, g ? NFINE : NFINE / RATIO);
    for (int i = 0; i < np; i++) {
      double h = probs[i] * (reps - 1); int lo = (int)floor(h), hi = lo + 1 < reps ? lo + 1 : lo;
      printf("%s%.5f", i ? ", " : "", v[lo] + (h - lo) * (v[hi] - v[lo]));
    }
    printf("]");
  }
  printf("}}\n");
  return 0;
}
