// Exact Tanimoto top-k / threshold search over 2048-bit fingerprints in a popcount-sorted arena.
// x86 port of ../tani.c: identical search logic, plus an AVX2 kernel section (Broadwell: no byte/vector popcount).
// Each kernel is chosen at compile time: 1 = AVX2 vpshufb nibble-LUT popcount, 0 = scalar popcnt on u64 words.
//   FULL_KERN  256 B AND-popcount (bb and the exact stage of v2)
//   S1_KERN    v2 stage 1 (16 B / 32 B XOR-popcount, 16 rows per step)
//   S2_KERN    64 B XOR-popcount (v2 stage 2, v1 coarse plane)
//
// Arena: rows sorted by (popcount, id); off[p]..off[p+1] are the rows with popcount p.
//   full   N x 32 u64 (256 B), 64-byte aligned
//   coarse N x 8 u64 (64 B): bit s = XOR of the row's bits in slot s of a 2048 -> 512 partition
// Scores are exact rationals I/U (U = |A|+|B|-I, T(empty,empty) = 0). Order: T desc, id asc.
//
// Engines (same bin order, slicing, threading and heap; only the per-row work differs):
//   tk_bitbound  chemfp-style BitBound: bins best-first by min(a,b)/max(a,b), full AND-popcount per row
//   tk_cert      + coarse plane: D_lo = popcount(Fq ^ Fr) <= |A^B|; row read in full only if D_lo <= Dmax(bin,T)
//                + exact-leader seeding on the first seed_rows rows of the bin order
//                + progressive k-th threshold shared across threads
//                + per-bin fallback to the plain kernel when the last measured survivor rate is high
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif
#ifndef FULL_KERN
#define FULL_KERN 1
#endif
#ifndef S1_KERN
#define S1_KERN 1
#endif
#ifndef S2_KERN
#define S2_KERN 1
#endif
// FB_PF: prefetch distance (rows) of the v2 per-bin fallback to the plain kernel; 0 as in ../tani.c (verdict build).
// Post-hoc diagnostic builds use the bb distance (see SUMMARY.md, x86 section).
#ifndef FB_PF
#define FB_PF 0
#endif

#define W 32
#define CW 8
#define MAXP 2048
#define MAXT 64

typedef struct { uint32_t id; uint16_t I, U; } hit_t;

static inline void norm(uint32_t *I, uint32_t *U) { if (*U == 0) { *I = 0; *U = 1; } }

static inline int better(hit_t a, hit_t b) {
    uint32_t ia = a.I, ua = a.U, ib = b.I, ub = b.U;
    norm(&ia, &ua); norm(&ib, &ub);
    uint64_t l = (uint64_t)ia * ub, r = (uint64_t)ib * ua;
    if (l != r) return l > r;
    return a.id < b.id;
}

// smallest I with I/(S-I) >= ti/tu
static inline uint32_t imin_for(uint32_t ti, uint32_t tu, uint32_t S) {
    if (ti == 0) return 0;
    uint64_t num = (uint64_t)ti * S, den = (uint64_t)ti + tu;
    return (uint32_t)((num + den - 1) / den);
}

// ---------------------------------------------------------------- kernels
#if defined(__aarch64__)
typedef struct { uint8x16_t v[16]; } qfull_t;
typedef struct { uint8x16_t v[4]; } qcoarse_t;
static inline void qload(qfull_t *q, const uint64_t *p) { for (int j = 0; j < 16; j++) q->v[j] = vld1q_u8((const uint8_t *)p + 16 * j); }
static inline void qcload(qcoarse_t *q, const uint64_t *p) { for (int j = 0; j < 4; j++) q->v[j] = vld1q_u8((const uint8_t *)p + 16 * j); }
static inline uint32_t and_pc(const qfull_t *q, const uint64_t *r) {
    const uint8_t *p = (const uint8_t *)r;
    uint8x16_t a0 = vcntq_u8(vandq_u8(q->v[0], vld1q_u8(p)));
    uint8x16_t a1 = vcntq_u8(vandq_u8(q->v[1], vld1q_u8(p + 16)));
    uint8x16_t a2 = vcntq_u8(vandq_u8(q->v[2], vld1q_u8(p + 32)));
    uint8x16_t a3 = vcntq_u8(vandq_u8(q->v[3], vld1q_u8(p + 48)));
    for (int j = 4; j < 16; j += 4) {
        a0 = vaddq_u8(a0, vcntq_u8(vandq_u8(q->v[j], vld1q_u8(p + 16 * j))));
        a1 = vaddq_u8(a1, vcntq_u8(vandq_u8(q->v[j + 1], vld1q_u8(p + 16 * j + 16))));
        a2 = vaddq_u8(a2, vcntq_u8(vandq_u8(q->v[j + 2], vld1q_u8(p + 16 * j + 32))));
        a3 = vaddq_u8(a3, vcntq_u8(vandq_u8(q->v[j + 3], vld1q_u8(p + 16 * j + 48))));
    }
    return vaddlvq_u8(vaddq_u8(vaddq_u8(a0, a1), vaddq_u8(a2, a3)));
}
static inline uint32_t xor_pc(const qcoarse_t *q, const uint64_t *r) {
    const uint8_t *p = (const uint8_t *)r;
    uint8x16_t a0 = vcntq_u8(veorq_u8(q->v[0], vld1q_u8(p)));
    uint8x16_t a1 = vcntq_u8(veorq_u8(q->v[1], vld1q_u8(p + 16)));
    a0 = vaddq_u8(a0, vcntq_u8(veorq_u8(q->v[2], vld1q_u8(p + 32))));
    a1 = vaddq_u8(a1, vcntq_u8(veorq_u8(q->v[3], vld1q_u8(p + 48))));
    return vaddlvq_u8(vaddq_u8(a0, a1));
}
#define PF(p) __builtin_prefetch((p), 0, 0)
#elif defined(__AVX2__)
// per-byte popcount of a 32 B vector
static inline __m256i pc_lut8(__m256i v) {
    const __m256i lut = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i m = _mm256_set1_epi8(0x0f);
    return _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(v, m)),
                           _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v, 4), m)));
}
static inline uint32_t hsum64x4(__m256i s) {
    __m128i x = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    return (uint32_t)(_mm_cvtsi128_si64(x) + _mm_extract_epi64(x, 1));
}
typedef struct { __m256i v[8]; uint64_t w[W]; } qfull_t;
typedef struct { __m256i v[2]; uint64_t w[CW]; } qcoarse_t;
static inline void qload(qfull_t *q, const uint64_t *p) { for (int j = 0; j < 8; j++) q->v[j] = _mm256_loadu_si256((const __m256i *)p + j); memcpy(q->w, p, sizeof q->w); }
static inline void qcload(qcoarse_t *q, const uint64_t *p) { for (int j = 0; j < 2; j++) q->v[j] = _mm256_loadu_si256((const __m256i *)p + j); memcpy(q->w, p, sizeof q->w); }
#if FULL_KERN
static inline uint32_t and_pc(const qfull_t *q, const uint64_t *r) {
    const __m256i *p = (const __m256i *)r;   // rows are 256 B in a 4 KiB-aligned arena
    __m256i a0 = pc_lut8(_mm256_and_si256(q->v[0], _mm256_load_si256(p)));
    __m256i a1 = pc_lut8(_mm256_and_si256(q->v[1], _mm256_load_si256(p + 1)));
    for (int j = 2; j < 8; j += 2) {   // <= 4 * 8 per byte per accumulator
        a0 = _mm256_add_epi8(a0, pc_lut8(_mm256_and_si256(q->v[j], _mm256_load_si256(p + j))));
        a1 = _mm256_add_epi8(a1, pc_lut8(_mm256_and_si256(q->v[j + 1], _mm256_load_si256(p + j + 1))));
    }
    return hsum64x4(_mm256_sad_epu8(_mm256_add_epi8(a0, a1), _mm256_setzero_si256()));
}
#else
static inline uint32_t and_pc(const qfull_t *q, const uint64_t *r) {
    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int j = 0; j < W; j += 4) {
        s0 += _mm_popcnt_u64(q->w[j] & r[j]); s1 += _mm_popcnt_u64(q->w[j + 1] & r[j + 1]);
        s2 += _mm_popcnt_u64(q->w[j + 2] & r[j + 2]); s3 += _mm_popcnt_u64(q->w[j + 3] & r[j + 3]);
    }
    return (uint32_t)(s0 + s1 + s2 + s3);
}
#endif
#if S2_KERN
static inline uint32_t xor_pc(const qcoarse_t *q, const uint64_t *r) {
    const __m256i *p = (const __m256i *)r;
    __m256i c = _mm256_add_epi8(pc_lut8(_mm256_xor_si256(q->v[0], _mm256_loadu_si256(p))),
                                pc_lut8(_mm256_xor_si256(q->v[1], _mm256_loadu_si256(p + 1))));
    return hsum64x4(_mm256_sad_epu8(c, _mm256_setzero_si256()));
}
#else
static inline uint32_t xor_pc(const qcoarse_t *q, const uint64_t *r) {
    uint64_t s0 = 0, s1 = 0;
    for (int j = 0; j < CW; j += 2) { s0 += _mm_popcnt_u64(q->w[j] ^ r[j]); s1 += _mm_popcnt_u64(q->w[j + 1] ^ r[j + 1]); }
    return (uint32_t)(s0 + s1);
}
#endif
// PF_LOC: __builtin_prefetch locality, 0 = prefetchnta (as on ARM), 1 = t2, 2 = t1, 3 = t0 (fastest on the tested x86-64 hosts)
#ifndef PF_LOC
#define PF_LOC 3
#endif
#define PF(p) __builtin_prefetch((p), 0, PF_LOC)
#else
typedef struct { uint64_t v[W]; } qfull_t;
typedef struct { uint64_t v[CW]; } qcoarse_t;
static inline void qload(qfull_t *q, const uint64_t *p) { memcpy(q->v, p, sizeof q->v); }
static inline void qcload(qcoarse_t *q, const uint64_t *p) { memcpy(q->v, p, sizeof q->v); }
static inline uint32_t and_pc(const qfull_t *q, const uint64_t *r) {
    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int j = 0; j < W; j += 4) {
        s0 += __builtin_popcountll(q->v[j] & r[j]); s1 += __builtin_popcountll(q->v[j + 1] & r[j + 1]);
        s2 += __builtin_popcountll(q->v[j + 2] & r[j + 2]); s3 += __builtin_popcountll(q->v[j + 3] & r[j + 3]);
    }
    return s0 + s1 + s2 + s3;
}
static inline uint32_t xor_pc(const qcoarse_t *q, const uint64_t *r) {
    uint32_t s = 0;
    for (int j = 0; j < CW; j++) s += __builtin_popcountll(q->v[j] ^ r[j]);
    return s;
}
#define PF(p) __builtin_prefetch((p), 0, 0)
#endif

static uint32_t popcnt_full(const uint64_t *q) { uint32_t s = 0; for (int j = 0; j < W; j++) s += __builtin_popcountll(q[j]); return s; }

// ---------------------------------------------------------------- shared threshold
static inline uint64_t pack(uint32_t i, uint32_t u) { return ((uint64_t)i << 32) | u; }
static inline int t_gt(uint32_t i1, uint32_t u1, uint32_t i2, uint32_t u2) { return (uint64_t)i1 * u2 > (uint64_t)i2 * u1; }
static void gthr_raise(uint64_t *g, uint32_t i, uint32_t u) {
    uint64_t cur = __atomic_load_n(g, __ATOMIC_RELAXED);
    for (;;) {
        if (!t_gt(i, u, (uint32_t)(cur >> 32), (uint32_t)cur)) return;
        if (__atomic_compare_exchange_n(g, &cur, pack(i, u), 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) return;
    }
}

// ---------------------------------------------------------------- heap (root = worst kept hit)
typedef struct {
    hit_t *h; int n, k;
    uint32_t ti, tu;      // pruning threshold (max of local k-th and shared)
    uint64_t *g;
} topk_t;

static void heap_push(topk_t *t, hit_t x) {
    if (t->n < t->k) {
        int i = t->n++;
        t->h[i] = x;
        while (i > 0) { int p = (i - 1) / 2; if (better(t->h[p], t->h[i])) { hit_t tmp = t->h[p]; t->h[p] = t->h[i]; t->h[i] = tmp; i = p; } else break; }
    } else {
        if (!better(x, t->h[0])) return;
        t->h[0] = x;
        int i = 0;
        for (;;) {
            int l = 2 * i + 1, r = l + 1, w = i;
            if (l < t->n && better(t->h[w], t->h[l])) w = l;
            if (r < t->n && better(t->h[w], t->h[r])) w = r;
            if (w == i) break;
            hit_t tmp = t->h[w]; t->h[w] = t->h[i]; t->h[i] = tmp; i = w;
        }
    }
    if (t->n == t->k) {
        uint32_t i = t->h[0].I, u = t->h[0].U; norm(&i, &u);
        if (t_gt(i, u, t->ti, t->tu)) { t->ti = i; t->tu = u; gthr_raise(t->g, i, u); }
    }
}
static inline void thr_sync(topk_t *t) {
    uint64_t g = __atomic_load_n(t->g, __ATOMIC_RELAXED);
    uint32_t gi = (uint32_t)(g >> 32), gu = (uint32_t)g;
    if (t_gt(gi, gu, t->ti, t->tu)) { t->ti = gi; t->tu = gu; }
}

// ---------------------------------------------------------------- bin order
// best-first by max possible T = min(a,b)/max(a,b); returns number of non-empty bins
static int bin_order(const int32_t *off, uint32_t a, int32_t *ord) {
    int n = 0;
    int lo = (int)a, hi = (int)a + 1;
    while (lo >= 0 || hi <= MAXP) {
        int take;
        if (lo < 0) take = hi;
        else if (hi > MAXP) take = lo;
        else take = ((uint64_t)lo * hi >= (uint64_t)a * a) ? lo : hi;  // lo/a >= a/hi
        if (take == lo) lo--; else hi++;
        if (off[take + 1] > off[take]) ord[n++] = take;
    }
    return n;
}

typedef struct { int64_t coarse_rows, full_rows, bins, fallback_bins; } stats_t;

static inline void slice(int64_t s, int64_t e, int t, int P, int64_t *lo, int64_t *hi) {
    int64_t len = e - s; *lo = s + len * t / P; *hi = s + len * (t + 1) / P;
}

// plain kernel over rows [lo,hi) of one bin
static void scan_plain(topk_t *t, const qfull_t *q, const uint64_t *full, const uint32_t *ids,
                       int64_t lo, int64_t hi, uint32_t S, int pf) {
    uint32_t imin = imin_for(t->ti, t->tu, S);
    int64_t r = lo;
    for (; r + 4 <= hi; r += 4) {
        if (pf) { PF(full + (r + pf) * W); PF(full + (r + pf) * W + 8); PF(full + (r + pf) * W + 16); PF(full + (r + pf) * W + 24);
                  PF(full + (r + pf + 1) * W); PF(full + (r + pf + 1) * W + 8); PF(full + (r + pf + 1) * W + 16); PF(full + (r + pf + 1) * W + 24);
                  PF(full + (r + pf + 2) * W); PF(full + (r + pf + 2) * W + 8); PF(full + (r + pf + 2) * W + 16); PF(full + (r + pf + 2) * W + 24);
                  PF(full + (r + pf + 3) * W); PF(full + (r + pf + 3) * W + 8); PF(full + (r + pf + 3) * W + 16); PF(full + (r + pf + 3) * W + 24); }
        uint32_t I0 = and_pc(q, full + r * W), I1 = and_pc(q, full + (r + 1) * W);
        uint32_t I2 = and_pc(q, full + (r + 2) * W), I3 = and_pc(q, full + (r + 3) * W);
        if ((I0 >= imin) | (I1 >= imin) | (I2 >= imin) | (I3 >= imin)) {
            uint32_t Is[4] = {I0, I1, I2, I3};
            for (int j = 0; j < 4; j++) if (Is[j] >= imin) {
                hit_t x = {ids[r + j], (uint16_t)Is[j], (uint16_t)(S - Is[j])};
                heap_push(t, x); imin = imin_for(t->ti, t->tu, S);
            }
        }
        if (((r - lo) & 4095) == 0) { thr_sync(t); imin = imin_for(t->ti, t->tu, S); }
    }
    for (; r < hi; r++) {
        uint32_t I = and_pc(q, full + r * W);
        if (I >= imin) { hit_t x = {ids[r], (uint16_t)I, (uint16_t)(S - I)}; heap_push(t, x); imin = imin_for(t->ti, t->tu, S); }
    }
}

#define BLK 64
// coarse-screened kernel over rows [lo,hi) of one bin; returns full rows read
static int64_t scan_cert(topk_t *t, const qfull_t *q, const qcoarse_t *qc, const uint64_t *full,
                         const uint64_t *coarse, const uint32_t *ids, int64_t lo, int64_t hi, uint32_t S,
                         const uint32_t *skip, int nskip) {
    uint32_t imin = imin_for(t->ti, t->tu, S);
    int32_t dmax = (int32_t)S - 2 * (int32_t)imin;
    int64_t sv[2][BLK]; uint16_t sd[2][BLK]; int ns[2] = {0, 0}; int cur = 0;
    int64_t nfull = 0;
    for (int64_t b = lo; b < hi + BLK; b += BLK) {
        // stage 1 for block b into buffer cur
        ns[cur] = 0;
        if (b < hi) {
            int64_t e = b + BLK < hi ? b + BLK : hi;
            for (int64_t r = b; r < e; r++) {
                uint32_t d = xor_pc(qc, coarse + r * CW);
                if ((int32_t)d <= dmax) {
                    const uint64_t *p = full + r * W; PF(p); PF(p + 8); PF(p + 16); PF(p + 24);
                    sv[cur][ns[cur]] = r; sd[cur][ns[cur]] = (uint16_t)d; ns[cur]++;
                }
            }
        }
        // stage 2 for previous block
        int pv = cur ^ 1;
        for (int j = 0; j < ns[pv]; j++) {
            if ((int32_t)sd[pv][j] > dmax) continue;
            int64_t r = sv[pv][j];
            if (nskip) { int sk = 0; for (int s = 0; s < nskip; s++) if (skip[s] == (uint32_t)r) { sk = 1; break; } if (sk) continue; }
            uint32_t I = and_pc(q, full + r * W); nfull++;
            if (I >= imin) {
                hit_t x = {ids[r], (uint16_t)I, (uint16_t)(S - I)};
                heap_push(t, x); imin = imin_for(t->ti, t->tu, S); dmax = (int32_t)S - 2 * (int32_t)imin;
            }
        }
        if ((((b - lo) / BLK) & 63) == 0) { thr_sync(t); imin = imin_for(t->ti, t->tu, S); dmax = (int32_t)S - 2 * (int32_t)imin; }
        cur ^= 1;
    }
    return nfull;
}

// indices of the m buffered rows with the largest ub = I_ub/(S-I_ub), I_ub = (S-D)/2
static int select_seeds(const uint16_t *dd, const uint16_t *ss, int64_t n, int m, uint32_t *si) {
    int ms = 0, w = 0; uint32_t wi = 0, wu = 1;
    for (int64_t j = 0; j < n; j++) {
        uint32_t iu = (ss[j] - dd[j]) / 2, uu = ss[j] - iu; norm(&iu, &uu);
        if (ms < m) { si[ms++] = (uint32_t)j; }
        else if (t_gt(iu, uu, wi, wu)) si[w] = (uint32_t)j;
        else continue;
        if (ms == m) {
            w = 0; wi = (ss[si[0]] - dd[si[0]]) / 2; wu = ss[si[0]] - wi; norm(&wi, &wu);
            for (int z = 1; z < ms; z++) { uint32_t zi = (ss[si[z]] - dd[si[z]]) / 2, zu = ss[si[z]] - zi; norm(&zi, &zu); if (t_gt(wi, wu, zi, zu)) { w = z; wi = zi; wu = zu; } }
        }
    }
    return ms;
}

static int merge_out(hit_t *all, int n, int k, uint32_t *out_id, uint16_t *out_I, uint16_t *out_U) {
    // insertion-free: simple sort (n <= MAXT*k)
    for (int i = 1; i < n; i++) { hit_t x = all[i]; int j = i - 1; while (j >= 0 && better(x, all[j])) { all[j + 1] = all[j]; j--; } all[j + 1] = x; }
    int m = n < k ? n : k;
    for (int i = 0; i < m; i++) { out_id[i] = all[i].id; out_I[i] = all[i].I; out_U[i] = all[i].U; }
    return m;
}

// mode: 0 = plain BitBound, 1 = certified
// seed_rows: exact-leader seeding over the first seed_rows rows in bin order (0 = off)
// seed_m: seeds per thread; fb_pct: switch a bin to the plain kernel if the last certified bin had > fb_pct% survivors (0 = never)
int tk_search(const uint64_t *full, const uint64_t *coarse, const uint32_t *ids, const int32_t *off,
              const uint64_t *q, const uint64_t *qc, int k, int nthreads, int mode,
              int64_t seed_rows, int seed_m, int fb_pct, int pf,
              uint32_t *out_id, uint16_t *out_I, uint16_t *out_U, int64_t *stats_out) {
    if (k <= 0) return 0;
    if (nthreads > MAXT) nthreads = MAXT;
    uint32_t a = popcnt_full(q);
    int32_t ord[MAXP + 1];
    int nb = bin_order(off, a, ord);
    // seed region: first bins of the order covering >= seed_rows rows
    int nseedbins = 0;
    if (mode == 1 && seed_rows > 0) { int64_t c = 0; while (nseedbins < nb && c < seed_rows) { c += off[ord[nseedbins] + 1] - off[ord[nseedbins]]; nseedbins++; } }
    uint64_t g = pack(0, 1);
    hit_t *allh = (hit_t *)malloc(sizeof(hit_t) * (size_t)k * nthreads);
    int counts[MAXT];
    memset(counts, 0, sizeof counts);
    int team = 0;   // actual OpenMP team size: may be smaller than nthreads
    stats_t st[MAXT];
    memset(st, 0, sizeof st);
#pragma omp parallel num_threads(nthreads)
    {
        int tid = omp_get_thread_num(), P = omp_get_num_threads();
        if (tid == 0) team = P;
        qfull_t qv; qload(&qv, q);
        qcoarse_t qcv; if (mode == 1) qcload(&qcv, qc);
        topk_t t = {allh + (size_t)tid * k, 0, k, 0, 1, &g};
        stats_t *s = &st[tid];
        int bstart = 0;
        int use_plain = 0; int plain_run = 0;
        if (nseedbins > 0) {
            // exact-leader seeding: stage 1 over this thread's slices of the seed bins,
            // keep the seed_m rows with the largest upper bound, score them exactly first
            int64_t cap = 0;
            for (int bi = 0; bi < nseedbins; bi++) { int64_t lo, hi; slice(off[ord[bi]], off[ord[bi] + 1], tid, P, &lo, &hi); cap += hi - lo; }
            int64_t *rr = (int64_t *)malloc(sizeof(int64_t) * (cap + 1));
            uint16_t *dd = (uint16_t *)malloc(sizeof(uint16_t) * (cap + 1));
            uint16_t *ss = (uint16_t *)malloc(sizeof(uint16_t) * (cap + 1));
            int64_t n = 0;
            for (int bi = 0; bi < nseedbins; bi++) {
                uint32_t b = ord[bi], S = a + b; int64_t lo, hi; slice(off[b], off[b + 1], tid, P, &lo, &hi);
                for (int64_t r = lo; r < hi; r++) { rr[n] = r; dd[n] = (uint16_t)xor_pc(&qcv, coarse + r * CW); ss[n] = (uint16_t)S; n++; }
            }
            s->coarse_rows += n;
            int m = seed_m < n ? seed_m : (int)n;
            uint32_t *seeds = (uint32_t *)malloc(sizeof(uint32_t) * (m + 1));
            uint32_t *si = (uint32_t *)malloc(sizeof(uint32_t) * (m + 1));
            int ms = select_seeds(dd, ss, n, m, si);
            for (int z = 0; z < ms; z++) {
                int64_t r = rr[si[z]]; uint32_t S = ss[si[z]];
                uint32_t I = and_pc(&qv, full + r * W); s->full_rows++;
                hit_t x = {ids[r], (uint16_t)I, (uint16_t)(S - I)}; heap_push(&t, x);
                seeds[z] = (uint32_t)r;
            }
            thr_sync(&t);
            // remaining seed-region rows against the seeded threshold
            int64_t surv = 0;
            uint32_t cS = 0xffffffffu, cti = 0, ctu = 0, imin = 0; int viable = 1;
            for (int64_t j = 0; j < n; j++) {
                uint32_t S = ss[j]; uint32_t b = S - a;
                if (S != cS || t.ti != cti || t.tu != ctu) {
                    cS = S; cti = t.ti; ctu = t.tu; imin = imin_for(t.ti, t.tu, S); viable = (b < a ? b : a) >= imin;
                }
                if (!viable) continue;
                if ((int32_t)dd[j] > (int32_t)S - 2 * (int32_t)imin) continue;
                int64_t r = rr[j]; int sk = 0;
                for (int z = 0; z < ms; z++) if (seeds[z] == (uint32_t)r) { sk = 1; break; }
                if (sk) continue;
                uint32_t I = and_pc(&qv, full + r * W); s->full_rows++; surv++;
                if (I >= imin) { hit_t x = {ids[r], (uint16_t)I, (uint16_t)(S - I)}; heap_push(&t, x); }
                if ((j & 1023) == 0) thr_sync(&t);
            }
            if (fb_pct > 0 && n >= 256 && surv * 100 > (int64_t)fb_pct * n) use_plain = 1;
            free(rr); free(dd); free(ss); free(seeds); free(si);
            bstart = nseedbins;
            s->bins += nseedbins;
        }
        for (int bi = bstart; bi < nb; bi++) {
            uint32_t b = ord[bi], S = a + b;
            thr_sync(&t);
            uint32_t imin = imin_for(t.ti, t.tu, S);
            if ((b < a ? b : a) < imin) break;   // BitBound: every later bin has a lower max T
            int64_t lo, hi; slice(off[b], off[b + 1], tid, P, &lo, &hi);
            if (hi <= lo) continue;
            s->bins++;
            if (mode == 0 || use_plain) {
                scan_plain(&t, &qv, full, ids, lo, hi, S, pf);
                s->full_rows += hi - lo;
                if (use_plain) { s->fallback_bins++; if (++plain_run >= 8) { use_plain = 0; plain_run = 0; } }
            } else {
                int64_t nf = scan_cert(&t, &qv, &qcv, full, coarse, ids, lo, hi, S, NULL, 0);
                s->coarse_rows += hi - lo; s->full_rows += nf;
                if (fb_pct > 0 && hi - lo >= 256 && nf * 100 > (int64_t)fb_pct * (hi - lo)) use_plain = 1;
            }
        }
        counts[tid] = t.n;
    }
    // compact and merge
    int n = 0;
    for (int i = 0; i < team; i++) { memmove(allh + n, allh + (size_t)i * k, sizeof(hit_t) * counts[i]); n += counts[i]; }
    int m = merge_out(allh, n, k, out_id, out_I, out_U);
    free(allh);
    if (stats_out) {
        memset(stats_out, 0, 4 * sizeof(int64_t));
        for (int i = 0; i < team; i++) { stats_out[0] += st[i].coarse_rows; stats_out[1] += st[i].full_rows; stats_out[2] += st[i].bins; stats_out[3] += st[i].fallback_bins; }
    }
    return m;
}

// threshold search: all rows with T >= ti/tu (ti >= 1). mode 0 plain, 1 certified. Returns count (<= cap stored).
int th_search(const uint64_t *full, const uint64_t *coarse, const uint32_t *ids, const int32_t *off,
              const uint64_t *q, const uint64_t *qc, uint32_t ti, uint32_t tu, int nthreads, int mode,
              uint32_t *out_id, uint16_t *out_I, uint16_t *out_U, int64_t cap, int64_t *stats_out) {
    if (nthreads > MAXT) nthreads = MAXT;
    uint32_t a = popcnt_full(q);
    int64_t total = 0; int64_t sc = 0, sf = 0;
#pragma omp parallel num_threads(nthreads) reduction(+:sc,sf)
    {
        int tid = omp_get_thread_num(), P = omp_get_num_threads();
        qfull_t qv; qload(&qv, q);
        qcoarse_t qcv; if (mode == 1) qcload(&qcv, qc);
        int64_t lcap = 1024, ln = 0; hit_t *loc = (hit_t *)malloc(sizeof(hit_t) * lcap);
        for (uint32_t b = 0; b <= MAXP; b++) {
            if (off[b + 1] == off[b]) continue;
            uint32_t S = a + b, imin = imin_for(ti, tu, S); if (imin < 1) imin = 1;
            if ((b < a ? b : a) < imin) continue;
            int32_t dmax = (int32_t)S - 2 * (int32_t)imin;
            int64_t lo, hi; slice(off[b], off[b + 1], tid, P, &lo, &hi);
            for (int64_t r = lo; r < hi; r++) {
                if (mode == 1) { sc++; if ((int32_t)xor_pc(&qcv, coarse + r * CW) > dmax) continue; }
                uint32_t I = and_pc(&qv, full + r * W); sf++;
                if (I >= imin) {
                    if (ln == lcap) { lcap *= 2; loc = (hit_t *)realloc(loc, sizeof(hit_t) * lcap); }
                    loc[ln].id = ids[r]; loc[ln].I = (uint16_t)I; loc[ln].U = (uint16_t)(S - I); ln++;
                }
            }
        }
        int64_t base;
#pragma omp atomic capture
        { base = total; total += ln; }
        for (int64_t j = 0; j < ln; j++) if (base + j < cap) { out_id[base + j] = loc[j].id; out_I[base + j] = loc[j].I; out_U[base + j] = loc[j].U; }
        free(loc);
    }
    if (stats_out) { stats_out[0] = sc; stats_out[1] = sf; }
    return (int)total;
}

// ================================================================ v2: plane cascade
// p1: narrow first plane (w1 = 2 or 4 words = 16/32 B per row), optional p2: 64 B plane, then full.
// Each plane is the XOR fold of its own partition, so D_lo = max(D1, D2) <= |A^B| and every stage is exact-safe.
#if defined(__aarch64__)
typedef struct { uint8x16_t v[2]; } q1_t;
static inline uint8x16_t tree16(uint8x16_t *c) {
    // lane j = sum of the 16 u8 lanes of c[j] (u8 arithmetic: a wrap only lowers the value, which is conservative)
    uint8x16_t p0 = vpaddq_u8(c[0], c[1]), p1 = vpaddq_u8(c[2], c[3]), p2 = vpaddq_u8(c[4], c[5]), p3 = vpaddq_u8(c[6], c[7]);
    uint8x16_t p4 = vpaddq_u8(c[8], c[9]), p5 = vpaddq_u8(c[10], c[11]), p6 = vpaddq_u8(c[12], c[13]), p7 = vpaddq_u8(c[14], c[15]);
    uint8x16_t r0 = vpaddq_u8(p0, p1), r1 = vpaddq_u8(p2, p3), r2 = vpaddq_u8(p4, p5), r3 = vpaddq_u8(p6, p7);
    return vpaddq_u8(vpaddq_u8(r0, r1), vpaddq_u8(r2, r3));
}
// stage 1 over rows [b,e): survivors (D1 <= dmax) appended to sr/sd, returns count
static int s1_scan(const q1_t *q, int w1, const uint64_t *p1, int64_t b, int64_t e, int dmax, int64_t *sr, uint16_t *sd) {
    int n = 0;
    if (dmax < 0) return 0;
    uint8x16_t dm = vdupq_n_u8((uint8_t)(dmax > 255 ? 255 : dmax));
    int64_t r = b;
    if (w1 == 2) {
        for (; r + 16 <= e; r += 16) {
            const uint8_t *p = (const uint8_t *)(p1 + r * 2);
            uint8x16_t c[16];
            for (int j = 0; j < 16; j++) c[j] = vcntq_u8(veorq_u8(vld1q_u8(p + 16 * j), q->v[0]));
            uint8x16_t t = tree16(c), m = vcleq_u8(t, dm);
            if (vmaxvq_u8(m)) {
                uint8_t mk[16], tv[16]; vst1q_u8(mk, m); vst1q_u8(tv, t);
                for (int j = 0; j < 16; j++) if (mk[j]) { sr[n] = r + j; sd[n] = tv[j]; n++; }
            }
        }
    } else {
        for (; r + 16 <= e; r += 16) {
            const uint8_t *p = (const uint8_t *)(p1 + r * 4);
            uint8x16_t c[16];
            for (int j = 0; j < 16; j++)
                c[j] = vaddq_u8(vcntq_u8(veorq_u8(vld1q_u8(p + 32 * j), q->v[0])), vcntq_u8(veorq_u8(vld1q_u8(p + 32 * j + 16), q->v[1])));
            uint8x16_t t = tree16(c), m = vcleq_u8(t, dm);
            if (vmaxvq_u8(m)) {
                uint8_t mk[16], tv[16]; vst1q_u8(mk, m); vst1q_u8(tv, t);
                for (int j = 0; j < 16; j++) if (mk[j]) { sr[n] = r + j; sd[n] = tv[j]; n++; }
            }
        }
    }
    for (; r < e; r++) {
        const uint8_t *p = (const uint8_t *)(p1 + r * w1);
        uint32_t d = vaddlvq_u8(vcntq_u8(veorq_u8(vld1q_u8(p), q->v[0])));
        if (w1 == 4) d += vaddlvq_u8(vcntq_u8(veorq_u8(vld1q_u8(p + 16), q->v[1])));
        if ((int)d <= dmax) { sr[n] = r; sd[n] = (uint16_t)d; n++; }
    }
    return n;
}
static inline void q1load(q1_t *q, const uint64_t *p, int w1) { q->v[0] = vld1q_u8((const uint8_t *)p); q->v[1] = w1 == 4 ? vld1q_u8((const uint8_t *)p + 16) : vdupq_n_u8(0); }
static inline uint32_t d1_row(const q1_t *q, int w1, const uint64_t *p1, int64_t r) {
    const uint8_t *p = (const uint8_t *)(p1 + r * w1);
    uint32_t d = vaddlvq_u8(vcntq_u8(veorq_u8(vld1q_u8(p), q->v[0])));
    if (w1 == 4) d += vaddlvq_u8(vcntq_u8(veorq_u8(vld1q_u8(p + 16), q->v[1])));
    return d;
}
#elif defined(__AVX2__)
typedef struct { __m256i v; uint64_t w[4]; } q1_t;   // v: the 16 B plane in both lanes (w1 = 2) or the 32 B plane (w1 = 4)
static inline void q1load(q1_t *q, const uint64_t *p, int w1) {
    memset(q, 0, sizeof *q); memcpy(q->w, p, 8 * w1);
    q->v = w1 == 2 ? _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)p)) : _mm256_loadu_si256((const __m256i *)p);
}
static inline uint32_t d1_row(const q1_t *q, int w1, const uint64_t *p1, int64_t r) {
    uint32_t d = 0; for (int j = 0; j < w1; j++) d += (uint32_t)_mm_popcnt_u64(q->w[j] ^ p1[r * w1 + j]); return d;
}
#if S1_KERN
// 8 vectors of vpsadbw qword sums (each <= 64) packed into byte j of each qword: s_j << 8j (byte shifts split
// between vpsllq on port 0 and vpslldq on port 5; equivalent because all other bytes of s_j are zero)
static inline __m256i pack8(__m256i s0, __m256i s1, __m256i s2, __m256i s3, __m256i s4, __m256i s5, __m256i s6, __m256i s7) {
    __m256i x0 = _mm256_or_si256(s0, _mm256_slli_epi64(s1, 8));
    __m256i x1 = _mm256_or_si256(_mm256_slli_epi64(s2, 16), _mm256_slli_epi64(s3, 24));
    __m256i x2 = _mm256_or_si256(_mm256_bslli_epi128(s4, 4), _mm256_bslli_epi128(s5, 5));
    __m256i x3 = _mm256_or_si256(_mm256_bslli_epi128(s6, 6), _mm256_bslli_epi128(s7, 7));
    return _mm256_or_si256(_mm256_or_si256(x0, x1), _mm256_or_si256(x2, x3));
}
// stage 1 over rows [b,e): survivors (D1 <= dmax) appended to sr/sd, returns count.
// Row sums are u8: w1 = 2 gives <= 128; w1 = 4 wraps 256 to 0, which only lowers D1 (conservative).
static int s1_scan(const q1_t *q, int w1, const uint64_t *p1, int64_t b, int64_t e, int dmax, int64_t *sr, uint16_t *sd) {
    int n = 0;
    if (dmax < 0) return 0;
    const __m128i dm = _mm_set1_epi8((char)(dmax > 255 ? 255 : dmax));
    const __m256i z = _mm256_setzero_si256(), qv = q->v;
    int64_t r = b;
#define SAD(j) _mm256_sad_epu8(pc_lut8(_mm256_xor_si256(_mm256_loadu_si256(p + (j)), qv)), z)
    if (w1 == 2) {
        for (; r + 16 <= e; r += 16) {
            const __m256i *p = (const __m256i *)(p1 + r * 2);   // vector j = rows r+2j (low lane), r+2j+1 (high lane)
            __m256i x = pack8(SAD(0), SAD(1), SAD(2), SAD(3), SAD(4), SAD(5), SAD(6), SAD(7));
            __m256i y = _mm256_add_epi8(x, _mm256_shuffle_epi32(x, 0x4E));   // qword 0 of each lane: 8 row sums
            __m128i t = _mm_unpacklo_epi8(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1));   // rows r..r+15 in order
            uint32_t mk = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_min_epu8(t, dm), t));
            if (mk) {
                uint8_t tv[16]; _mm_storeu_si128((__m128i *)tv, t);
                do { int j = __builtin_ctz(mk); sr[n] = r + j; sd[n] = tv[j]; n++; mk &= mk - 1; } while (mk);
            }
        }
    } else {
        for (; r + 16 <= e; r += 16) {
            const __m256i *p = (const __m256i *)(p1 + r * 4);   // vector j = row r+j
            __m256i xa = pack8(SAD(0), SAD(1), SAD(2), SAD(3), SAD(4), SAD(5), SAD(6), SAD(7));
            __m256i xb = pack8(SAD(8), SAD(9), SAD(10), SAD(11), SAD(12), SAD(13), SAD(14), SAD(15));
            xa = _mm256_add_epi8(xa, _mm256_shuffle_epi32(xa, 0x4E)); xb = _mm256_add_epi8(xb, _mm256_shuffle_epi32(xb, 0x4E));
            __m128i za = _mm_add_epi8(_mm256_castsi256_si128(xa), _mm256_extracti128_si256(xa, 1));
            __m128i zb = _mm_add_epi8(_mm256_castsi256_si128(xb), _mm256_extracti128_si256(xb, 1));
            __m128i t = _mm_unpacklo_epi64(za, zb);
            uint32_t mk = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_min_epu8(t, dm), t));
            if (mk) {
                uint8_t tv[16]; _mm_storeu_si128((__m128i *)tv, t);
                do { int j = __builtin_ctz(mk); sr[n] = r + j; sd[n] = tv[j]; n++; mk &= mk - 1; } while (mk);
            }
        }
    }
#undef SAD
    for (; r < e; r++) { uint32_t d = d1_row(q, w1, p1, r); if ((int)d <= dmax) { sr[n] = r; sd[n] = (uint16_t)d; n++; } }
    return n;
}
#else
// scalar popcnt, branchless append (n <= rows done so far < BLK2, so the speculative store stays in bounds)
static int s1_scan(const q1_t *q, int w1, const uint64_t *p1, int64_t b, int64_t e, int dmax, int64_t *sr, uint16_t *sd) {
    int n = 0;
    if (dmax < 0) return 0;
    if (w1 == 2) {
        const uint64_t a0 = q->w[0], a1 = q->w[1];
        for (int64_t r = b; r < e; r++) {
            const uint64_t *p = p1 + r * 2;
            uint32_t d = (uint32_t)(_mm_popcnt_u64(a0 ^ p[0]) + _mm_popcnt_u64(a1 ^ p[1]));
            sr[n] = r; sd[n] = (uint16_t)d; n += (int)d <= dmax;
        }
    } else {
        const uint64_t a0 = q->w[0], a1 = q->w[1], a2 = q->w[2], a3 = q->w[3];
        for (int64_t r = b; r < e; r++) {
            const uint64_t *p = p1 + r * 4;
            uint32_t d = (uint32_t)(_mm_popcnt_u64(a0 ^ p[0]) + _mm_popcnt_u64(a1 ^ p[1]) + _mm_popcnt_u64(a2 ^ p[2]) + _mm_popcnt_u64(a3 ^ p[3]));
            sr[n] = r; sd[n] = (uint16_t)d; n += (int)d <= dmax;
        }
    }
    return n;
}
#endif
#else
typedef struct { uint64_t v[4]; } q1_t;
static inline void q1load(q1_t *q, const uint64_t *p, int w1) { memset(q, 0, sizeof *q); memcpy(q->v, p, 8 * w1); }
static inline uint32_t d1_row(const q1_t *q, int w1, const uint64_t *p1, int64_t r) {
    uint32_t d = 0; for (int j = 0; j < w1; j++) d += __builtin_popcountll(q->v[j] ^ p1[r * w1 + j]); return d;
}
static int s1_scan(const q1_t *q, int w1, const uint64_t *p1, int64_t b, int64_t e, int dmax, int64_t *sr, uint16_t *sd) {
    int n = 0;
    for (int64_t r = b; r < e; r++) { uint32_t d = d1_row(q, w1, p1, r); if ((int)d <= dmax) { sr[n] = r; sd[n] = (uint16_t)d; n++; } }
    return n;
}
#endif

typedef struct {
    const uint64_t *full, *p1, *p2; int w1; const uint32_t *ids;
    qfull_t qf; q1_t q1; qcoarse_t q2;
    int thr_mode; hit_t *out; int64_t on, ocap;   // threshold mode sink
} ctx2_t;

static inline void sink(ctx2_t *c, topk_t *t, uint32_t id, uint32_t I, uint32_t S) {
    hit_t x = {id, (uint16_t)I, (uint16_t)(S - I)};
    if (c->thr_mode) { if (c->on == c->ocap) { c->ocap *= 2; c->out = (hit_t *)realloc(c->out, sizeof(hit_t) * c->ocap); } c->out[c->on++] = x; }
    else heap_push(t, x);
}

#define BLK2 256
// rows [lo,hi) of one bin through the cascade; returns rows read at stage 2 and full via n2/nf
static void scan_casc(ctx2_t *c, topk_t *t, int64_t lo, int64_t hi, uint32_t S, int64_t *n2, int64_t *nf,
                      const uint32_t *skip, int nskip, int fixed_imin) {
    uint32_t imin = fixed_imin >= 0 ? (uint32_t)fixed_imin : imin_for(t->ti, t->tu, S);
    int dmax = (int)S - 2 * (int)imin;
    int64_t A[3][BLK2]; uint16_t AD[3][BLK2]; int nA[3] = {0, 0, 0};
    int64_t B[2][BLK2]; uint16_t BD[2][BLK2]; int nB[2] = {0, 0};
    int64_t nblk = (hi - lo + BLK2 - 1) / BLK2;
    for (int64_t bi = 0; bi < nblk + 2; bi++) {
        int a3 = (int)(bi % 3), b2 = (int)(bi & 1);
        nA[a3] = 0;
        if (bi < nblk) {
            int64_t b = lo + bi * BLK2, e = b + BLK2 < hi ? b + BLK2 : hi;
            nA[a3] = s1_scan(&c->q1, c->w1, c->p1, b, e, dmax, A[a3], AD[a3]);
            for (int j = 0; j < nA[a3]; j++) {
                if (c->p2) PF(c->p2 + A[a3][j] * CW);
                else { const uint64_t *p = c->full + A[a3][j] * W; PF(p); PF(p + 8); PF(p + 16); PF(p + 24); }
            }
        }
        int pa = (int)((bi + 2) % 3);   // block bi-1
        const int64_t *X; const uint16_t *XD; int nX;
        if (c->p2) {
            // stage 2 for block bi-1, exact for block bi-2
            nB[b2] = 0;
            if (bi >= 1) for (int j = 0; j < nA[pa]; j++) {
                if ((int)AD[pa][j] > dmax) continue;
                int64_t r = A[pa][j]; uint32_t d2 = xor_pc(&c->q2, c->p2 + r * CW); (*n2)++;
                if ((int)d2 <= dmax) { const uint64_t *p = c->full + r * W; PF(p); PF(p + 8); PF(p + 16); PF(p + 24); B[b2][nB[b2]] = r; BD[b2][nB[b2]] = (uint16_t)d2; nB[b2]++; }
            }
            int pb = b2 ^ 1; X = B[pb]; XD = BD[pb]; nX = bi >= 2 ? nB[pb] : 0;
        } else {
            X = A[pa]; XD = AD[pa]; nX = bi >= 1 ? nA[pa] : 0;
        }
        for (int j = 0; j < nX; j++) {
            if ((int)XD[j] > dmax) continue;
            int64_t r = X[j];
            if (nskip) { int sk = 0; for (int s = 0; s < nskip; s++) if (skip[s] == (uint32_t)r) { sk = 1; break; } if (sk) continue; }
            uint32_t I = and_pc(&c->qf, c->full + r * W); (*nf)++;
            if (I >= imin) {
                sink(c, t, c->ids[r], I, S);
                if (fixed_imin < 0) { imin = imin_for(t->ti, t->tu, S); dmax = (int)S - 2 * (int)imin; }
            }
        }
        if (fixed_imin < 0 && (bi & 15) == 0) { thr_sync(t); imin = imin_for(t->ti, t->tu, S); dmax = (int)S - 2 * (int)imin; }
    }
}

// w1: words per row of p1 (2 or 4); p2 may be NULL. Same seeding/fallback semantics as tk_search.
int tk_search2(const uint64_t *full, const uint64_t *p1, int w1, const uint64_t *p2, const uint32_t *ids, const int32_t *off,
               const uint64_t *q, const uint64_t *qp1, const uint64_t *qp2, int k, int nthreads,
               int64_t seed_rows, int seed_m, int fb_pct,
               uint32_t *out_id, uint16_t *out_I, uint16_t *out_U, int64_t *stats_out) {
    if (k <= 0) return 0;
    if (nthreads > MAXT) nthreads = MAXT;
    uint32_t a = popcnt_full(q);
    int32_t ord[MAXP + 1];
    int nb = bin_order(off, a, ord);
    int nseedbins = 0;
    if (seed_rows > 0) { int64_t cnt = 0; while (nseedbins < nb && cnt < seed_rows) { cnt += off[ord[nseedbins] + 1] - off[ord[nseedbins]]; nseedbins++; } }
    uint64_t g = pack(0, 1);
    hit_t *allh = (hit_t *)malloc(sizeof(hit_t) * (size_t)k * nthreads);
    int counts[MAXT];
    memset(counts, 0, sizeof counts);
    int team = 0;   // actual OpenMP team size: may be smaller than nthreads
    int64_t s1r[MAXT], s2r[MAXT], sfr[MAXT], sb[MAXT], sfb[MAXT];
    memset(s1r, 0, sizeof s1r); memset(s2r, 0, sizeof s2r); memset(sfr, 0, sizeof sfr); memset(sb, 0, sizeof sb); memset(sfb, 0, sizeof sfb);
#pragma omp parallel num_threads(nthreads)
    {
        int tid = omp_get_thread_num(), P = omp_get_num_threads();
        if (tid == 0) team = P;
        ctx2_t c; memset(&c, 0, sizeof c);
        c.full = full; c.p1 = p1; c.p2 = p2; c.w1 = w1; c.ids = ids;
        qload(&c.qf, q); q1load(&c.q1, qp1, w1); if (p2) qcload(&c.q2, qp2);
        topk_t t = {allh + (size_t)tid * k, 0, k, 0, 1, &g};
        int64_t n1 = 0, n2 = 0, nf = 0, bins = 0, fbb = 0;
        int bstart = 0, use_plain = 0, plain_run = 0;
        if (nseedbins > 0) {
            int64_t cap = 0;
            for (int bi = 0; bi < nseedbins; bi++) { int64_t lo, hi; slice(off[ord[bi]], off[ord[bi] + 1], tid, P, &lo, &hi); cap += hi - lo; }
            int64_t *rr = (int64_t *)malloc(sizeof(int64_t) * (cap + 1));
            uint16_t *dd = (uint16_t *)malloc(sizeof(uint16_t) * (cap + 1));
            uint16_t *ss = (uint16_t *)malloc(sizeof(uint16_t) * (cap + 1));
            int64_t n = 0;
            for (int bi = 0; bi < nseedbins; bi++) {
                uint32_t b = ord[bi], S = a + b; int64_t lo, hi; slice(off[b], off[b + 1], tid, P, &lo, &hi);
                for (int64_t r = lo; r < hi; r++) { rr[n] = r; dd[n] = (uint16_t)d1_row(&c.q1, w1, p1, r); ss[n] = (uint16_t)S; n++; }
            }
            n1 += n;
            int m = seed_m < n ? seed_m : (int)n;
            uint32_t *si = (uint32_t *)malloc(sizeof(uint32_t) * (m + 1));
            uint32_t *seeds = (uint32_t *)malloc(sizeof(uint32_t) * (m + 1));
            int ms = select_seeds(dd, ss, n, m, si);
            for (int z = 0; z < ms; z++) {
                int64_t r = rr[si[z]]; uint32_t S = ss[si[z]];
                uint32_t I = and_pc(&c.qf, full + r * W); nf++;
                hit_t x = {ids[r], (uint16_t)I, (uint16_t)(S - I)}; heap_push(&t, x);
                seeds[z] = (uint32_t)r;
            }
            thr_sync(&t);
            int64_t surv = 0;
            uint32_t cS = 0xffffffffu, cti = 0, ctu = 0, imin = 0; int viable = 1;
            for (int64_t j = 0; j < n; j++) {
                uint32_t S = ss[j], b = S - a;
                if (S != cS || t.ti != cti || t.tu != ctu) { cS = S; cti = t.ti; ctu = t.tu; imin = imin_for(t.ti, t.tu, S); viable = (b < a ? b : a) >= imin; }
                if (!viable) continue;
                int dmax = (int)S - 2 * (int)imin;
                if ((int)dd[j] > dmax) continue;
                int64_t r = rr[j];
                if (p2) { n2++; if ((int)xor_pc(&c.q2, p2 + r * CW) > dmax) continue; }
                int sk = 0; for (int z = 0; z < ms; z++) if (seeds[z] == (uint32_t)r) { sk = 1; break; }
                if (sk) continue;
                uint32_t I = and_pc(&c.qf, full + r * W); nf++; surv++;
                if (I >= imin) { hit_t x = {ids[r], (uint16_t)I, (uint16_t)(S - I)}; heap_push(&t, x); }
                if ((j & 1023) == 0) thr_sync(&t);
            }
            if (fb_pct > 0 && n >= 256 && surv * 100 > (int64_t)fb_pct * n) use_plain = 1;
            free(rr); free(dd); free(ss); free(si); free(seeds);
            bstart = nseedbins; bins += nseedbins;
        }
        for (int bi = bstart; bi < nb; bi++) {
            uint32_t b = ord[bi], S = a + b;
            thr_sync(&t);
            uint32_t imin = imin_for(t.ti, t.tu, S);
            if ((b < a ? b : a) < imin) break;
            int64_t lo, hi; slice(off[b], off[b + 1], tid, P, &lo, &hi);
            if (hi <= lo) continue;
            bins++;
            if (use_plain) {
                scan_plain(&t, &c.qf, full, ids, lo, hi, S, FB_PF); nf += hi - lo; fbb++;
                if (++plain_run >= 8) { use_plain = 0; plain_run = 0; }
            } else {
                int64_t f0 = nf;
                scan_casc(&c, &t, lo, hi, S, &n2, &nf, NULL, 0, -1); n1 += hi - lo;
                if (fb_pct > 0 && hi - lo >= 1024 && (nf - f0) * 100 > (int64_t)fb_pct * (hi - lo)) use_plain = 1;
            }
        }
        counts[tid] = t.n; s1r[tid] = n1; s2r[tid] = n2; sfr[tid] = nf; sb[tid] = bins; sfb[tid] = fbb;
    }
    int n = 0;
    for (int i = 0; i < team; i++) { memmove(allh + n, allh + (size_t)i * k, sizeof(hit_t) * counts[i]); n += counts[i]; }
    int m = merge_out(allh, n, k, out_id, out_I, out_U);
    free(allh);
    if (stats_out) {
        memset(stats_out, 0, 5 * sizeof(int64_t));
        for (int i = 0; i < team; i++) { stats_out[0] += s1r[i]; stats_out[1] += sfr[i]; stats_out[2] += sb[i]; stats_out[3] += sfb[i]; stats_out[4] += s2r[i]; }
    }
    return m;
}

int th_search2(const uint64_t *full, const uint64_t *p1, int w1, const uint64_t *p2, const uint32_t *ids, const int32_t *off,
               const uint64_t *q, const uint64_t *qp1, const uint64_t *qp2, uint32_t ti, uint32_t tu, int nthreads,
               uint32_t *out_id, uint16_t *out_I, uint16_t *out_U, int64_t cap, int64_t *stats_out) {
    if (nthreads > MAXT) nthreads = MAXT;
    uint32_t a = popcnt_full(q);
    int64_t total = 0, sc = 0, s2 = 0, sf = 0;
#pragma omp parallel num_threads(nthreads) reduction(+:sc,s2,sf)
    {
        int tid = omp_get_thread_num(), P = omp_get_num_threads();
        ctx2_t c; memset(&c, 0, sizeof c);
        c.full = full; c.p1 = p1; c.p2 = p2; c.w1 = w1; c.ids = ids;
        qload(&c.qf, q); q1load(&c.q1, qp1, w1); if (p2) qcload(&c.q2, qp2);
        c.thr_mode = 1; c.ocap = 1024; c.out = (hit_t *)malloc(sizeof(hit_t) * c.ocap);
        uint64_t g = pack(0, 1); topk_t t = {NULL, 0, 0, 0, 1, &g};
        for (uint32_t b = 0; b <= MAXP; b++) {
            if (off[b + 1] == off[b]) continue;
            uint32_t S = a + b, imin = imin_for(ti, tu, S); if (imin < 1) imin = 1;
            if ((b < a ? b : a) < imin) continue;
            int64_t lo, hi; slice(off[b], off[b + 1], tid, P, &lo, &hi);
            if (hi <= lo) continue;
            scan_casc(&c, &t, lo, hi, S, &s2, &sf, NULL, 0, (int)imin); sc += hi - lo;
        }
        int64_t base;
#pragma omp atomic capture
        { base = total; total += c.on; }
        for (int64_t j = 0; j < c.on; j++) if (base + j < cap) { out_id[base + j] = c.out[j].id; out_I[base + j] = c.out[j].I; out_U[base + j] = c.out[j].U; }
        free(c.out);
    }
    if (stats_out) { stats_out[0] = sc; stats_out[1] = sf; stats_out[4] = s2; }
    return (int)total;
}

// ---------------------------------------------------------------- reference and helpers
// brute force: I for every row (scalar builtin popcount, independent of the NEON kernels)
void brute_I(const uint64_t *full, int64_t n, const uint64_t *q, uint16_t *out, int nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t r = 0; r < n; r++) {
        const uint64_t *p = full + r * W; uint32_t s = 0;
        for (int j = 0; j < W; j++) s += __builtin_popcountll(p[j] & q[j]);
        out[r] = (uint16_t)s;
    }
}
// D_lo for every row (for the offline oracle floor #{i : ub_i >= T*})
void coarse_D(const uint64_t *coarse, int64_t n, const uint64_t *qc, uint16_t *out, int nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t r = 0; r < n; r++) {
        const uint64_t *p = coarse + r * CW; uint32_t s = 0;
        for (int j = 0; j < CW; j++) s += __builtin_popcountll(p[j] ^ qc[j]);
        out[r] = (uint16_t)s;
    }
}
// read-bandwidth roof: sum of nwords u64 words, contiguous slices per thread
uint64_t bw_read(const uint64_t *p, int64_t nwords, int nthreads) {
    uint64_t s = 0;
#pragma omp parallel for num_threads(nthreads) schedule(static) reduction(^:s)
    for (int64_t i = 0; i < nwords; i += 8) s ^= p[i] + p[i + 1] + p[i + 2] + p[i + 3] + p[i + 4] + p[i + 5] + p[i + 6] + p[i + 7];
    return s;
}
#if defined(__AVX2__)
// the same roof with explicit 32 B AVX2 loads, 4 independent accumulators (128 B per step)
uint64_t bw_read_avx2(const uint64_t *p, int64_t nwords, int nthreads) {
    uint64_t s = 0;
#pragma omp parallel num_threads(nthreads) reduction(^:s)
    {
        int tid = omp_get_thread_num(), P = omp_get_num_threads();
        int64_t lo, hi; slice(0, nwords / 16, tid, P, &lo, &hi);
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        for (int64_t i = lo; i < hi; i++) {
            const __m256i *v = (const __m256i *)(p + i * 16);
            a0 = _mm256_add_epi64(a0, _mm256_load_si256(v)); a1 = _mm256_add_epi64(a1, _mm256_load_si256(v + 1));
            a2 = _mm256_add_epi64(a2, _mm256_load_si256(v + 2)); a3 = _mm256_add_epi64(a3, _mm256_load_si256(v + 3));
        }
        __m256i a = _mm256_xor_si256(_mm256_xor_si256(a0, a1), _mm256_xor_si256(a2, a3));
        s ^= hsum64x4(a);
    }
    return s;
}
#endif
// kernel-rate roof: run the bb row kernel (which=0, 256 B rows) or the v2 stage-1 kernel (which=1, 16 B rows;
// which=2, 32 B rows; dmax=0) over rows [0,n) `iters` times; each thread takes a contiguous slice. Small n = cache-resident (compute
// roof), n = N = DRAM. Returns a checksum so nothing is optimised away.
uint64_t kern_rate(const uint64_t *plane, int64_t n, int iters, const uint64_t *q, int which, int nthreads) {
    uint64_t s = 0;
#pragma omp parallel num_threads(nthreads) reduction(+:s)
    {
        int tid = omp_get_thread_num(), P = omp_get_num_threads();
        int64_t lo, hi; slice(0, n, tid, P, &lo, &hi);
        if (which == 0) {
            qfull_t qv; qload(&qv, q);
            for (int it = 0; it < iters; it++)
                for (int64_t r = lo; r + 4 <= hi; r += 4)
                    s += and_pc(&qv, plane + r * W) + and_pc(&qv, plane + (r + 1) * W) + and_pc(&qv, plane + (r + 2) * W) + and_pc(&qv, plane + (r + 3) * W);
        } else {
            int w1 = which == 2 ? 4 : 2;
            q1_t q1; q1load(&q1, q, w1);
            int64_t sr[BLK2]; uint16_t sd[BLK2];
            for (int it = 0; it < iters; it++)
                for (int64_t b = lo; b < hi; b += BLK2) s += s1_scan(&q1, w1, plane, b, b + BLK2 < hi ? b + BLK2 : hi, 0, sr, sd);
        }
    }
    return s;
}
// bb row kernel with scan_plain's software prefetch (pf rows ahead, one hint per 64 B line)
uint64_t kern_rate_pf(const uint64_t *plane, int64_t n, int iters, const uint64_t *q, int pf, int nthreads) {
    uint64_t s = 0;
#pragma omp parallel num_threads(nthreads) reduction(+:s)
    {
        int tid = omp_get_thread_num(), P = omp_get_num_threads();
        int64_t lo, hi; slice(0, n, tid, P, &lo, &hi);
        qfull_t qv; qload(&qv, q);
        for (int it = 0; it < iters; it++)
            for (int64_t r = lo; r + 4 <= hi; r += 4) {
                for (int j = 0; j < 4; j++) { const uint64_t *p = plane + (r + pf + j) * W; PF(p); PF(p + 8); PF(p + 16); PF(p + 24); }
                s += and_pc(&qv, plane + r * W) + and_pc(&qv, plane + (r + 1) * W) + and_pc(&qv, plane + (r + 2) * W) + and_pc(&qv, plane + (r + 3) * W);
            }
    }
    return s;
}
// coarse plane from a partition: slot_of_bit[b] in [0,512)
void build_coarse(const uint64_t *full, int64_t n, const int16_t *slot_of_bit, uint64_t *out, int nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t r = 0; r < n; r++) {
        const uint64_t *p = full + r * W; uint64_t c[CW] = {0};
        for (int w = 0; w < W; w++) {
            uint64_t x = p[w];
            while (x) { int bit = __builtin_ctzll(x); x &= x - 1; int s = slot_of_bit[w * 64 + bit]; c[s >> 6] ^= 1ULL << (s & 63); }
        }
        memcpy(out + r * CW, c, sizeof c);
    }
}
