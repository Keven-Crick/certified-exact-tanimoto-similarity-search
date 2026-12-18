// Standalone edge driver (no Python): mmaps an exported arena, runs brute force, tuned BitBound and the v2 cascade
// (16 B bal128 -> 64 B bal512 -> full) per query, interleaved, and checks exactness on every call.
// usage: edge DIR nthreads k reps [nq]   (DIR from export_edge.py)
#define _GNU_SOURCE
#include "tani.c"
#include <stdio.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static void *map(const char *dir, const char *name, size_t *sz) {
    char p[4096]; snprintf(p, sizeof p, "%s/%s", dir, name);
    int fd = open(p, O_RDONLY); if (fd < 0) { perror(p); exit(1); }
    struct stat st; fstat(fd, &st); *sz = st.st_size;
    void *m = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0); close(fd);
    if (m == MAP_FAILED) { perror("mmap"); exit(1); }
    return m;
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static int ref_topk(const uint64_t *full, const uint32_t *ids, const int32_t *off, int64_t n, const uint64_t *q, int k, hit_t *out) {
    uint32_t a = popcnt_full(q); int m = 0;
    for (int b = 0; b <= MAXP; b++) for (int64_t r = off[b]; r < off[b + 1]; r++) {
        const uint64_t *p = full + r * W; uint32_t I = 0;
        for (int j = 0; j < W; j++) I += __builtin_popcountll(p[j] & q[j]);
        hit_t x = {ids[r], (uint16_t)I, (uint16_t)(a + b - I)};
        if (m < k) { int i = m++; while (i > 0 && better(x, out[i - 1])) { out[i] = out[i - 1]; i--; } out[i] = x; }
        else if (better(x, out[k - 1])) { int i = k - 1; while (i > 0 && better(x, out[i - 1])) { out[i] = out[i - 1]; i--; } out[i] = x; }
    }
    (void)n; return m;
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: edge DIR nthreads k reps [nq]\n"); return 2; }
    const char *dir = argv[1]; int P = atoi(argv[2]), k = atoi(argv[3]), reps = atoi(argv[4]);
    size_t sf, s1, s2, si, so, sq, sq1, sq2;
    const uint64_t *full = map(dir, "full.bin", &sf), *p1 = map(dir, "p1.bin", &s1), *p2 = map(dir, "p2.bin", &s2);
    const uint32_t *ids = map(dir, "ids.bin", &si); const int32_t *off = map(dir, "off.bin", &so);
    const uint64_t *Q = map(dir, "q.bin", &sq), *Q1 = map(dir, "q1.bin", &sq1), *Q2 = map(dir, "q2.bin", &sq2);
    int64_t n = sf / 256; int nq = sq / 256; if (argc > 5 && atoi(argv[5]) < nq) nq = atoi(argv[5]);
    int seed_rows = 0;
    (void)seed_rows;
    hit_t *ref = malloc(sizeof(hit_t) * k); uint32_t *oi = malloc(4 * k); uint16_t *oI = malloc(2 * k), *oU = malloc(2 * k);
    int64_t st[5];
    printf("# n=%ld nq=%d P=%d k=%d reps=%d\n", (long)n, nq, P, k, reps);
    printf("q\ta\tT_k\tbb_ms\tv2_ms\tspeedup\tv2_full_frac\tv2_stage2_frac\tbb_exact\tv2_exact\n");
    int bad = 0;
    for (int i = 0; i < nq; i++) {
        const uint64_t *q = Q + (int64_t)i * W, *q1 = Q1 + (int64_t)i * CW, *q2 = Q2 + (int64_t)i * CW;
        int m = ref_topk(full, ids, off, n, q, k, ref);
        double tb[64], tv[64]; int eb = 1, ev = 1; double ff = 0, f2 = 0;
        for (int r = 0; r < reps && r < 64; r++) {
            for (int o = 0; o < 2; o++) {
                int which = ((i + r) & 1) ^ o;   // alternate order
                double t0 = now(); int got;
                if (which == 0) got = tk_search(full, NULL, ids, off, q, NULL, k, P, 0, 0, 0, 0, 16, oi, oI, oU, st);
                else got = tk_search2(full, p1, 2, p2, ids, off, q, q1, q2, k, P, 0, 0, 60, oi, oI, oU, st);
                double dt = now() - t0;
                int ok = got == m;
                for (int j = 0; ok && j < m; j++) ok = oi[j] == ref[j].id && oI[j] == ref[j].I && oU[j] == ref[j].U;
                if (which == 0) { tb[r] = dt; eb &= ok; } else { tv[r] = dt; ev &= ok; ff = st[1] / (double)n; f2 = st[4] / (double)n; }
            }
        }
        // medians
        for (int x = 0; x < reps; x++) for (int y = x + 1; y < reps; y++) { if (tb[y] < tb[x]) { double t = tb[x]; tb[x] = tb[y]; tb[y] = t; } if (tv[y] < tv[x]) { double t = tv[x]; tv[x] = tv[y]; tv[y] = t; } }
        double mb = tb[reps / 2], mv = tv[reps / 2];
        double Tk = ref[m - 1].U ? (double)ref[m - 1].I / ref[m - 1].U : 0;
        bad += !eb + !ev;
        printf("%d\t%u\t%.4f\t%.3f\t%.3f\t%.3f\t%.6f\t%.6f\t%d\t%d\n", i, popcnt_full(q), Tk, mb * 1e3, mv * 1e3, mb / mv, ff, f2, eb, ev);
        fflush(stdout);
    }
    printf("# mismatches=%d\n", bad);
    return bad != 0;
}
