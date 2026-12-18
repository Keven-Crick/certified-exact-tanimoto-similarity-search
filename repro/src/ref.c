// Brute-force reference for the x86 run: I = |A & B| for every row with scalar popcnt.
// Separate translation unit, built with -fno-tree-vectorize; shares no code with the AVX2 kernels in tani_x86.c.
#include <stdint.h>
#include <omp.h>

void brute_I(const uint64_t *full, int64_t n, const uint64_t *q, uint16_t *out, int nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t r = 0; r < n; r++) {
        const uint64_t *p = full + r * 32; uint32_t s = 0;
        for (int j = 0; j < 32; j++) s += (uint32_t)__builtin_popcountll(p[j] & q[j]);
        out[r] = (uint16_t)s;
    }
}
