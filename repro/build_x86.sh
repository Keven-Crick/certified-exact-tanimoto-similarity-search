#!/usr/bin/env bash
# x86-64 AVX2 build (portable -march=x86-64-v3 by default: AVX2 + BMI1/2 + POPCNT + FMA, NO AVX-512).
# Override with MARCH=native if building locally on a dedicated host. Writes OUT (default ./lib):
#   libtani_v2.so      certified cascade: AVX2 vpshufb-LUT kernels, v2 fallback prefetch FB_PF=32
#   libtani_bb_lut.so  BitBound baseline: 256 B AND + AVX2 vpshufb-LUT popcount (prefetch 32 rows)
#   libtani_bb_pc.so   BitBound baseline: 256 B AND + scalar popcnt (prefetch 8 rows)
#   libref.so          independent scalar-popcnt brute-force oracle (no AVX2 code shared)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-lib}; mkdir -p "$OUT"
MARCH=${MARCH:-x86-64-v3}
CF="-O3 -march=${MARCH} -fopenmp -shared -fPIC -Wall"
gcc $CF -DFB_PF=32 -o "$OUT/libtani_v2.so" "$HERE/src/x86/tani_x86.c"
gcc $CF -o "$OUT/libtani_bb_lut.so" "$HERE/src/x86/tani_x86.c"
gcc $CF -DFULL_KERN=0 -DS1_KERN=0 -DS2_KERN=0 -o "$OUT/libtani_bb_pc.so" "$HERE/src/x86/tani_x86.c"
gcc -O2 -mpopcnt -fno-tree-vectorize -fopenmp -shared -fPIC -Wall -o "$OUT/libref.so" "$HERE/src/ref.c"
echo "x86-64 AVX2 build OK (MARCH=${MARCH}): $(gcc --version | head -1)"
( cd "$OUT" && sha256sum libtani_v2.so libtani_bb_lut.so libtani_bb_pc.so libref.so )
