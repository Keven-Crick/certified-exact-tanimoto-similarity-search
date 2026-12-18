#!/usr/bin/env bash
# ARM64 NEON build (GCC with OpenMP). Writes OUT (default ./lib):
#   libtani_v2.so  certified cascade + BitBound engine (NEON cnt reduction trees)
#   libtani_bb.so  byte-identical copy under the baseline name (run at prefetch 16 rows)
#   libref.so      independent scalar-popcount brute-force oracle
#   edge           optional standalone C driver (no Python)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-lib}; mkdir -p "$OUT"
[ "$(uname -m)" = aarch64 ] || { echo "build_arm64.sh needs an aarch64 host" >&2; exit 1; }
MCPU=${MCPU:-native}
gcc -O3 -mcpu="${MCPU}" -fopenmp -shared -fPIC -Wall -o "$OUT/libtani_v2.so" "$HERE/src/tani.c"
cp "$OUT/libtani_v2.so" "$OUT/libtani_bb.so"
gcc -O2 -fno-tree-vectorize -fopenmp -shared -fPIC -Wall -o "$OUT/libref.so" "$HERE/src/ref.c"
gcc -O3 -mcpu="${MCPU}" -fopenmp -o "$OUT/edge" "$HERE/src/edge.c" || echo "edge driver not built (optional)"
echo "arm64 NEON build OK (MCPU=${MCPU}): $(gcc --version | head -1)"
( cd "$OUT" && sha256sum libtani_v2.so libtani_bb.so libref.so )
