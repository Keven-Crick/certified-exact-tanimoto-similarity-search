#!/usr/bin/env bash
# Machine-check all three pure-core Lean 4.37.0 modules in import order (57 theorems total):
#   1. CertifiedTanimoto.lean               (18 soundness theorems: zero false negatives)
#   2. CertifiedTanimotoGrounding.lean      (21 definition-grounding & concrete pruning witnesses)
#   3. CertifiedTanimotoPlaneContract.lean  (18 all-width & all-size contract theorems)
# Usage: bash lean/check.sh   (override binary with LEAN=/path/to/lean)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LEAN=${LEAN:-lean}
"$LEAN" --version
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cp "$HERE/CertifiedTanimoto.lean" "$TMP/CertifiedTanimoto.lean"
cp "$HERE/CertifiedTanimotoGrounding.lean" "$TMP/CertifiedTanimotoGrounding.lean"
cp "$HERE/CertifiedTanimotoPlaneContract.lean" "$TMP/CertifiedTanimotoPlaneContract.lean"
cd "$TMP"
"$LEAN" -j 1 -M 2048 -D maxHeartbeats=400000 -o CertifiedTanimoto.olean CertifiedTanimoto.lean
LEAN_PATH="$TMP" "$LEAN" -j 1 -M 2048 -D maxHeartbeats=400000 CertifiedTanimotoGrounding.lean
LEAN_PATH="$TMP" "$LEAN" -j 1 -M 2048 -D maxHeartbeats=400000 CertifiedTanimotoPlaneContract.lean
echo "LEAN_CHECK_ALL PASS (57 theorems: CertifiedTanimoto + CertifiedTanimotoGrounding + CertifiedTanimotoPlaneContract)"
