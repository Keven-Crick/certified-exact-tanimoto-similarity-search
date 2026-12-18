# Certified Exact Tanimoto Similarity Search

MIT-licensed C/OpenMP + Python implementation and Lean 4 formal proof of **exact** single-query
Tanimoto top-$k$ and threshold similarity search over **2048-bit** binary chemical fingerprints
using contiguous multi-plane XOR-fold cascades.

## Method & Prior-Art Attribution

Every mathematical bound used here builds directly on established exact cheminformatics literature:
- **Popcount bounds & best-first bin order (BitBound):** Swamidass & Baldi (*J. Chem. Inf. Model.* 2007, `doi:10.1021/ci600358f`); Dalke / `chemfp` (*J. Cheminform.* 2019, `doi:10.1186/s13321-019-0398-8`).
- **XOR-folding lower bounds & multi-stage screening:** Baldi, Hirschberg & Nasr (*J. Chem. Inf. Model.* 2008, `doi:10.1021/ci800076s`); Nasr, Hirschberg & Baldi (*J. Chem. Inf. Model.* 2010, `doi:10.1021/ci100132g`); Kristensen, Nielsen & Pedersen (*Algorithms Mol. Biol.* 2010, `doi:10.1186/1748-7188-5-9`).

This repository contributes the systems implementation and formal verification of:
1. **Contiguous narrow XOR-fold planes** (`16 B` `bal128` or `32 B` `bal256` stage 1 → `64 B` `bal512` stage 2 → `256 B` full row) stored as separate aligned arrays in a popcount-sorted arena;
2. **Exact per-bin integer `imin_for` / `dmax` filtering** with 16-row SIMD stage-1 reductions (ARM64 NEON `vcntq_u8` + `vpaddq_u8` tree; x86-64 AVX2 `vpshufb` LUT + `vpsadbw`, portable `-march=x86-64-v3`, no AVX-512 required);
3. **Monotonic shared progressive top-$k$ threshold** across OpenMP threads with reduced-team-safe merging (`for (int i = 0; i < team; i++)`, zero-initialized per-thread counts/stats) and explicit `OverflowError` on threshold buffer cap overflow (even under `python3 -O`);
4. **Pure-core Lean 4.37.0 formal verification** (zero imports beyond `Init`, zero `sorry`, zero `native_decide`, zero custom axioms):
   - `lean/CertifiedTanimoto.lean` — 18 theorems proving **Lean-verified soundness (zero false negatives)** for Swamidass–Baldi popcount bounds, `imin_for`/`dmax`, arbitrary-partition XOR-fold lower bounds, two-stage multi-plane cascades, SIMD `u8` wraparound conservativeness, and progressive shared-threshold top-$k$ + disjoint parallel OpenMP merge;
   - `lean/CertifiedTanimotoGrounding.lean` — 21 definition-grounding & concrete non-trivial pruning witness theorems pinning core definitions against degenerate stubs (pruning efficiency itself is established empirically by measured survivor fractions, not by the soundness theorems alone);
   - `lean/CertifiedTanimotoPlaneContract.lean` — 18 all-width & all-size contract theorems pinning `planePass`, `cascade2Accept`, `fiberCount`, `binBound`, `unionCnt`, `finXor`/`finAnd`, `InExactTopK`, `SafeThreshold`, `concatSlices`, and `maxScore` across every dimension, including constructive non-trivial rejection at `2048 → 128` and `2048 → 256` (**57 theorems total**).

## Scoped Limitations

- **2048-bit binary fingerprints only:** `src/tani.c` and `src/x86/tani_x86.c` hardcode `W = 32` (`2048` bits = `256` B/row) and `CW = 8` (`64` B stage-2 plane). Other bit widths and count fingerprints are out of scope.
- **Single-query RAM-resident search:** Batched arena-vs-arena search is not modeled.
- **Memory overhead:** `+31.25%` (`80 B` per `256 B` row) for `16 B + 64 B` planes; `+37.5%` (`96 B`) for `32 B + 64 B`; `+43.75%` (`112 B`) if both first-stage widths coexist for adaptive width selection.
- **Direct `chemfp` scope:** Direct comparisons against `chemfp 5.2` are strictly bounded to `<= 50,000` fingerprints under the free Base License v1.3 (cache-resident regime); full 2.47M-row benchmarks compare against exact BitBound (`bb`) and `FPSim2 0.7.5`.

## Repository Layout

| Path | Description |
|---|---|
| `src/tani.c` | ARM64 NEON (and portable scalar) exact engine (`c4165d73...`, reduced-team OpenMP fix) |
| `src/x86/tani_x86.c` | x86-64 AVX2 exact engine (`ff4d457d...`, reduced-team OpenMP fix) |
| `src/tanilib.py` | Arena, LPT-balanced partitions, ctypes bindings (`d68518c6...`, explicit `OverflowError` cap guard) |
| `src/ref.c`, `src/exactref.py` | Independent scalar brute-force oracle & exact integer/`Fraction` ranker |
| `src/edge.c` | Optional standalone ARM64 C driver |
| `lean/CertifiedTanimoto.lean` | Pure-core Lean 4.37.0 soundness proof (18 theorems, zero false negatives, 0 `sorry`, standard axioms only) |
| `lean/CertifiedTanimotoGrounding.lean` | Companion definition-grounding & non-trivial pruning witnesses (21 theorems, imports `CertifiedTanimoto`) |
| `lean/CertifiedTanimotoPlaneContract.lean` | All-width & all-size contract theorems (18 theorems, imports `CertifiedTanimoto`) |
| `lean/check.sh` | Reproducible Lean 4.37.0 checker compiling all 3 modules in import order (57 theorems) |
| `selector/width.py` | Held-out 16 B vs 32 B width-selector protocol & all-in break-even accounting |
| `data/` | ChEMBL 35 download, RDKit fingerprint generation, split indices & SHA-256 checksums |
| `bench/` | Paired, interleaved benchmark & exactness verification harness |
| `tests/` | `test_cap_boundary.py` (16/16 cap-overflow regression, normal & `-O`) and `test_exact_synthetic.py` (reduced-team OpenMP exactness) |
| `build_x86.sh`, `build_arm64.sh`, `run_paired.sh` | Build and reproduction scripts |

## Quick Self-Test (No ChEMBL Download Required)

```bash
python3 -I -B tests/test_cap_boundary.py
python3 -I -B -O tests/test_cap_boundary.py
bash build_x86.sh ./lib   # or build_arm64.sh on aarch64
python3 -I -B tests/test_exact_synthetic.py ./lib
# Optional Lean 4.37.0 verification of all 3 modules in import order (57 theorems):
bash lean/check.sh
```
