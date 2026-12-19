# Certified Exact Tanimoto Similarity Search

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25377407.svg)](https://doi.org/10.5281/zenodo.25377407) · **Zenodo (PDF + archive):** [10.5281/zenodo.25377407](https://zenodo.org/records/25377407) (Concept DOI: [10.5281/zenodo.25377406](https://doi.org/10.5281/zenodo.25377406)) · **Writeup:** [kevencrick.com/p/certified-exact-tanimoto-similarity-search/](https://kevencrick.com/p/certified-exact-tanimoto-similarity-search/)

- **Author:** Keven Crick (Independent Researcher, `kevencrick@icloud.com`, ORCID: [0009-0005-1705-5205](https://orcid.org/0009-0005-1705-5205))
- **Version:** `v1.0.0` (December 2026)
- **License:** MIT License (see `LICENSE`; zero ChEMBL structures or derived fingerprints are redistributed, see `repro/DATA-LICENSES.md`)
- **Manuscript:** `latex/main.pdf` (sources in `latex/main.tex`, `latex/references.bib`, `latex/main.bbl`)
- **Code, Proofs & Reproducibility:** `repro/` — C/SIMD kernels (`src/tani.c` ARM64 NEON, `src/x86/tani_x86.c` x86-64 AVX2), independent scalar C and exact Python rational references (`src/ref.c`, `src/exactref.py`), pure-core Lean `4.37.0` formal verification (`57` audited theorems across `3` modules, zero `Mathlib`, zero `sorry`, zero `native_decide`, standard axioms only), benchmark harnesses, and sealed receipt verification (`repro/verify_all.py`).

---

## Key Verified Results Summary

| Benchmark Scope | Regime / Control | Best Certified Speedup | Exactness (`0` Mismatches) | Notes & Negative Results |
|---|---|---:|---:|---|
| **ARM64 NEON 1T** (`Cortex-X925`, `2.47M`) | `morgan2048` / `murcko` (`T>=0.7`, `k=1,10,100`) | `15.14×` (`T>=0.7`), `11.28×` (`k=10`), `6.71×` (`k=100`, 32B) | `18,900 / 18,900` | `rdk2048` dense slowdown: `0.64×` (`T>=0.7`), `0.91×` (`k=100`) |
| **ARM64 NEON 4T** (`Cortex-X925`, `2.47M`) | `morgan2048` / `murcko` (`T>=0.7`, `k=1,10,100`) | `9.52×` (`T>=0.7`), `7.69×` (`k=10`), `5.12×` (`k=100`, 32B) | `18,900 / 18,900` | `rdk2048` dense slowdown: `0.65×` (`T>=0.7`), `0.93×` (`k=10`), `0.62×` (`k=100`) |
| **x86-64 AVX2 1T** (`Zen 4`, `zmm=0`, `2.47M`) | `morgan2048` / `murcko` (`T>=0.7`, `k=1,10,100`) | `13.53×` (`k=1`), `12.67×` (`T>=0.7`), `10.60×` (`k=10`), `6.01×` (`k=100`, 32B) | `23,700 / 23,700` | `rdk2048` dense slowdown: `0.36×` (`T>=0.7`), `1.00×` (`k=10`), `0.84×` (`k=100`); `4T` thermally flagged (Appendix A) |
| **x86-64 AVX2 50k vs `chemfp 5.2`** (`zmm=0`) | `warm200` / `cold200` (`1T` & `4T`) | `6.22×` (`warm 1T T>=0.7`), `3.79×` (`warm 1T k=10`, 32B) | `80,000 / 80,000` | `cold200 4T` slowdown: `0.84×` (`k=10` 16B), `0.68–0.70×` (`k=100`) due to OpenMP wake-up overhead |
| **Lean `4.37.0` Formal Certification** | `lean/check.sh` (`Init` only) | `57 / 57` audited theorems PASS | `0 sorry`, `0` custom axioms | Proves **soundness (zero false negatives)** + all-width/all-size grounding contracts (`maxScore_ge_both`) |

---

## Additional Related Work

- **Peng et al.**, *Optimizing FPGA-based Accelerator Design for Large-Scale Molecular Similarity Search* (ICCAD 2021, [`arXiv:2109.06355`](https://arxiv.org/abs/2109.06355)): FPGA-based large-scale molecular similarity search using BitBound pruning with lossy bitwise-OR modulo fingerprint folding and a two-stage shortlist (approximate search for folding levels `m >= 2`: Table I reports `99.3%`–`31.7%` Top-20 recall for `m = 2`–`32`; only unfolded `m = 1` is `100%` exact).
- **Haque, Pande & Walters**, *Anatomy of High-Performance 2D Similarity Calculations*, J. Chem. Inf. Model. 51(9), 2011 ([`doi:10.1021/ci200235e`](https://doi.org/10.1021/ci200235e)): high-performance 2D similarity kernels including SIMD popcount.
- **Nasr, Hirschberg & Baldi** (J. Chem. Inf. Model. 50(8), 2010, [`doi:10.1021/ci100132g`](https://doi.org/10.1021/ci100132g)) use hashed mod-`M` count signatures, not XOR folding; XOR-fold lower bounds are due to Baldi, Hirschberg & Nasr (2008).

Priority is unassessed.

## One-Command Offline Verification

```sh
# 1. Verify cryptographic integrity of the release and repro tree:
sha256sum --strict -c SHA256SUMS
(cd repro && sha256sum --strict -c SHA256SUMS)

# 2. Run zero-dependency Python 3 receipt, Lean hygiene, license & rational-tie verification (< 1 s):
python3 -IB repro/verify_all.py

# 3. Optional live Lean 4.37.0 replay (57 audited theorems, ~5 s, zero Mathlib):
LEAN=/path/to/lean-4.37.0/bin/lean bash repro/lean/check.sh

# 4. Optional local C/SIMD build & synthetic exactness suite (144/144 synthetic + 8/8 cap boundary):
bash repro/build_x86.sh   # or bash repro/build_arm64.sh
python3 -IB repro/tests/test_exact_synthetic.py
python3 -IB repro/tests/test_cap_boundary.py
```

### Reproducing the ChEMBL 35 Corpus (External Download)
No ChEMBL 35 molecules or derived fingerprints are redistributed in this MIT archive (ChEMBL 35 is licensed CC BY-SA 3.0 Unported, DOI `10.6019/CHEMBL.database.35`). Use `repro/data/download_chembl.sh`, `repro/data/make_fps.py`, and `repro/data/verify_data.py` to reconstruct all 6 bit-identical numerical caches deterministically from EMBL-EBI.
