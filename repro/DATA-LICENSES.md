# Data and Third-Party Licenses

The source code in this repository is released under the MIT License (`LICENSE`).
No ChEMBL chemical structures or derived fingerprints are shipped in this repository:
`data/download_chembl.sh` fetches the public release directly from EMBL-EBI and verifies
its SHA-256 digest, and `data/make_fps.py` derives fingerprints locally.
`data/split_rows.npz` stores only integer row indices into the locally derived table.

## Public Dataset

| Item | Source | License | Verification / Attribution |
|---|---|---|---|
| ChEMBL 35 `chembl_35_chemreps.txt.gz` | EMBL-EBI, `https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_35/` | **CC BY-SA 3.0 Unported** | Release DOI: `10.6019/CHEMBL.database.35`; SHA-256 `bb7835f5cd7ce2d7206d4e4596bc58bf0108eb1e1ac159e00ff0c120b9cc3f64`. Attribution: ChEMBL (EMBL-EBI), release `chembl_35`; Zdrazil et al., *Nucleic Acids Research* (2024), `doi:10.1093/nar/gkad1004`. |
| Derived 2048-bit fingerprints (`.npy`) | Generated locally with RDKit from ChEMBL 35 | ShareAlike adaptation of CC BY-SA 3.0 data if redistributed | Not shipped in this repository. |

## Runtime Software Dependencies (Pinned, Not Vendored)

| Package | Version | License | Role |
|---|---|---|---|
| RDKit | `2026.9.3` | BSD-3-Clause | 2048-bit Morgan r2 & RDKit Topological fingerprints |
| NumPy | `2.2.6` | BSD-3-Clause | Array layout & benchmark harness |
| FPSim2 | `0.7.5` | MIT | Optional exact open-source baseline |
| PyTables | `3.11.1` | BSD-3-Clause | FPSim2 HDF5 backend |
| GCC + `libgomp` | `13.3.0` | GPL-3.0 with GCC Runtime Library Exception | Compiles C/OpenMP shared libraries |
| Lean 4 (optional) | `4.37.0` | Apache-2.0 | Machine-checks `lean/CertifiedTanimoto.lean` |

## Optional `chemfp` Comparison (Not Required or Vendored)

Direct 50,000-row validation against `chemfp 5.2` (Dalke, *J. Cheminform.* 2019, `doi:10.1186/s13321-019-0398-8`)
uses the no-cost **Chemfp Base License Agreement v1.3** (proprietary; in-memory arenas capped at 50,000 fingerprints,
no redistribution, no key circumvention). `chemfp` is never vendored, imported, or required by this package.
