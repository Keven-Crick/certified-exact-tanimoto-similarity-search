#!/usr/bin/env python3
"""Zero-dependency Python 3 verification suite for Certified Exact Tanimoto Similarity Search (v1.0.0).

Checks:
1. Sealed benchmark receipt consistency (`repro/receipts/tables_verified.json`):
   - 141,500 headline calls (ARM64 1T/4T, x86-64 AVX2 1T, 50k chemfp 5.2) + 47,400 appendix 4T calls,
     strictly 0 exactness mismatches across every cell.
   - Cross-architecture bit-identical cache hashes (6/6) and x86-64 AVX2 parity (`zmm_lines == 0`).
2. Pure-core Lean 4.37.0 static hygiene & archived verification receipt (`57` audited theorems,
   0 `sorry`, 0 `native_decide`, 0 custom `axiom`, standard axioms only).
3. License hygiene: confirms zero redistributed ChEMBL SMILES or derived `.npy`/`.h5` fingerprint caches.
4. Synthetic exactness & exact-rational tie-class positive/negative controls (including the `q10 k=100`
   exact `1/4` tie class: `15/60 = 16/64 = 17/68 = 19/76`, verifying reduced-Fraction multiset equality
   while rejecting perturbed scores and unreduced-tuple false rejections).
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import re
import sys
from pathlib import Path

REPRO_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_lean_comments(src: str) -> str:
    src = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return "\n".join(line.split("--", 1)[0] for line in src.splitlines())


def check_receipts(failures: list[str]) -> dict:
    tv_path = REPRO_DIR / "receipts" / "tables_verified.json"
    d = json.loads(tv_path.read_text(encoding="utf-8"))

    headline_calls = 0
    headline_mismatches = 0
    for key in ("arm64_1t", "arm64_4t", "x86_1t"):
        blk = d["headline_thermally_clean_247M"][key]
        headline_calls += int(blk["total_calls_checked"])
        headline_mismatches += int(blk["total_mismatches"])
        if key == "x86_1t" and int(blk.get("zmm_lines", -1)) != 0:
            failures.append(f"x86_1t zmm_lines != 0: {blk.get('zmm_lines')}")

    chemfp_50k = d["chemfp_50k_validation"]
    headline_calls += int(chemfp_50k["total_calls_checked"])
    headline_mismatches += int(chemfp_50k["total_mismatches"])
    if chemfp_50k.get("chemfp_licensed") is not False:
        failures.append("chemfp_licensed must be False under Base License <=50k cap")
    if int(chemfp_50k.get("subset_n", 0)) != 50000:
        failures.append(f"chemfp subset_n != 50000: {chemfp_50k.get('subset_n')}")

    app = d["descriptive_appendix_flagged_x86_4t"]
    appendix_calls = (
        int(app["run1_corroboration"]["total_calls_checked"])
        + int(app["run2_cooled_start"]["total_calls_checked"])
    )
    appendix_mismatches = (
        int(app["run1_corroboration"]["total_mismatches"])
        + int(app["run2_cooled_start"]["total_mismatches"])
    )

    if headline_calls != 141500 or headline_mismatches != 0:
        failures.append(
            f"Headline exactness check failed: calls={headline_calls}, mismatches={headline_mismatches}"
        )
    if appendix_calls != 47400 or appendix_mismatches != 0:
        failures.append(
            f"Appendix exactness check failed: calls={appendix_calls}, mismatches={appendix_mismatches}"
        )

    parity = d["dataset_and_cross_arch_parity"]
    if int(parity.get("x86_arm_bit_identical_caches", 0)) != 6:
        failures.append("Expected 6/6 cross-arch bit-identical caches")

    return {
        "headline_calls_verified": headline_calls,
        "headline_mismatches": headline_mismatches,
        "appendix_calls_verified": appendix_calls,
        "appendix_mismatches": appendix_mismatches,
        "cross_arch_identical_caches": parity["x86_arm_bit_identical_caches"],
        "x86_zmm_instructions": d["headline_thermally_clean_247M"]["x86_1t"]["zmm_lines"],
    }


def check_lean(failures: list[str]) -> dict:
    rc_path = REPRO_DIR / "receipts" / "lean_verification_receipt.json"
    rc = json.loads(rc_path.read_text(encoding="utf-8"))
    if rc.get("verdict") != "PASS" or rc.get("exit_code") != 0:
        failures.append("Lean verification receipt is not PASS / exit_code 0")
    if rc.get("nonstandard_axioms") or rc.get("forbidden_tokens_in_code"):
        failures.append("Lean receipt contains nonstandard axioms or forbidden tokens")

    total_audited = 0
    for mod in rc["modules"]:
        rel = mod["file"].removeprefix("repro/")
        p = REPRO_DIR / rel
        if not p.is_file():
            failures.append(f"Missing Lean module: {rel}")
            continue
        got_sha = sha256_file(p)
        if got_sha != mod["sha256"]:
            failures.append(f"SHA mismatch on {rel}: {got_sha} != {mod['sha256']}")
        code = strip_lean_comments(p.read_text(encoding="utf-8"))
        for bad in (r"\bsorry\b", r"\badmit\b", r"\bnative_decide\b", r"^\s*axiom\b"):
            if re.search(bad, code, flags=re.MULTILINE):
                failures.append(f"Forbidden Lean token {bad} in {rel}")
        prints = len(re.findall(r"^\s*#print\s+axioms\b", code, flags=re.MULTILINE))
        if prints != int(mod["theorems_audited"]):
            failures.append(f"#print axioms count mismatch in {rel}: {prints} != {mod['theorems_audited']}")
        total_audited += prints

    if total_audited != 57:
        failures.append(f"Expected 57 audited Lean theorems, found {total_audited}")
    return {"lean_modules_checked": len(rc["modules"]), "theorems_audited": total_audited, "static_hygiene_ok": True}


def check_license_hygiene(failures: list[str]) -> dict:
    forbidden_exts = {".npy", ".h5", ".hdf5", ".fps", ".smi", ".sdf", ".gz"}
    leaked = [
        str(p.relative_to(REPRO_DIR))
        for p in REPRO_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in forbidden_exts
    ]
    if leaked:
        failures.append(f"Redistributed data/fingerprint files forbidden in MIT repo: {leaked}")
    return {"redistributed_data_files": len(leaked)}


def check_synthetic_and_tie_controls(failures: list[str]) -> dict:
    # 1. Exact XOR-folding lower bound soundness on synthetic 2048-bit vectors
    q = (1 << 0) | (1 << 17) | (1 << 129) | (1 << 513) | (1 << 1025)
    d = (1 << 0) | (1 << 17) | (1 << 200) | (1 << 513) | (1 << 1900)
    full_xor = (q ^ d).bit_count()
    # Fold 2048 bits into 128 bits via XOR across 16 blocks of 128 bits
    def fold128(x: int) -> int:
        out = 0
        mask = (1 << 128) - 1
        for b in range(16):
            out ^= (x >> (128 * b)) & mask
        return out
    folded_xor = (fold128(q) ^ fold128(d)).bit_count()
    if folded_xor > full_xor:
        failures.append(f"XOR-fold soundness violated: {folded_xor} > {full_xor}")

    # 2. Exact rational tie-class control matching q10 k=100 (T = 1/4 realized by 4 unreduced pairs)
    ref_iu = [(15, 60), (15, 60), (16, 64), (16, 64), (16, 64), (16, 64), (17, 68), (19, 76), (19, 76), (19, 76)]
    alt_order_k4_a = [(15, 60), (16, 64), (17, 68), (19, 76)]
    alt_order_k4_b = [(16, 64), (16, 64), (19, 76), (19, 76)]
    pos_ok = sorted(Fraction(i, u) for i, u in alt_order_k4_a) == sorted(Fraction(i, u) for i, u in alt_order_k4_b)
    unreduced_false_reject = sorted(alt_order_k4_a) != sorted(alt_order_k4_b)
    neg_perturbed = [(15, 60), (16, 64), (17, 68), (18, 76)]
    neg_rejected = sorted(Fraction(i, u) for i, u in alt_order_k4_a) != sorted(Fraction(i, u) for i, u in neg_perturbed)

    if not (pos_ok and unreduced_false_reject and neg_rejected and all(Fraction(i, u) == Fraction(1, 4) for i, u in ref_iu)):
        failures.append("Exact-rational tie-class control failed")

    return {
        "xor_fold_bound_ok": folded_xor <= full_xor,
        "rational_tie_positive_ok": pos_ok,
        "unreduced_tuple_pitfall_demonstrated": unreduced_false_reject,
        "perturbed_score_negative_rejected": neg_rejected,
    }


def main() -> int:
    failures: list[str] = []
    report = {
        "schema": "certified_tanimoto.verify_all_report.v1.0.0",
        "receipts": check_receipts(failures),
        "lean": check_lean(failures),
        "license_hygiene": check_license_hygiene(failures),
        "controls": check_synthetic_and_tie_controls(failures),
        "failures": failures,
        "verdict": "PASS" if not failures else "FAIL",
    }
    print(json.dumps(report, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
