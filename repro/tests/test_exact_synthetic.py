#!/usr/bin/env python3
"""Synthetic exactness & reduced-team OpenMP test against independent brute-force oracle."""
import ctypes as C
import os
import subprocess
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import tanilib as T
import exactref as X


def make_synthetic(seed=20261218):
    rng = np.random.default_rng(seed)
    n_db = 4096
    # Mix of sparse, medium, dense, duplicates (ties), empty, and all-ones rows
    rows = np.zeros((n_db, T.W), dtype=np.uint64)
    for i in range(n_db - 10):
        density = [0.02, 0.05, 0.25, 0.50][i % 4]
        bits = (rng.random(T.NB) < density).astype(np.uint8)
        rows[i] = np.packbits(bits, bitorder="little").view("<u8")
    # Inject exact ties (duplicate rows)
    rows[100:120] = rows[0]
    rows[200:220] = rows[1]
    # Edge cases: empty rows & all-ones rows
    rows[-10:-5] = 0
    rows[-5:] = np.uint64(0xFFFFFFFFFFFFFFFF)

    q_list = [rows[0], rows[1], rows[2], rows[3], rows[-10], rows[-1]]
    for _ in range(10):
        bits = (rng.random(T.NB) < 0.10).astype(np.uint8)
        q_list.append(np.packbits(bits, bitorder="little").view("<u8"))
    Q = T.aligned((len(q_list), T.W), np.uint64)
    for j, q in enumerate(q_list):
        Q[j] = q
    return rows, Q


def run_worker(libdir: str) -> int:
    v2_path = os.path.join(libdir, "libtani_v2.so")
    ref_path = os.path.join(libdir, "libref.so")
    lib = T.load_lib(v2_path)
    REF = C.CDLL(ref_path)
    REF.brute_I.argtypes = [C.c_void_p, C.c_int64, C.c_void_p, C.c_void_p, C.c_int]

    db, Q = make_synthetic()
    ar = T.Arena(db, lib, 4)
    ar.add_coarse("bal512")
    ar.add_plane("bal128", 2)
    ar.add_plane("bal256", 4)
    QC = {k: ar.qcoarse(k, Q) for k in ("bal128", "bal256", "bal512")}

    calls = 0
    for j in range(len(Q)):
        q = Q[j]
        qc = {k: QC[k][j] for k in QC}
        Iv = np.empty(ar.n, dtype=np.uint16)
        REF.brute_I(ar.full.ctypes.data, ar.n, q.ctypes.data, Iv.ctypes.data, 4)
        I = Iv.astype(np.int64)
        U = int(T.popcount(q)) + ar.pc - I

        for k in (1, 10, 100):
            want = X.topk(I, U, ar.ids, k)
            for P in (1, 4):
                for got, _ in [
                    ar.topk(q, None, k, P, 0),
                    ar.topk(q, qc["bal512"], k, P, 1, "bal512", 0, 0, 60),
                    ar.topk2(q, qc, k, P, "bal128", "bal512", 0, 0, 60),
                    ar.topk2(q, qc, k, P, "bal256", "bal512", 0, 0, 60),
                ]:
                    calls += 1
                    assert got == want, f"topk mismatch q={j} k={k} P={P}: {got[:3]} != {want[:3]}"

        for ti, tu in ((7, 10), (4, 5)):
            want = X.thresh(I, U, ar.ids, ti, tu)
            for P in (1, 4):
                for got, _ in [
                    ar.thresh(q, None, ti, tu, P, 0),
                    ar.thresh(q, qc["bal512"], ti, tu, P, 1, "bal512"),
                    ar.thresh2(q, qc, ti, tu, P, "bal128", "bal512"),
                    ar.thresh2(q, qc, ti, tu, P, "bal256", "bal512"),
                ]:
                    calls += 1
                    assert got == want, f"thresh mismatch q={j} T={ti}/{tu} P={P}"

    lim = os.environ.get("OMP_THREAD_LIMIT", "unset")
    print(f"SYNTHETIC_EXACT_PASS lib={os.path.basename(v2_path)} OMP_THREAD_LIMIT={lim} calls={calls} mismatches=0")
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: test_exact_synthetic.py <libdir> [--worker]", file=sys.stderr)
        return 2
    libdir = sys.argv[1]
    if "--worker" in sys.argv[2:]:
        return run_worker(libdir)
    for lim in ("1", "2", "4"):
        env = dict(os.environ, OMP_THREAD_LIMIT=lim, OMP_WAIT_POLICY="passive")
        subprocess.run([sys.executable, "-B", __file__, libdir, "--worker"], env=env, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
