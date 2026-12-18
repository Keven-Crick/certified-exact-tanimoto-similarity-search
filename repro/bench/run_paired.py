"""Paired, interleaved single-query benchmark of the certified cascade against BitBound (and FPSim2), exact on every call.

For each held-out query: the exact reference once (independent scalar brute force in libref.so, then integer/Fraction
ranking in exactref.py); then per (threads, k or T) every engine in a fresh random order, round-robin over --reps
repetitions. Engines:
  v2_128_512   16 B bal128 XOR plane -> 64 B bal512 plane -> 256 B row (the decision engine)
  v2_256_512   32 B first stage (use for k >= 100 or expected T_k < 0.5)
  bb[_*]       BitBound scan of the 256 B rows (chemfp's published strategy), one entry per --bb build
  fpsim2       FPSim2 0.7.5 on the same bits (optional; skipped for the empty query)
Every call of every repetition is checked: our engines must return exactly the reference's ordered top-k (ties by id)
or threshold set; FPSim2 must return the reference's float32 score multiset (top-k) or id set (threshold).
One JSONL row per (query, mode, threads, k, engine) with the raw ns of every repetition.
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import tanilib as T
import exactref as X
import copy, ctypes as C

ap = argparse.ArgumentParser()
ap.add_argument("work"); ap.add_argument("out")
ap.add_argument("--v2-lib", required=True)
ap.add_argument("--ref-lib", required=True)
ap.add_argument("--bb", required=True, help="comma list name=lib.so:prefetch_rows, e.g. bb_lut=lib/x.so:32,bb_pc=lib/y.so:8")
ap.add_argument("--threads", default="1,4")
ap.add_argument("--ks", default="10")
ap.add_argument("--thr", default="")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--nq", type=int, default=1000)
ap.add_argument("--stride", type=int, default=1, help="5 = the reviewer's 200 queries t0, t5, ..., t995")
ap.add_argument("--fb", type=int, default=60)
ap.add_argument("--no-fpsim2", action="store_true")
a = ap.parse_args()
log = lambda s: print(s, file=sys.stderr, flush=True)

t0 = time.time()
lib = T.load_lib(a.v2_lib)
fps_all = np.load(os.path.join(a.work, "fps_all.npy"))
sp = np.load(os.path.join(a.work, "split.npz"))
ar = T.Arena(fps_all[sp["db_rows"]], lib, 4)
ar.add_coarse("bal512"); ar.add_plane("bal128", 2); ar.add_plane("bal256", 4)
qi = list(range(0, len(sp["q_rows"]), a.stride))[:a.nq]
Q = T.aligned((len(qi), T.W), np.uint64); Q[:] = fps_all[sp["q_rows"][qi]]
del fps_all
QC = {k: ar.qcoarse(k, Q) for k in ("bal128", "bal256", "bal512")}
REF = C.CDLL(a.ref_lib); REF.brute_I.argtypes = [C.c_void_p, C.c_int64, C.c_void_p, C.c_void_p, C.c_int]
BB = {}
for spec in a.bb.split(","):
    name, rest = spec.split("="); path, pf = rest.rsplit(":", 1)
    view = copy.copy(ar); view.L = T.load_lib(path)   # same arrays, baseline kernel build
    BB[name] = (view, int(pf))
plane_mb = sum(ar.coarse[k].nbytes for k in ("bal128", "bal512")) / 1e6
log(f"arena n={ar.n} full={ar.full.nbytes / 1e6:.0f} MB planes 16B+64B={plane_mb:.0f} MB "
    f"(+{100 * plane_mb / (ar.full.nbytes / 1e6):.2f}%) setup {time.time() - t0:.1f}s")

fe = None
if not a.no_fpsim2:
    from FPSim2 import FPSim2Engine
    from rdkit import DataStructs
    fe = FPSim2Engine(os.path.join(a.work, "fpsim2_db.h5"))
    EBV = []
    for q in Q:
        v = DataStructs.ExplicitBitVect(T.NB); v.SetBitsFromList(np.flatnonzero(np.unpackbits(q.view(np.uint8), bitorder="little")).tolist())
        EBV.append(v)


def ref_IU(q):
    Iv = np.empty(ar.n, np.uint16)
    REF.brute_I(ar.full.ctypes.data, ar.n, q.ctypes.data, Iv.ctypes.data, 4)
    I = Iv.astype(np.int64)
    return I, int(T.popcount(q)) + ar.pc - I


def fps_ok_topk(r, ref):
    got = np.sort(np.asarray(r["coeff"], np.float32))[::-1]
    want = np.array([np.float32(x[1]) / np.float32(x[2]) if x[2] else 0 for x in ref], np.float32)
    return bool(np.array_equal(got, want))


threads = [int(x) for x in a.threads.split(",")]
ks = [int(x) for x in a.ks.split(",")] if a.ks else []
thrs = [tuple(map(int, x.split("/"))) for x in a.thr.split(",")] if a.thr else []
rng = np.random.default_rng(12345)
f = open(a.out, "w")
f.write(json.dumps(dict(meta=True, n=ar.n, nq=len(qi), stride=a.stride, threads=threads, ks=ks, thrs=thrs, reps=a.reps,
                        v2_lib=os.path.basename(a.v2_lib), bb={k: [os.path.basename(a.bb.split(k + "=")[1].split(":")[0]), v[1]] for k, v in BB.items()},
                        fpsim2=fe is not None, fb=a.fb, plane_bytes_pct=100 * plane_mb / (ar.full.nbytes / 1e6),
                        omp=os.environ.get("OMP_WAIT_POLICY"), affinity=sorted(os.sched_getaffinity(0)), start=time.time())) + "\n")
ts = time.time()
for j, i in enumerate(qi):
    q = Q[j]; name = f"t{i}"; qc = {k: QC[k][j] for k in QC}
    I, U = ref_IU(q); a_pc = int(T.popcount(q))
    refs = {k: X.topk(I, U, ar.ids, k) for k in sorted(set(ks) | {10})}
    T10 = float(X.kth_value(refs[10]))
    rth = {t: X.thresh(I, U, ar.ids, *t) for t in thrs}
    for P in threads:
        jobs = []
        for k in ks:
            eng = {"v2_128_512": lambda k=k: ar.topk2(q, qc, k, P, "bal128", "bal512", 0, 0, a.fb),
                   "v2_256_512": lambda k=k: ar.topk2(q, qc, k, P, "bal256", "bal512", 0, 0, a.fb)}
            for name_b, (A, pf) in BB.items():
                eng[name_b] = (lambda k=k, A=A, pf=pf: A.topk(q, None, k, P, 0, pf=pf))
            if fe is not None and a_pc > 0:
                eng["fpsim2"] = lambda k=k: fe.top_k(EBV[j], k, 0.0, n_workers=P)
            jobs.append(("topk", k, eng, refs[k]))
        for t in thrs:
            eng = {"v2_128_512": lambda t=t: ar.thresh2(q, qc, t[0], t[1], P, "bal128", "bal512"),
                   "v2_256_512": lambda t=t: ar.thresh2(q, qc, t[0], t[1], P, "bal256", "bal512")}
            for name_b, (A, pf) in BB.items():
                eng[name_b] = (lambda t=t, A=A: A.thresh(q, None, t[0], t[1], P, 0))
            if fe is not None and a_pc > 0:
                eng["fpsim2"] = lambda t=t: fe.similarity(EBV[j], t[0] / t[1], n_workers=P)
            jobs.append(("thr", f"{t[0]}/{t[1]}", eng, rth[t]))
        for mode, kk, eng, rf in jobs:
            times = {e: [] for e in eng}; chk = {e: [] for e in eng}; st = {}
            for r in range(a.reps):
                for e in rng.permutation(list(eng)):
                    t1 = time.perf_counter_ns(); out = eng[e](); dt = time.perf_counter_ns() - t1
                    times[e].append(dt)
                    if e == "fpsim2":
                        ok = fps_ok_topk(out, rf) if mode == "topk" else sorted(int(x) for x in out["mol_id"]) == sorted(x[0] for x in rf)
                    else:
                        h = out[0]
                        ok = h == rf if mode == "topk" else (len(set(h)) == len(h) and sorted(h) == rf)
                        st[e] = out[1]
                    chk[e].append(bool(ok))
            for e in eng:
                row = dict(q=name, a=a_pc, T10=round(T10, 6), mode=mode, k=kk, P=P, eng=e, ns=times[e],
                           exact=all(chk[e]), exact_reps=[int(sum(chk[e])), len(chk[e])], load1=os.getloadavg()[0])
                if e in st:
                    row["stage1_frac"] = float(st[e][0]) / ar.n; row["full_frac"] = float(st[e][1]) / ar.n
                    if e.startswith("v2"):
                        row["stage2_frac"] = float(st[e][4]) / ar.n
                if not row["exact"]:
                    log(f"MISMATCH {name} {mode} {kk} P={P} {e} {row['exact_reps']}")
                f.write(json.dumps(row) + "\n")
    f.flush()
    if j % 25 == 0:
        log(f"{j}/{len(qi)} {time.time() - ts:.0f}s")
f.write(json.dumps(dict(meta_end=True, seconds=time.time() - ts)) + "\n")
f.close()
