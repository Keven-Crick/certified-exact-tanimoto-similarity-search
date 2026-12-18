"""ChEMBL 35 SMILES -> 2048-bit Morgan r2 (RDKit) fingerprints, held-out query split, FPSim2 h5.

Outputs in WORK (default ./work):
  fps_all.npy     uint64 [N_all, 32]  little-endian packing: bit b is word b//64, bit b%64
  ids_all.txt     ChEMBL ids, same order (unparsable SMILES dropped, count logged)
  split.npz       q_rows (held-out query rows), db_rows (database rows, ascending)
  fpsim2_db.h5    FPSim2 table built from the db rows with FPSim2's own schema and sort_db_file
"""
import argparse, gzip, json, os, sys, time
import numpy as np
from multiprocessing import Pool

NBITS = 2048


def _fp_chunk(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    out = np.zeros((len(smiles), NBITS // 64), dtype=np.uint64)
    ok = np.zeros(len(smiles), dtype=bool)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        bits = gen.GetFingerprintAsNumPy(m).astype(np.uint8)
        out[i] = np.packbits(bits, bitorder="little").view("<u8")
        ok[i] = True
    return out, ok


def make_fps(src, work, procs):
    ids, smis = [], []
    with gzip.open(src, "rt") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2 and p[1]:
                ids.append(p[0]); smis.append(p[1])
    n = len(smis)
    step = 5000
    chunks = [smis[i:i + step] for i in range(0, n, step)]
    t0 = time.time()
    fps, oks = [], []
    with Pool(procs) as pool:
        for j, (fp, ok) in enumerate(pool.imap(_fp_chunk, chunks)):
            fps.append(fp); oks.append(ok)
            if j % 50 == 0:
                print(f"  {j * step}/{n} {time.time() - t0:.0f}s", flush=True)
    fps = np.concatenate(fps); ok = np.concatenate(oks)
    fps = fps[ok]
    ids = [i for i, k in zip(ids, ok) if k]
    np.save(os.path.join(work, "fps_all.npy"), fps)
    with open(os.path.join(work, "ids_all.txt"), "w") as f:
        f.write("\n".join(ids) + "\n")
    stats = dict(smiles_rows=n, parsed=int(ok.sum()), failed=int(n - ok.sum()), seconds=round(time.time() - t0, 1))
    print(json.dumps(stats))
    return fps, stats


def popcount_rows(fps):
    return np.bitwise_count(fps).sum(1, dtype=np.int64)


def split(fps, work, nq, ndev, nadv, seed):
    """Held out of the database: nq test queries and ndev tuning queries (random, nonempty), plus the nadv densest
    remaining molecules (adversarial 'densest real' class)."""
    rng = np.random.default_rng(seed)
    pc = popcount_rows(fps)
    cand = np.flatnonzero(pc > 0)
    pick = rng.choice(cand, nq + ndev, replace=False)
    q_rows, dev_rows = np.sort(pick[:nq]), np.sort(pick[nq:])
    mask = np.ones(len(fps), bool); mask[pick] = False
    rest = np.flatnonzero(mask)
    adv_rows = rest[np.argsort(-pc[rest], kind="stable")[:nadv]]
    mask[adv_rows] = False
    db_rows = np.flatnonzero(mask)
    np.savez(os.path.join(work, "split.npz"), q_rows=q_rows, dev_rows=dev_rows, adv_rows=adv_rows, db_rows=db_rows)
    return q_rows, db_rows


def fpsim2_db(fps, db_rows, work):
    """FPSim2 h5 from our bits, using FPSim2's schema + sort. Query mapping checked in bench via ExplicitBitVect."""
    import tables as tb, rdkit, FPSim2
    from FPSim2.io.backends.pytables import create_schema, sort_db_file
    from FPSim2.io.chem import process_fp
    from rdkit import DataStructs
    # learn FPSim2's word/bit mapping from ExplicitBitVect and apply it to the whole table
    perm = np.zeros(NBITS, dtype=np.int64)
    for b in range(NBITS):
        v = DataStructs.ExplicitBitVect(NBITS); v.SetBit(b)
        words = np.array(process_fp(v, 0)[1:-1], dtype=np.uint64)
        w = int(np.flatnonzero(words)[0]); bit = int(words[w]).bit_length() - 1
        perm[b] = w * 64 + bit
    fwords = np.empty((len(db_rows), NBITS // 64), dtype=np.uint64)
    for s in range(0, len(db_rows), 100000):
        bits = np.unpackbits(fps[db_rows[s:s + 100000]].view(np.uint8), axis=1, bitorder="little")
        fbits = np.zeros_like(bits); fbits[:, perm] = bits
        fwords[s:s + 100000] = np.packbits(fbits, axis=1, bitorder="little").view("<u8")
    pc = popcount_rows(fps[db_rows])
    fn = os.path.join(work, "fpsim2_db.h5")
    params = {"radius": 2, "fpSize": NBITS, "countSimulation": False, "includeChirality": False,
              "useBondTypes": True, "onlyNonzeroInvariants": False, "includeRingMembership": True,
              "includeRedundantEnvironments": False}
    filters = tb.Filters(complib="blosc2", complevel=9, fletcher32=False)
    with tb.open_file(fn, mode="w") as f:
        t = f.create_table(f.root, "fps", create_schema(NBITS), "Table storing fps", filters=filters)
        rec = np.zeros(len(db_rows), dtype=t.dtype)
        rec["fp_id"] = np.arange(len(db_rows))  # fp_id = our db index (original order)
        for i in range(32):
            rec[f"f{i + 1}"] = fwords[:, i]
        rec["popcnt"] = pc
        t.append(rec)
        t.cols.popcnt.create_index(kind="full")
        c = f.create_vlarray(f.root, "config", atom=tb.ObjectAtom())
        for x in ("Morgan", params, rdkit.__version__, FPSim2.__version__):
            c.append(x)
    sort_db_file(fn)
    print("fpsim2 db", fn, len(db_rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/chembl_35_chemreps.txt.gz")
    ap.add_argument("--work", default="work")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--nq", type=int, default=1000)
    ap.add_argument("--ndev", type=int, default=100)
    ap.add_argument("--nadv", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261213)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    fpath = os.path.join(a.work, "fps_all.npy")
    if os.path.exists(fpath):
        fps = np.load(fpath)
    else:
        fps, _ = make_fps(a.src, a.work, a.procs)
    q_rows, db_rows = split(fps, a.work, a.nq, a.ndev, a.nadv, a.seed)
    print("N_all", len(fps), "queries", len(q_rows), "db", len(db_rows))
    if not os.path.exists(os.path.join(a.work, "fpsim2_db.h5")):
        fpsim2_db(fps, db_rows, a.work)
