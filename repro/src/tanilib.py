"""Arena construction, coarse-plane partitions, ctypes wrapper and brute-force reference."""
import ctypes as C, os
import numpy as np

NB, W, CW = 2048, 32, 8
HERE = os.path.dirname(os.path.abspath(__file__))


def aligned(shape, dtype, align=4096):
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    buf = np.empty(n + align, dtype=np.uint8)
    o = (-buf.ctypes.data) % align
    return buf[o:o + n].view(dtype).reshape(shape)


def load_lib(path):
    L = C.CDLL(path)
    p = C.c_void_p
    L.tk_search.argtypes = [p, p, p, p, p, p, C.c_int, C.c_int, C.c_int, C.c_int64, C.c_int, C.c_int, C.c_int, p, p, p, p]
    L.tk_search.restype = C.c_int
    L.th_search.argtypes = [p, p, p, p, p, p, C.c_uint32, C.c_uint32, C.c_int, C.c_int, p, p, p, C.c_int64, p]
    L.th_search.restype = C.c_int
    L.tk_search2.argtypes = [p, p, C.c_int, p, p, p, p, p, p, C.c_int, C.c_int, C.c_int64, C.c_int, C.c_int, p, p, p, p]
    L.tk_search2.restype = C.c_int
    L.th_search2.argtypes = [p, p, C.c_int, p, p, p, p, p, p, C.c_uint32, C.c_uint32, C.c_int, p, p, p, C.c_int64, p]
    L.th_search2.restype = C.c_int
    L.brute_I.argtypes = [p, C.c_int64, p, p, C.c_int]
    L.coarse_D.argtypes = [p, C.c_int64, p, p, C.c_int]
    L.build_coarse.argtypes = [p, C.c_int64, p, p, C.c_int]
    return L


def popcount(a):
    return np.bitwise_count(a).sum(-1, dtype=np.int64)


def bit_freq(full):
    f = np.zeros(NB, np.int64)
    for s in range(0, len(full), 200000):
        f += np.unpackbits(full[s:s + 200000].view(np.uint8), axis=1, bitorder="little").sum(0, dtype=np.int64)
    return f


def partition(kind, freq):
    """slot_of_bit (int16[2048]) for a 2048 -> F partition (F <= 512). Any partition keeps the XOR bound exact.
    kinds: mod512 (bit mod 512), peel64 (= peel512), bal512, and the same with another F: modF, balF, peelF."""
    if kind == "peel64":
        kind = "peel512"
    F = int(kind[3:] if kind.startswith(("mod", "bal")) else kind[4:])
    if kind.startswith("mod"):
        return (np.arange(NB) % F).astype(np.int16)
    order = np.argsort(-freq, kind="stable")
    slot = np.full(NB, -1, np.int64)
    if kind.startswith("peel"):
        # 64 most frequent bits exact (own slot); the remaining 1984 bits share F-64 slots, balanced by frequency
        slot[order[:64]] = np.arange(64)
        rest, nslots, base = order[64:], F - 64, 64
    elif kind.startswith("bal"):
        rest, nslots, base = order, F, 0
    else:
        raise ValueError(kind)
    load = np.zeros(nslots); cnt = np.zeros(nslots, np.int64)
    for b in rest:  # LPT: next most frequent bit into the least-loaded slot
        s = int(np.argmin(load)); slot[b] = base + s; load[s] += freq[b]; cnt[s] += 1
    return slot.astype(np.int16)


class Arena:
    def __init__(self, db_fps, lib, nthreads=4):
        self.L = lib
        pc = popcount(db_fps)
        order = np.lexsort((np.arange(len(db_fps)), pc))
        self.n = len(db_fps)
        self.full = aligned((self.n, W), np.uint64); self.full[:] = db_fps[order]
        self.ids = np.ascontiguousarray(order.astype(np.uint32))  # id = database index (original ChEMBL order)
        self.pc = pc[order]
        cnt = np.bincount(self.pc, minlength=NB + 1)
        self.off = np.zeros(NB + 2, np.int32); self.off[1:] = np.cumsum(cnt)
        self.freq = bit_freq(self.full)
        self.coarse, self.slots = {}, {}
        self.nthreads = nthreads

    def add_coarse(self, kind):
        s = np.ascontiguousarray(partition(kind, self.freq))
        c = aligned((self.n, CW), np.uint64)
        self.L.build_coarse(self.full.ctypes.data, self.n, s.ctypes.data, c.ctypes.data, self.nthreads)
        self.coarse[kind], self.slots[kind] = c, s

    def add_plane(self, kind, words):
        """narrow first-stage plane (words = 2 or 4 per row) for v2; kind must have F <= 64*words"""
        s = np.ascontiguousarray(partition(kind, self.freq)); assert s.max() < 64 * words
        tmp = aligned((self.n, CW), np.uint64)
        self.L.build_coarse(self.full.ctypes.data, self.n, s.ctypes.data, tmp.ctypes.data, self.nthreads)
        c = aligned((self.n, words), np.uint64); c[:] = tmp[:, :words]; del tmp
        self.coarse[kind], self.slots[kind] = c, s

    def qcoarse(self, kind, q):
        q = np.ascontiguousarray(q.reshape(-1, W))
        out = aligned((len(q), CW), np.uint64)
        self.L.build_coarse(q.ctypes.data, len(q), self.slots[kind].ctypes.data, out.ctypes.data, 1)
        return out

    def topk2(self, q, qcs, k, nthreads, k1, k2=None, seed_rows=0, seed_m=0, fb_pct=0):
        """v2 cascade: k1 = narrow plane kind, k2 = optional 64 B plane kind; qcs = {kind: query plane row}"""
        oi = np.empty(k, np.uint32); oI = np.empty(k, np.uint16); oU = np.empty(k, np.uint16); st = np.zeros(5, np.int64)
        p1 = self.coarse[k1]; p2 = self.coarse[k2].ctypes.data if k2 else None
        m = self.L.tk_search2(self.full.ctypes.data, p1.ctypes.data, p1.shape[1], p2, self.ids.ctypes.data, self.off.ctypes.data,
                              q.ctypes.data, qcs[k1].ctypes.data, qcs[k2].ctypes.data if k2 else None, k, nthreads,
                              seed_rows, seed_m, fb_pct, oi.ctypes.data, oI.ctypes.data, oU.ctypes.data, st.ctypes.data)
        return list(zip(oi[:m].tolist(), oI[:m].tolist(), oU[:m].tolist())), st

    def thresh2(self, q, qcs, ti, tu, nthreads, k1, k2=None, cap=1 << 20):
        oi = np.empty(cap, np.uint32); oI = np.empty(cap, np.uint16); oU = np.empty(cap, np.uint16); st = np.zeros(5, np.int64)
        p1 = self.coarse[k1]; p2 = self.coarse[k2].ctypes.data if k2 else None
        m = self.L.th_search2(self.full.ctypes.data, p1.ctypes.data, p1.shape[1], p2, self.ids.ctypes.data, self.off.ctypes.data,
                              q.ctypes.data, qcs[k1].ctypes.data, qcs[k2].ctypes.data if k2 else None, ti, tu, nthreads,
                              oi.ctypes.data, oI.ctypes.data, oU.ctypes.data, cap, st.ctypes.data)
        if m > cap:  # the C call returns the full hit count but stores at most cap rows
            raise OverflowError(f"{m} threshold hits exceed cap={cap}; retry with a larger cap")
        return sort_hits(list(zip(oi[:m].tolist(), oI[:m].tolist(), oU[:m].tolist()))), st

    # -------------------------------------------------- engines
    def topk(self, q, qc, k, nthreads, mode, kind=None, seed_rows=0, seed_m=0, fb_pct=0, pf=0):
        oi = np.empty(k, np.uint32); oI = np.empty(k, np.uint16); oU = np.empty(k, np.uint16); st = np.zeros(4, np.int64)
        cp = self.coarse[kind].ctypes.data if kind else None
        m = self.L.tk_search(self.full.ctypes.data, cp, self.ids.ctypes.data, self.off.ctypes.data, q.ctypes.data,
                             qc.ctypes.data if qc is not None else None, k, nthreads, mode, seed_rows, seed_m, fb_pct, pf,
                             oi.ctypes.data, oI.ctypes.data, oU.ctypes.data, st.ctypes.data)
        return list(zip(oi[:m].tolist(), oI[:m].tolist(), oU[:m].tolist())), st

    def thresh(self, q, qc, ti, tu, nthreads, mode, kind=None, cap=1 << 20):
        oi = np.empty(cap, np.uint32); oI = np.empty(cap, np.uint16); oU = np.empty(cap, np.uint16); st = np.zeros(4, np.int64)
        cp = self.coarse[kind].ctypes.data if kind else None
        m = self.L.th_search(self.full.ctypes.data, cp, self.ids.ctypes.data, self.off.ctypes.data, q.ctypes.data,
                             qc.ctypes.data if qc is not None else None, ti, tu, nthreads, mode,
                             oi.ctypes.data, oI.ctypes.data, oU.ctypes.data, cap, st.ctypes.data)
        if m > cap:  # the C call returns the full hit count but stores at most cap rows
            raise OverflowError(f"{m} threshold hits exceed cap={cap}; retry with a larger cap")
        return sort_hits(list(zip(oi[:m].tolist(), oI[:m].tolist(), oU[:m].tolist()))), st

    # -------------------------------------------------- reference
    def brute(self, q, nthreads=4):
        I = np.empty(self.n, np.uint16)
        self.L.brute_I(self.full.ctypes.data, self.n, q.ctypes.data, I.ctypes.data, nthreads)
        I = I.astype(np.int64)
        U = int(popcount(q)) + self.pc - I
        return I, U

    def coarse_D(self, kind, qc, nthreads=4):
        D = np.empty(self.n, np.uint16)
        self.L.coarse_D(self.coarse[kind].ctypes.data, self.n, qc.ctypes.data, D.ctypes.data, nthreads)
        return D.astype(np.int64)


def tval(I, U):
    I = np.asarray(I, np.float64); U = np.asarray(U, np.float64)
    return np.where(U > 0, I / np.where(U > 0, U, 1), 0.0)  # exact order: distinct I/U <= 4096 differ by >> 1 ulp


def ref_topk(I, U, ids, k):
    T = tval(I, U)
    kth = -np.partition(-T, k - 1)[k - 1]
    c = np.flatnonzero(T >= kth)
    o = c[np.lexsort((ids[c], -T[c]))][:k]
    return [(int(ids[i]), int(I[i]), int(U[i])) for i in o]


def ref_thresh(I, U, ids, ti, tu):
    c = np.flatnonzero((I * tu >= ti * U) & (I > 0))
    o = c[np.lexsort((ids[c], -tval(I[c], U[c])))]
    return [(int(ids[i]), int(I[i]), int(U[i])) for i in o]


def sort_hits(h):
    if not h:
        return h
    a = np.array(h, dtype=np.int64)
    o = np.lexsort((a[:, 0], -tval(a[:, 1], a[:, 2])))
    return [tuple(map(int, a[i])) for i in o]
