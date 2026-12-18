"""Exact reference ranking with integers and Fractions only (no float anywhere).

Scores are I/U with U = |A| + |B| - I and T(empty, empty) = 0. Top-k is ordered by (I/U desc, id asc).
Candidate prefilter: key = (I << 32) // U is monotone in I/U, so every row of the exact top-k has key >= the k-th
largest key (proof: rows with key above floor(v_k * 2^32) are strictly better than the k-th value v_k, and there are
fewer than k of them). The candidates are then ranked exactly by Fraction over their distinct (I, U) pairs.
"""
from fractions import Fraction
import numpy as np


def _exact_rank(I, U):
    """dense rank (ascending) of I/U for each element, by Fraction over the distinct (I, U) pairs"""
    code = I * 8192 + U
    uniq, inv = np.unique(code, return_inverse=True)
    fr = [Fraction(int(c // 8192), int(c % 8192)) if c % 8192 else Fraction(0) for c in uniq]
    order = sorted(range(len(fr)), key=fr.__getitem__)
    rank = np.empty(len(fr), np.int64); r = -1; prev = None
    for j in order:
        if prev is None or fr[j] != prev:
            r += 1; prev = fr[j]
        rank[j] = r
    return rank[inv.ravel()]


def topk(I, U, ids, k):
    I = np.asarray(I, np.int64); U = np.asarray(U, np.int64)
    key = np.where(U > 0, (I << 32) // np.where(U > 0, U, 1), 0)
    k = min(k, len(I))
    kth = np.partition(key, len(key) - k)[len(key) - k]
    c = np.flatnonzero(key >= kth)
    rk = _exact_rank(I[c], U[c])
    o = c[np.lexsort((ids[c], -rk))][:k]
    return [(int(ids[i]), int(I[i]), int(U[i])) for i in o]


def thresh(I, U, ids, ti, tu):
    """the result SET of T >= ti/tu (ti >= 1) as a sorted list of (id, I, U)"""
    I = np.asarray(I, np.int64); U = np.asarray(U, np.int64)
    c = np.flatnonzero((I * tu >= ti * U) & (I > 0))
    return sorted((int(ids[i]), int(I[i]), int(U[i])) for i in c)


def kth_value(ref):
    """exact k-th value of a top-k list as a Fraction"""
    _, i, u = ref[-1]
    return Fraction(i, u) if u else Fraction(0)
