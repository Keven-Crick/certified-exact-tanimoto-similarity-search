#!/usr/bin/env python3
"""Threshold-wrapper cap-overflow boundary regression test (normal & python -O).

Verifies that Arena.thresh and Arena.thresh2 return exact hits for m <= cap and raise
explicit OverflowError (never silently truncating, even under python3 -O) for m > cap.
"""
import ctypes as C
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from tanilib import Arena


class _MockLib:
    def __init__(self):
        self.m = 0

    def th_search(self, *args):
        ids, I, U, cap, _ = args[-5:]
        for k in range(min(self.m, cap)):
            C.c_uint32.from_address(ids + C.sizeof(C.c_uint32) * k).value = k
            C.c_uint16.from_address(I + C.sizeof(C.c_uint16) * k).value = 1
            C.c_uint16.from_address(U + C.sizeof(C.c_uint16) * k).value = 1
        return self.m

    th_search2 = th_search


def main() -> int:
    a = Arena.__new__(Arena)
    a.L = _MockLib()
    q = np.zeros((1, 8), dtype=np.uint64)
    a.coarse = {"c": q}
    a.full = a.ids = a.off = q
    checks = 0
    for name, fn in [
        ("thresh", lambda: a.thresh(q, None, 1, 1, 1, 0, cap=2)),
        ("thresh2", lambda: a.thresh2(q, {"c": q}, 1, 1, 1, "c", cap=2)),
    ]:
        for m in range(4):
            a.L.m = m
            checks += 1
            if m <= 2:
                hits, _ = fn()
                want = [(i, 1, 1) for i in range(m)]
                assert hits == want, f"{name} m={m}: got {hits}, want {want}"
            else:
                try:
                    fn()
                except OverflowError:
                    pass
                else:
                    raise AssertionError(f"{name} m={m} did not raise OverflowError (optimize={sys.flags.optimize})")
    print(f"CAP_BOUNDARY_TEST PASS ({checks} checks, optimize={sys.flags.optimize})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
