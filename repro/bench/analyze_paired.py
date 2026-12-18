"""Decision cells from run_paired.py JSONL. Per query each engine's time is the median of its repetitions; the baseline is
the per-query faster of every bb build and FPSim2. Speedup = per-query median of baseline / engine, [IQR], plus
p10, min and the ratio of totals. Exactness counts every call of every repetition.
Usage: analyze_paired.py RUN.jsonl SUMMARY.json > summary.md"""
import json, sys
from collections import defaultdict
import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1])]
meta = rows[0]; R = [r for r in rows if "eng" in r]
cell = defaultdict(dict); ex = defaultdict(lambda: [0, 0]); surv = defaultdict(list)
for r in R:
    cell[(r["mode"], str(r["k"]), r["P"])].setdefault(r["q"], {})[r["eng"]] = float(np.median(r["ns"]))
    ex[r["eng"]][0] += r["exact_reps"][0]; ex[r["eng"]][1] += r["exact_reps"][1]
    if r["eng"] == "v2_128_512":
        surv[(r["mode"], str(r["k"]), r["P"])].append((r["stage1_frac"], r["stage2_frac"], r["full_frac"]))
bbn = sorted(meta["bb"])
print(f"# Paired run: N = {meta['n']:,}, {meta['nq']} queries (stride {meta['stride']}), {meta['reps']} reps, cores {meta['affinity']}, "
      f"v2 = {meta['v2_lib']}, bb = {meta['bb']}, FPSim2 {'on' if meta['fpsim2'] else 'off'}; "
      f"16 B + 64 B planes = +{meta['plane_bytes_pct']:.2f}% RAM\n")
print("| cell | P | baseline ms (median) | v2_128_512 speedup [IQR] (p10 / min) | ratio of totals | v2_256_512 speedup [IQR] | v2_128 survivors 16 B / 64 B / full |")
print("|---|---|---|---|---|---|---|")
out = {}
for key in sorted(cell, key=lambda c: (c[0] != "topk", c[1], c[2])):
    D = cell[key]; qs = sorted(D)
    base = np.array([min(D[q][e] for e in D[q] if e.startswith("bb") or e == "fpsim2") for q in qs])
    v2 = np.array([D[q]["v2_128_512"] for q in qs]); v28 = np.array([D[q]["v2_256_512"] for q in qs])
    s, s8 = base / v2, base / v28
    sv = np.median(np.array(surv[key]), axis=0) * 100
    lab = f"k = {key[1]}" if key[0] == "topk" else f"T >= {key[1]}"
    print(f"| {lab} | {key[2]} | {np.median(base) / 1e6:.2f} | **{np.median(s):.2f}x** [{np.percentile(s, 25):.2f}-{np.percentile(s, 75):.2f}] "
          f"({np.percentile(s, 10):.2f} / {s.min():.2f}) | {base.sum() / v2.sum():.2f} | {np.median(s8):.2f}x [{np.percentile(s8, 25):.2f}-{np.percentile(s8, 75):.2f}] "
          f"| {sv[0]:.1f} / {sv[1]:.2f} / {sv[2]:.4f}% |")
    out[f"{key[0]}:{key[1]}:P{key[2]}"] = dict(nq=len(qs), base_ms=float(np.median(base) / 1e6), v2_128_512=[float(np.median(s)), float(np.percentile(s, 25)), float(np.percentile(s, 75)), float(np.percentile(s, 10)), float(s.min())],
                                               ratio_of_totals=float(base.sum() / v2.sum()), v2_256_512=[float(np.median(s8)), float(np.percentile(s8, 25)), float(np.percentile(s8, 75))])
print("\n**Exactness (every call, every repetition):** " + "; ".join(f"{e} {v[0]:,} / {v[1]:,}" for e, v in sorted(ex.items())))
bad = sum(v[1] - v[0] for v in ex.values())
print(f"\n{'ALL EXACT' if bad == 0 else f'MISMATCHES: {bad}'}")
json.dump(dict(meta=meta, cells=out, exact=dict(ex), mismatches=bad), open(sys.argv[2], "w"), indent=1)
sys.exit(0 if bad == 0 else 2)
