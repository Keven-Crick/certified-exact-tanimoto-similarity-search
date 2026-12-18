"""Check the regenerated data against the published checksums (data/CHECKSUMS.json); exit 1 on any difference.

  input      chembl_35_chemreps.txt.gz SHA-256 (EBI's checksums.txt)
  split      every array of WORK/split.npz equals data/split_rows.npz (row indices only; no ChEMBL data is shipped)
  fps        WORK/fps_all.npy SHA-256 (RDKit 2026.09.3 + NumPy 2.2.6; a different RDKit may change bits, so this
             check can be downgraded to a warning with --fps-warn-only)
Usage: verify_data.py DATA_DIR WORK_DIR [--fps-warn-only] > data_checks.json
"""
import argparse, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("work"); ap.add_argument("--fps-warn-only", action="store_true")
a = ap.parse_args()


def file_sha(fn):
    h = hashlib.sha256()
    with open(fn, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


C = json.load(open(os.path.join(HERE, "CHECKSUMS.json")))
out = dict(input=file_sha(os.path.join(a.data, "chembl_35_chemreps.txt.gz")), fps_all_npy=file_sha(os.path.join(a.work, "fps_all.npy")))
ok_in = out["input"] == C["chembl_35_chemreps.txt.gz"]
ok_fps = out["fps_all_npy"] == C["fps_all.npy"]
new, old = np.load(os.path.join(a.work, "split.npz")), np.load(os.path.join(HERE, "split_rows.npz"))
ok_split = set(new.files) == set(old.files)
out["split"] = {}
for k in sorted(old.files):
    eq = old[k].dtype == new[k].dtype and old[k].shape == new[k].shape and bool(np.array_equal(old[k], new[k]))
    out["split"][k] = dict(n=int(old[k].size), sha256=hashlib.sha256(new[k].tobytes()).hexdigest(), equal=eq)
    ok_split &= eq and out["split"][k]["sha256"] == C["split_arrays"][k]
out.update(input_ok=ok_in, split_ok=bool(ok_split), fps_ok=ok_fps)
print(json.dumps(out, indent=1))
if not ok_fps:
    print(f"fps_all.npy SHA-256 differs from the published {C['fps_all.npy']} (RDKit/NumPy version?)", file=sys.stderr)
sys.exit(0 if ok_in and ok_split and (ok_fps or a.fps_warn_only) else 1)
