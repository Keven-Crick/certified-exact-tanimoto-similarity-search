#!/usr/bin/env bash
# One command: ChEMBL 35 download -> RDKit fingerprints + split -> checksum verification -> build (x86 AVX2 or ARM64
# NEON, by uname -m) -> paired, interleaved benchmark of the k = 10 decision cells -> raw JSONL + summary.
#   release/run_paired.sh [WORK] [CORES]          e.g. release/run_paired.sh ~/nf-paired 0-3
# Environment (defaults reproduce the k = 10 decision cells on all 1,000 held-out test queries):
#   NQ=1000 STRIDE=1 REPS=3 THREADS=1,4 KS=10 THR=   FPSIM2=1   PY=<python with requirements.txt>
#   STRIDE=5 NQ=200 = the independent reviewer's 200 strided queries; KS=1,10,100 THR=7/10,4/5 = every cell.
# Needs: Linux, gcc with OpenMP, Python 3.12 (uv or venv+pip), ~4 GB RAM, ~2 GB disk, network to ftp.ebi.ac.uk.
# CPU only. Writes WORK/runs/paired.jsonl (raw ns per repetition + exactness), summary.md, summary.json.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mkdir -p "${1:-$PWD/nf-paired}" && cd "${1:-$PWD/nf-paired}" && pwd); CORES=${2:-0-3}
NQ=${NQ:-1000}; STRIDE=${STRIDE:-1}; REPS=${REPS:-3}; THREADS=${THREADS:-1,4}; KS=${KS:-10}; THR=${THR:-}; FPSIM2=${FPSIM2:-1}
RUN="env CUDA_VISIBLE_DEVICES= OMP_WAIT_POLICY=passive taskset -c $CORES nice -n 10"
mkdir -p "$WORK"/{data,work,lib,runs,logs}; cd "$WORK"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a logs/run_paired.log; }

if [ -z "${PY:-}" ]; then
  if [ ! -x venv/bin/python ]; then
    log "venv"
    if command -v uv >/dev/null; then uv venv -q -p 3.12 venv && VIRTUAL_ENV=$PWD/venv uv pip install -q -r "$HERE/requirements.txt"
    else python3.12 -m venv venv && venv/bin/pip install -q -r "$HERE/requirements.txt"; fi
  fi
  PY=$PWD/venv/bin/python
fi
$PY -c 'import rdkit, numpy, FPSim2; print("rdkit", rdkit.__version__, "numpy", numpy.__version__, "FPSim2", FPSim2.__version__)' | tee logs/versions.txt

log "data: download + verify ChEMBL 35"
bash "$HERE/data/download_chembl.sh" data | tee logs/download.log
if [ ! -s work/split.npz ] || [ ! -s work/fpsim2_db.h5 ]; then
  log "data: RDKit Morgan r2 2048-bit fingerprints, split, FPSim2 table (~3-5 min on 4 cores)"
  $RUN $PY "$HERE/data/make_fps.py" --src data/chembl_35_chemreps.txt.gz --work work --procs 4 2>&1 | tee logs/make_fps.log
fi
log "data: checksums"
$PY "$HERE/data/verify_data.py" data work ${FPS_WARN_ONLY:+--fps-warn-only} > logs/data_checks.json

case "$(uname -m)" in
  x86_64)  bash "$HERE/build_x86.sh" lib | tee logs/build.log
           BB="bb_lut=lib/libtani_bb_lut.so:32,bb_pc=lib/libtani_bb_pc.so:8" ;;
  aarch64) bash "$HERE/build_arm64.sh" lib | tee logs/build.log
           BB="bb=lib/libtani_bb.so:16" ;;
  *) echo "unsupported arch $(uname -m)" >&2; exit 1 ;;
esac
( uname -a; lscpu 2>/dev/null | grep -E 'Model name|^CPU\(s\)|L3|Flags' ) > logs/host.txt

log "bench: N_q=$NQ stride=$STRIDE reps=$REPS threads=$THREADS ks=$KS thr=${THR:-none} fpsim2=$FPSIM2 cores=$CORES"
FP=""; [ "$FPSIM2" = 1 ] || FP="--no-fpsim2"
/usr/bin/time -v $RUN $PY "$HERE/bench/run_paired.py" work runs/paired.jsonl --v2-lib lib/libtani_v2.so --ref-lib lib/libref.so \
    --bb "$BB" --threads "$THREADS" --ks "$KS" --thr "$THR" --reps "$REPS" --nq "$NQ" --stride "$STRIDE" $FP 2> logs/bench.err
log "analyze"
$PY "$HERE/bench/analyze_paired.py" runs/paired.jsonl runs/summary.json | tee runs/summary.md
log "done: $WORK/runs/paired.jsonl, summary.md (peak RSS: $(grep -o 'Maximum resident set size (kbytes): [0-9]*' logs/bench.err | awk '{print $NF/1e6 " GB"}'))"
