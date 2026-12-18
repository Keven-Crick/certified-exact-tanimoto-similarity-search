#!/usr/bin/env bash
# Download ChEMBL 35 structure representations (SMILES, ~244 MB) from EMBL-EBI and verify the published SHA-256.
# ChEMBL is CC BY-SA 3.0 (see ../DATA-LICENSES.md). EBI's FTP/HTTPS front end intermittently refuses connections,
# so every fetch resumes and retries. An already-present file is only re-verified.
#   data/download_chembl.sh DATA_DIR
set -euo pipefail
DATA=${1:-data}
B=https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_35
WANT=bb7835f5cd7ce2d7206d4e4596bc58bf0108eb1e1ac159e00ff0c120b9cc3f64
mkdir -p "$DATA"; cd "$DATA"
fetch() {
  for i in $(seq 1 40); do
    curl -sS -fL -C - --retry 5 --retry-all-errors --retry-delay 10 --speed-limit 10000 --speed-time 60 -o "$1" "$B/$1" && return 0
    echo "retry $i: $1" >&2; sleep 15
  done
  return 1
}
[ -s checksums.txt ] || fetch checksums.txt
[ -s LICENSE ] || fetch LICENSE
want=$(awk '$2=="chembl_35_chemreps.txt.gz"{print $1}' checksums.txt)
[ "$want" = "$WANT" ] || { echo "EBI checksums.txt lists $want, expected $WANT" >&2; exit 1; }
if [ -s chembl_35_chemreps.txt.gz ] && [ "$(sha256sum chembl_35_chemreps.txt.gz | cut -d' ' -f1)" = "$WANT" ]; then
  echo "chembl_35_chemreps.txt.gz present, OK $WANT"; exit 0
fi
fetch chembl_35_chemreps.txt.gz
got=$(sha256sum chembl_35_chemreps.txt.gz | cut -d' ' -f1)
[ "$got" = "$WANT" ] || { echo "checksum mismatch: $got != $WANT (delete the file and rerun)" >&2; exit 1; }
echo "chembl_35_chemreps.txt.gz OK $got"
