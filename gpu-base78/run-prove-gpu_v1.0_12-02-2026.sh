#!/bin/sh
# Prove base-78 survivors on the GPU, in file order (n order); resumable: skips seats already in the results file
# and in any also-skip files (e.g. the v1.0 GPU results and the CPU workers' results). Appends
# "k n PRIME|composite|undecided seconds" to the results file as each GPU batch finishes; any PRIME also goes to the FOUND file.
# usage: ./run-prove-gpu_v1.1_11-29-2026.sh survivors-file results-file [B=64] [also-skip-file ...]
BIN="$(cd "$(dirname "$0")" && pwd)/fold_prove_gpu"
S=$1; R=$2; B=${3:-64}; F="$(dirname "$R")/FOUND-gpu-s78_v1.1_11-29-2026.txt"
[ -f "$S" ] && [ -n "$R" ] || { echo "usage: $0 survivors-file results-file [B] [also-skip-file ...]" >&2; exit 1; }
shift 2; [ $# -gt 0 ] && shift
touch "$R"
awk 'FILENAME!=ARGV[ARGC-1] {d[$1" "$2]=1; next} NF>=2 && !(($1" "$2) in d)' "$R" "$@" "$S" |
  while read -r k n; do grep -qs "^$k " "$F" || echo "$k $n"; done |   # v1.2: a k that already holds a prime is retired (CRUS needs one prime per k)
  "$BIN" 78 "$B" |
  while read -r line; do
    echo "$line" >> "$R"
    case "$line" in *PRIME*) echo "$line $(date)" >> "$F";; esac
  done
