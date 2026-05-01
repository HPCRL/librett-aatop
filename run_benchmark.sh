#!/bin/bash
# run_benchmark.sh — build librett + tests/librett_bench, sweep the case suite
# in results/cases.txt, and emit results/run_<timestamp>.tsv plus per-case
# medians to stdout.
#
# Branch convention: the leading AATOP_<arch> in the current branch name
# selects the CUDA SM target. ARCH=... env var overrides.
#
#   AATOP_A100  -> CUDA_ARCH=80
#   AATOP_GH200 -> CUDA_ARCH=90a   (Hopper with TMA / 132 KB shmem)
#   AATOP_H100  -> CUDA_ARCH=90a
#   AATOP_H200  -> CUDA_ARCH=90a
#
# Output: results/run_<UTC-timestamp>.tsv
#         columns: case, rep, dim, perm_0idx, gbps, ms, ok
#
# Per-case median GB/s is also printed to stdout at the end.

set -euo pipefail
cd "$(dirname "$0")"

# ---- Auto-detect or override CUDA arch ----
if [ -n "${ARCH:-}" ]; then
  CUDA_ARCH=$ARCH
else
  branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "")
  case "$branch" in
    AATOP_A100*) CUDA_ARCH=80 ;;
    AATOP_GH200*|AATOP_H100*|AATOP_H200*) CUDA_ARCH=90a ;;
    *) CUDA_ARCH=${CUDA_ARCH:-80} ;;
  esac
fi
echo "[run_benchmark] CUDA_ARCH=${CUDA_ARCH}"

# ---- Build ----
mkdir -p build && cd build
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH} \
  -DENABLE_CUDA=ON \
  -DLIBRETT_ENABLE_TESTS=ON \
  -DLIBRETT_BUILD_BENCH=ON
cmake --build . --target librett librett_bench -j 8
cd ..

BENCH=./build/tests/librett_bench
[ -x "$BENCH" ] || { echo "ERROR: $BENCH not found after build" >&2; exit 1; }

# ---- Run cases ----
ts=$(date -u +"%Y%m%dT%H%M%SZ")
out="results/run_${ts}.tsv"
echo -e "case\trep\tdim\tperm_0idx\tgbps\tms\tok" > "$out"

REPS=${REPS:-5}
declare -A medians

while IFS='|' read -r name dim perm sz; do
  [[ "$name" =~ ^# ]] && continue
  [[ -z "$name" ]] && continue
  IFS=, read -ra dims <<< "$dim"
  IFS=, read -ra perms <<< "$perm"
  reps_gbps=()
  for rep in $(seq 1 $REPS); do
    # librett_bench arg: -dim d1 d2 ... -permutation p1 p2 ... -elemsize 8
    line=$($BENCH -dim "${dims[@]}" -permutation "${perms[@]}" -elemsize "$sz" 2>&1)
    gbs=$(echo "$line" | grep -oE 'bandwidth +[0-9.]+ +GB/s' | awk '{print $2}' | head -1)
    ms=$(echo "$line" | grep -oE 'time +[0-9.]+ +ms' | awk '{print $2}' | head -1)
    ok=$(echo "$line" | grep -oE 'TensorTester:.+(OK|FAIL)' | awk '{print $NF}' | head -1)
    [ -z "$gbs" ] && gbs=0
    [ -z "$ms" ] && ms=0
    [ -z "$ok" ] && ok=UNKNOWN
    reps_gbps+=("$gbs")
    echo -e "$name\t$rep\t$dim\t$perm\t$gbs\t$ms\t$ok" >> "$out"
  done
  # median
  med=$(printf "%s\n" "${reps_gbps[@]}" | sort -n | awk 'NR==int(c/2)+1{print}' c=$REPS)
  medians[$name]=$med
done < results/cases.txt

# ---- Print medians ----
echo
echo "Per-case median GB/s (REPS=$REPS):"
while IFS='|' read -r name dim perm sz; do
  [[ "$name" =~ ^# ]] && continue
  [[ -z "$name" ]] && continue
  printf "  %-5s  %s\n" "$name" "${medians[$name]:-?}"
done < results/cases.txt
echo
echo "Wrote: $out"
