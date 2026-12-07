#!/bin/bash
# verify_hashes.sh: old build vs new build, all 48 layers, native_expert_bench <shard> <layer> G T 0 8 iters.
# Pass = identical FNV hash per layer in both builds AND "bitwise equal" (mode 8 vs the CUDA layout) in both.
# usage: verify_hashes.sh [device=0] [G=32] [T=1] [iters=60]     (needs a GPU with ~300 MB free; ask before running)
set -u
DEV=${1:-0}; G=${2:-32}; T=${3:-1}; IT=${4:-60}
OLD=${OLD:-$HOME/Strata/build-cuda12/native_expert_bench}
NEW=${NEW:-$HOME/Strata/engine-opt/native_expert_bench}
M=/mnt/data/models/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS
OUT=${OUT:-$HOME/ai-server-config/results/hashes-$(date +%Y%m%d-%H%M%S)-dev$DEV-G$G-T$T.txt}
export CUDA_VISIBLE_DEVICES=$DEV
run() {  # binary layer -> the two result lines (hash + timing), trying each shard
    for sh in 00001-of-00002 00002-of-00002; do
        o=$("$1" "$M-$sh.gguf" "$2" "$G" "$T" 0 8 "$IT" 2>&1)
        if ! grep -q "no expert tensors" <<<"$o"; then echo "$o" | grep -E "^hash|^layer|differ|error" ; return; fi
    done
    echo "layer $2: not found in either shard"
}
fail=0
for l in $(seq 0 47); do
    a=$(run "$OLD" "$l"); b=$(env ${NEWENV:-_X=1} bash -c "$(declare -f run); M=$M G=$G T=$T IT=$IT; run \"$NEW\" $l")
    ha=$(grep ^hash <<<"$a"); hb=$(grep ^hash <<<"$b")
    st=OK
    [ -n "$ha" ] && [ "$ha" = "$hb" ] || st=HASH-MISMATCH
    grep -q "bitwise equal" <<<"$a" && grep -q "bitwise equal" <<<"$b" || st="$st NOT-BITWISE"
    [ "$st" = OK ] || fail=$((fail + 1))
    { echo "== layer $l  $st  old ${ha#hash }  new ${hb#hash }"; echo "old: $(grep ^layer <<<"$a")"; echo "new: $(grep ^layer <<<"$b")"; grep -E "differ|error" <<<"$a$b" | sort -u; } | tee -a "$OUT"
done
echo "verify_hashes: $fail of 48 layers failing (device $DEV, G $G, T $T)" | tee -a "$OUT"
exit $((fail > 0))
