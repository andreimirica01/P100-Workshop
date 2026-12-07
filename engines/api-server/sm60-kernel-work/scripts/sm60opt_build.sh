#!/bin/bash
# sm60opt_build.sh: build the P100 gate/up patches beside production.  Never touches ~/Strata/engine-cuda12 or the config.
# (Server-side version, 2026-11-13.)  Result: ~/Strata/engine-opt/v3/{strata,native_expert_bench,libstrata_kq.so}
set -eu
SRC=$HOME/Strata; OPT=$HOME/Strata-opt; P=$HOME/ai-server-config/patches
if [ ! -d "$OPT" ]; then
    rsync -a --exclude build-cuda12 --exclude build-vision-cuda12 --exclude engine-cuda12 --exclude engine-opt --exclude '*.log' "$SRC/" "$OPT/"
fi
grep -q '"+&r"' "$OPT/include/strata/kernels/dp4a.hpp" || { echo "the #4274 fix is missing from dp4a.hpp"; exit 1; }
python3 "$P/sm60-exact-signs.py" "$OPT" || true      # each script says "already applied" when it is
python3 "$P/sm60-iq2xs-mode8.py" "$OPT" || true
python3 "$P/sm60-sign-tables.py" "$OPT" || true
[ -f "$OPT/build-cuda12/CMakeCache.txt" ] || /usr/bin/cmake -G Ninja -DCMAKE_MAKE_PROGRAM=/usr/bin/ninja -S "$OPT" -B "$OPT/build-cuda12" \
    -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON \
    -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_CUDA_COMPILER=/usr/bin/nvcc -DSTRATA_GGML_DIR="$OPT/third_party/llama.cpp" \
    -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13 -DSTRATA_EXPERIMENTAL_SM60=ON
nice -n 10 /usr/bin/cmake --build "$OPT/build-cuda12" --target strata native_expert_bench -j 12
mkdir -p "$SRC/engine-opt/v3"
cp -p "$OPT/build-cuda12/strata" "$OPT/build-cuda12/native_expert_bench" "$OPT/build-cuda12/libstrata_kq.so" "$SRC/engine-opt/v3/"
echo "built: $SRC/engine-opt/v3   next (needs a GPU, ask first): NEW=$SRC/engine-opt/v3/native_expert_bench $HOME/ai-server-config/scripts/verify_hashes.sh 0 32 1 60"
