#!/bin/sh
# tools/ds4/plugin/build_plugin.sh <plugin.cu> <out.cubin> [extra nvcc flags] - a runtime kernel plugin for maya-ds4
# (TLLX_LIVE_plugin, src/ds4/ds4_plugin.hpp): one cubin for compute capability 7.0, the engine's own flags and defines
# (the maya-ds4 target's: -O3 -DNDEBUG -std=c++20, DS4_CUDA_PEER_AR, MAYA_NATIVE_EXPERTS), against this tree's
# ds4_iq.cu / ds4_iq.cuh / ds4_plugin_abi.h.  Then the exported names (cuobjdump) and each kernel's registers / spills.
# The engine checks the descriptor itself when it loads the file.  ARCH=sm_80 etc. for other GPUs.
set -eu
SRC=${1:?plugin .cu}; OUT=${2:?out .cubin}; shift 2
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
CUOBJDUMP=${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}
ARCH=${ARCH:-sm_70}
GGML=${GGML:-/llama.cpp/ggml/include}
t0=$(date +%s)
"$NVCC" -cubin -arch="$ARCH" -O3 -DNDEBUG -std=c++20 -DDS4_CUDA_PEER_AR=1 -DMAYA_NATIVE_EXPERTS=1 \
  -I"$ROOT/src/ds4" -I"$ROOT/third_party/ggml" -I"$ROOT/include" -I"$GGML" \
  -Xptxas -warn-spills "$@" -o "$OUT" "$SRC"
t1=$(date +%s)
echo "built $OUT in $((t1 - t0)) s, $(wc -c < "$OUT") bytes, sha256 $(sha256sum "$OUT" | cut -c1-16)"
"$CUOBJDUMP" -symbols "$OUT" | grep -E 'ds4p_' | sed 's/^/  /'
"$CUOBJDUMP" -symbols "$OUT" | grep -qw ds4p_info || { echo "no ds4p_info in $OUT" >&2; exit 1; }
"$CUOBJDUMP" -res-usage "$OUT" 2>/dev/null | grep -A1 'Function ds4p_' | grep -v '^--' | paste - - | \
  sed -E 's/.*Function ([^:]+):.*REG:([0-9]+).*STACK:([0-9]+).*SHARED:([0-9]+).*LOCAL:([0-9]+).*/  \1: \2 registers, stack \3, shared \4, local \5/' || true
