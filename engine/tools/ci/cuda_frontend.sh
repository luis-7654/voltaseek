#!/bin/bash
# cuda_frontend.sh [file.cu ...]: nvcc's front end alone over the CUDA sources (all of src/ds4 without a list) - syntax and
# type errors in a minute or two, long before the sm_70 build finds them.  For CI: it fetches the CUDA 12.9.1 archives.
set -euo pipefail
cd "$(dirname "$0")/../.."
R=${CUDA_FRONT:-/tmp/cuda-front}; B=https://developer.download.nvidia.com/compute/cuda/redist
if [ ! -x "$R/bin/cudafe++" ]; then
  mkdir -p "$R"
  while read -r f sum; do
    curl -fsSL --retry 3 -o /tmp/a.tar.xz "$B/$f"; echo "$sum  /tmp/a.tar.xz" | sha256sum -c --quiet -
    tar -xf /tmp/a.tar.xz -C "$R" --strip-components=1
  done <<'L'
cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.9.86-archive.tar.xz 7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35
cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz 1f6ad42d4f530b24bfa35894ccf6b7209d2354f59101fd62ec4a6192a184ce99
cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.9.27-archive.tar.xz 8b1a5095669e94f2f9afd7715533314d418179e9452be61e2fde4c82a3e542aa
L
fi
export R GNU=$(g++ -dM -E -x c++ /dev/null | awk '/__GNUC__ /{a=$3} /__GNUC_MINOR__/{b=$3} /__GNUC_PATCHLEVEL__/{c=$3} END{print a*10000+b*100+c}')
one() {
  f=$(realpath "$1"); t=$(mktemp -d); rc=0
  v="-D__CUDACC_VER_MAJOR__=12 -D__CUDACC_VER_MINOR__=9 -D__CUDACC_VER_BUILD__=86 -D__CUDA_API_VER_MAJOR__=12 -D__CUDA_API_VER_MINOR__=9
     -D__NVCC_DIAG_PRAGMA_SUPPORT__=1 -D__CUDACC_DEVICE_ATOMIC_BUILTINS__=1"
  g++ -std=c++20 -D__CUDA_ARCH_LIST__=700 -D__NV_LEGACY_LAUNCH -E -x c++ -D__CUDACC__ -D__NVCC__ -O3 -I"$R/include" -Itools/ci/stub \
    -Iinclude -Isrc/ds4 -Isrc -Ithird_party/ggml $v '-DMAYA_VERSION="ci"' -include cuda_runtime.h -m64 "$f" -o "$t/a.ii" > "$t/log" 2>&1 || rc=1
  if [ $rc = 0 ]; then
    (cd "$t" && "$R/bin/cudafe++" --c++20 --gnu_version="$GNU" --display_error_number --orig_src_file_name "$f" --orig_src_path_name "$f" \
      --allow_managed --m64 --parse_templates --gen_c_file_name a.cpp --stub_file_name a.stub.c --gen_module_id_file \
      --module_id_file_name id a.ii) > "$t/log" 2>&1 || rc=1
  fi
  if [ $rc = 0 ]; then echo "ok    $1"; else echo "ERROR $1"; grep -vE 'warning|^\s*$' "$t/log" | head -60; fi
  rm -rf "$t"; return $rc
}
export -f one
[ $# -gt 0 ] || set -- src/ds4/ds4_{model,kernels,vision,gguf,iq,lt}.cu src/kernels/cuda/sampler.cu tests/ds4_multi_attn_test.cu
printf '%s\n' "$@" | xargs -P 4 -I{} bash -c 'one "$1"' _ {}
