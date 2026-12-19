#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^[0-9]+$ || ! -x $2 ]]; then
    echo "Aufruf im freigegebenen Fenster: $0 GPU-ID /pfad/zu/ds4_gguf_test" >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="$1"
exec timeout 1200 "$2" --q6-warp
