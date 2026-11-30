#!/usr/bin/env bash
set -euo pipefail
[[ $# == 3 ]] || { echo "Usage: $0 R13_WORKDIR PYTHON CANN_ROOT" >&2; exit 2; }
root=$(realpath "$1")
python=$(realpath -s "$2")
cann=$(realpath "$3")
records=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out="$root/build/r13-pr/benchmark-$(date +%Y%m%d-%H%M%S)"
ref="$root/build/r13-pr/16x32"
mkdir -p "$out"
printf 'Benchmark logs %s\n' "$out"
exec 9>"$root/build/.build.lock"
flock -n 9
set +u
source "$cann/set_env.sh"
set -u
export R11_FLAGTREE="$root/FlagTree" TRITON_BUILD_DIR="$root/build/flagtree"
export R7_BISHENGIR_ROOT="$root/build/llvm19-bishengir"
export PATH="$R7_BISHENGIR_ROOT/bin:$TRITON_BUILD_DIR/third_party/ascend/bin:$PATH"
export PYTHONPATH="$R11_FLAGTREE/python" FLAGTREE_BACKEND=ascend TRITON_BACKENDS_IN_TREE=1
export CMAKE_BUILD_PARALLEL_LEVEL=4 MAX_JOBS=4 R13_TARGET=Ascend950PR_9579
export ASCEND_RT_VISIBLE_DEVICES=2 R11_DTYPE=fp16 R12_TILE_SIZE=16 R12_COLS=32
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1
ulimit -c 0

direct="$root/assets/gather-normal.bc"
bundle="$R11_FLAGTREE/python/triton/experimental/tle/language/dsa/ascend/custom_ops/custom_ops.c310.bc"
sed -e "s|$direct|$bundle|" \
  -e 's/custom_gather_gm_to_l1_half/custom_gather_gm_to_ub_half/' \
  -e 's/"gather_gm_to_l1" ins/"gather_gm_to_ub" ins/' \
  -e 's/tcore_type<CUBE>,/tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>,/' \
  -e 's/arith.constant \(16\|32\) : i32/arith.constant \1 : i64/g' \
  -e 's/>>, i32, i32)/>>, i64, i64)/' "$ref/producer.mlir" >"$out/ub.mlir"
triton-mlir-opt "$out/ub.mlir" --mlir-print-op-generic -o "$out/ub.ttadapter"
for mode in direct ub-workspace; do
  npu-smi info -t health -i 2 | grep -Eq 'Health Status[[:space:]]*:[[:space:]]*OK$'
  npu-smi info -t usages -i 2 | tee "$out/$mode.usage.log" |
    awk -F: '/NPU Utilization/ {seen=1; low=($2+0 <= 10)} END {exit !(seen && low)}'
  export TRITON_CACHE_DIR=$(mktemp -d "$out/$mode-cache.XXXXXX")
  if [[ $mode == direct ]]; then
    export R11_GATHER_BC="$direct" R11_GENERIC_ADAPTER="$ref/fp16.ttadapter"
  else
    export R11_GATHER_BC="$bundle" R11_GENERIC_ADAPTER="$out/ub.ttadapter"
  fi
  R14_BENCHMARK="$mode" timeout -k 5 120 "$python" -u "$records/repro/r11_gather_replay.py" \
    2>&1 | tee "$out/$mode.log"
  grep -q "^GATHER_BENCH $mode " "$out/$mode.log"
done
grep -h '^GATHER_BENCH ' "$out/direct.log" "$out/ub-workspace.log" | tee "$out/summary.log"
