# Restore A5 Gather development

## Source revisions

| Component | Source and revision |
| --- | --- |
| FlagTree | `oshy516/FlagTree`, branch `feature/a5-gather-gm-to-l1-r2`. R10 checkpoint `a21c93a71855a6f299d05e4a630c82452ebccb9f`. PR #1767 original head `e27584c7977d8f0818d50e8115a7308552042a0b`. |
| Actual AscendNPU-IR compiler | `Ascend/AscendNPU-IR` on GitCode, pin `efb7141581c009bbd1d676b18941ed15ede62a68`. |
| GitCode development branch | `Estella516/AscendNPU-IR_shyuan`, `feature/a5-customop-l1-tcb`. Base `932115cd01b709dbe37500f5828be91c6cb1146b`, TCB commit `4f9f2c0`. |
| LLVM 19 consumer | Ascend LLVM 19.1.7, `06913395ef8aca66a9814723f4ccc616570b0fed`, compiler gitlink `third-party/llvm-project`. |
| LLVM 22 producer | FlagTree pin `f6ded0be897e2878612dd903f7e8bb85448269e5`, AArch64 LLVM/MLIR SDK. |
| Other compiler gitlinks | shmem `6aad41fd93cf17c0e0a7cc87f531ecf455d622e8`, torch-mlir `5e9c503194b644ef53e3f788ade7afc76ce269e4`. The host tool build initializes only LLVM. |
| Runtime and device assets | CANN 9.2.1 AArch64, `Ascend950DT_9582` / c310. |

Use a fresh working directory on AArch64 or x86_64 with CMake, Ninja, GCC, Python, pybind11 and a matched torch / torch_npu environment. The original AArch64 setup used Python 3.12. Select the LLVM 22 SDK for the current host architecture and verify its embedded revision. Set CANN_ROOT to the CANN version directory containing set_env.sh and tools/bishengir/lib. Use the LLVM 22 SDK identified by the FlagTree pin, with headers, libraries and LLVM/MLIR CMake exports. An LLVM major version check alone does not establish the SDK pin.

## Build from source

1. Check out the FlagTree branch and a separate AscendNPU-IR tree at the actual compiler pin. Run `bash repro/restore_a5.sh consumer WORK COMPILER_CHECKOUT CANN_ROOT 8` from this records directory. The script starts at the LLVM source tree, with no historical CMake cache. It applies `pinned-compiler.patch`, `r7-matmul-namespace.patch`, `r8-arith-aptype-gcc.patch`, `r9-static-link.patch`, `r11-gather-cbuf-abi.patch`, and `r13-skew-shape-dependency.patch` in order. The GitCode TCB patch is for its own baseline.
2. Run `bash repro/restore_a5.sh producer WORK FLAGTREE_CHECKOUT LLVM22_SDK PYTHON CANN_ROOT 8`. The script uses the explicit Python interpreter and LLVM 22 prefix. Prepare the producer source dependencies first, including the AscendNPU-IR packaging pin and FLIR for CommonIR. Install the matching Ascend backend libdevice at the path reported by get_libdevice().
3. Keep the two invocations serialized or use the same work directory lock. The restore script accepts 1–8 jobs and defaults to 8. Use the two tools from the same consumer prefix. Set `CANN_BISHENGIR_LIB` to a separately extracted and verified CANN bitcode directory when the installed SDK files are unreadable. The script stages CANN c310 meta-op bitcode in its lib directory and emits separate SHA256 manifests for producer and consumer.

For an interrupted consumer build, reuse its configured build directory. The R13 patch gives `ShapeRegistry.cpp` a direct dependency on the header produced by `BiShengIRSkewShapeTable`. To check the repair independently, build that target in the existing build directory before retrying the consumer and use `ninja -t query` on the failing object to confirm the generated-header dependency. Run the checks under the same build lock with at most eight jobs.

## Artifacts and verification

| Artifact | Relative path or source |
| --- | --- |
| LLVM 19 build and generated config | `WORK/llvm19-bishengir` and `tools/mlir/include/mlir/Config/mlir-config.h` below it |
| Patched consumer binaries | `WORK/llvm19-bishengir/bin/bishengir-opt` and `bishengir-compile` |
| Producer Python binding and tools | `WORK/flagtree/wheel/triton/_C/libtriton.so`, `triton-opt`, `triton-mlir-opt` under the producer build |
| Device assets | CANN c310 meta-op libraries, matching Ascend `libdevice.10.bc`, FP16/BF16 Gather AIC and Mix bitcode built from the FlagTree Gather source |
| Internal evidence | Captured adapter, pass dumps, compiler logs and device logs referenced in RESUME.md |

Use `repro/compile_gather_adapter.sh` to rebuild and trace a captured Gather adapter with paths supplied at run time. When moving an adapter across machines, update its CustomOp bitcode attribute to match the supplied Gather asset. Check rank-4 NZ CBUF and two i64 scalars on the final CustomOp, and verify that the MMAD consumes the same CBUF SSA value without a Gather-to-GM intermediate. Require an idle NPU and run device tests serially only after this offline check. The ordinary dot device baseline passed in R7.

The prior scripts under repro/ record historical experiments and some refer to the retired workspace. The restore script above is the cross-machine entry point. Keep binary SDKs, captured IR and raw logs in the approved internal storage area.

### Pinned dependency inputs

- The exact LLVM 22 SDK package used on A5 is `llvm-f6ded0be-3f5016d1-ubuntu-arm64.tar.gz` from the Triton Ascend LLVM builds archive. The SDK records its download locator in version.txt. Use the exact AArch64 package from the [Triton Ascend SDK archive](https://triton-ascend-artifacts.obs.myhuaweicloud.com/llvm-builds/llvm-f6ded0be-3f5016d1-ubuntu-arm64.tar.gz). The package reports LLVM 22.0.0git, AArch64 host, NVPTX/AMDGPU/AArch64 targets, RTTI off and assertions on. Check its tools against ARTIFACTS_A5.sha256 before using it. The consumer SDK is regenerated by the LLVM 19 path in restore_a5.sh. To install an SDK as well as build the host tools, run the install target in that same configured build.
- Ascend libdevice comes from the FlagTree Ascend packaging dependency for release/3.6.0. The URL is defined in `python/setup_tools/utils/ascend.py`; the expected Git blob is `aa92cc6564bdba4635bdef1d193432dfaedf3036`. Place it at `third_party/ascend/backend/lib/libdevice.10.bc` after verifying ARTIFACTS_A5.sha256.
- Current build references were produced with AArch64 Ubuntu GCC 11.4.0, CMake 4.4.4, Ninja 1.13.2 and Python 3.12.16. The replay interpreter must import torch and torch_npu. Check that before running on a device.
- GitCode feature commit `3f8c7c37420ecbd366ddf7484fc24933d23a55a4` is based on the GitCode TCB branch. The host build uses the exact compiler pin and the R11 patch from FlagTree.

### Reproduce without the original captures

Set FLAGTREE and COMPILER_SOURCE to the two checkouts, CONSUMER to WORK/llvm19-bishengir, PRODUCER to WORK/flagtree, PYTHON to the replay interpreter, and CANN_ROOT to the pinned CANN installation. Choose writable paths for ASSETS, RESULT and DEVICE_LOGS, and set NPU_ID to the allocated physical device. Use absolute paths for the filesystem variables. Run from this records directory after restoring the consumer and producer.

```bash
mkdir -p "$RESULT"
bash repro/build_gather_device_bc.sh "$FLAGTREE" "$COMPILER_SOURCE" "$CANN_ROOT" "$ASSETS"
BC="$ASSETS/gather-normal.bc"
LIBDEVICE="$FLAGTREE/third_party/ascend/backend/lib/libdevice.10.bc"
for dtype in fp16 bf16; do
  "$PYTHON" repro/make_gather_fixture.py "$dtype" "$BC" "$RESULT/$dtype.mlir"
  bash repro/compile_gather_adapter.sh "$CONSUMER" "$CANN_ROOT" "$BC" "$LIBDEVICE" \
    "$RESULT/$dtype.mlir" "$RESULT/$dtype"
done
"$PYTHON" repro/make_gather_fixture.py fp16 "$BC" "$RESULT/producer-fp16.mlir" --producer-syntax
"$PRODUCER/bin/triton-mlir-opt" "$RESULT/producer-fp16.mlir" --mlir-print-op-generic \
  -o "$RESULT/fp16.ttadapter"
bash repro/replay_gather_device.sh "$FLAGTREE" "$PRODUCER" "$PYTHON" "$CONSUMER" \
  "$CANN_ROOT" "$BC" "$RESULT/fp16.ttadapter" "$RESULT" "$DEVICE_LOGS" "$NPU_ID"
```

The two synthetic fixtures passed offline ABI checks. The serial hardware replay ran the FP16 and BF16 variants on A5 using the AIC bitcode and AIC launch metadata, with three launches per index pattern. ARTIFACTS_A5.sha256 records reference hashes for the inputs and offline outputs. Rebuilding on a different path or toolchain can change output hashes. Use the per-run manifests to check the actual selected inputs and outputs.

The standalone producer probe in `repro/r11_gather_replay.py` runs with `R11_PRODUCER_ONLY=1` and a fresh TRITON_CACHE_DIR. Pass the same Python paths as the replay launcher, together with R11_FLAGTREE, TRITON_BUILD_DIR and R11_GATHER_BC. The producer-only probe does not invoke the consumer tools. It stops at the TTIR boundary and performs no NPU launch.

For the R12 32x64 regression, append `--tile 32 --cols 64` to each fixture-generator invocation above and set `R12_TILE_SIZE=32 R12_COLS=64` for the replay. The replay checks six index patterns. The build target `AscendCustomOpsBitcode` includes both AIC-only and Mix Gather L1 bitcode in the c310 family asset. Keep the formal Registry gate until the normal JIT and device launch metadata are validated.

### Replay the completed R13 offline matrix

With the project root in `R13` and the existing records directory as the current directory, use the checked offline inputs and adapters. Set `NPU_ID` to an assigned, healthy and idle physical device. The replay script checks the offline artifact hashes and device occupancy before launching each dtype. Run the two shapes serially.

```bash
for shape in 16x32 32x64; do
  R12_TILE_SIZE=${shape%x*} R12_COLS=${shape#*x} \
    bash repro/replay_gather_device.sh "$R13/FlagTree" "$R13/build/flagtree" \
      "$PYTHON" "$R13/build/llvm19-bishengir" "$CANN_ROOT" \
      "$R13/assets/gather-normal.bc" "$R13/fixtures/fp16-$shape.ttadapter" \
      "$R13/build/r13-offline/$shape/standalone" "$DEVICE_LOGS/$shape" "$NPU_ID" || break
done
```

### R14 manual performance comparison on Ascend950PR_9579

From the A5 terminal, run this after the correctness matrix passes. The script uses physical device 2 with low-load health checks and runs the two variants serially. It verifies correctness before timing each variant. The baseline uses legacy MixCV and routes the UB result through GM workspace before L1. Both variants include MMAD.

```bash
cd "$HOME/workspace/r13-a5"
bash FlagTree/development_records/a5-gather-gm-to-l1/repro/benchmark_r14_gather.sh \
  "$PWD" "$HOME/.venvs/tla-build-A/bin/python" \
  /data/mcl/Ascend-9.2.1/cann-9.2.1
```

The script records FP16 16×32 with mixed indices in `build/r13-pr/benchmark-*/summary.log`. It reports the median of seven batches of 20 launches after warm-up. Each batch includes host dispatch and one device synchronization. Treat these shared-device timings as preliminary.
