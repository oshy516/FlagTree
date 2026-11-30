# Resume A5 indexed Row Gather

Use FlagTree PR #1767 Head e27584c7977d8f0818d50e8115a7308552042a0b and the oshy516/FlagTree branch feature/a5-gather-gm-to-l1-r2. The Estella516/AscendNPU-IR_shyuan feature/a5-customop-l1-tcb patch is based on 932115cd01b709dbe37500f5828be91c6cb1146b. For the actual FlagTree compiler use the separate pinned-compiler.patch on efb7141581c009bbd1d676b18941ed15ede62a68. The two patches are alternatives on different bases.

Use ARM64 LLVM f6ded0be897e2878612dd903f7e8bb85448269e5 for the FlagTree producer and Ascend llvm-project 06913395ef8aca66a9814723f4ccc616570b0fed for the consumer. Archived repro scripts record source and build paths, CMake settings, command sequence, and diagnostic flags. Replace machine-specific paths when restoring. For an existing build use the same build tree and Ninja incremental targets. For a fresh machine use the exact pins. The old LLVM19 runtime prefixes export missing static archives and cannot build the patched consumer.

Start with the ordinary dot and Gather UB offline baselines. Resolve the heap overwrite before making conclusions from the GDB detection site in MLIR printing. Compare mark-custom-l1.mlir with stock and patched tools. Verify actual compiler paths and SHA256, then run indexed Gather plus tl.dot on an allocated and idle A5 device for FP16/BF16, consecutive/discrete/mixed indices, tiles 16/32, D 32/64. Keep legacy off and the public c310 gate intact until verified.

## R5 · SDK handoff and minimal restart

1. Obtain the AArch64 LLVM/MLIR 19.1.7 SDK from `06913395ef8aca66a9814723f4ccc616570b0fed` with the pinned build.sh BSPUB/A5 feature set. Request the installed prefix with `bin/llvm-config`, `bin/llvm-tblgen`, `bin/mlir-tblgen`, `include/llvm`, `include/mlir` (including generated config/operation headers), `lib/cmake/{llvm,mlir}` including *Config and *Targets/*Exports files, and the full referenced static/shared libraries including `libLLVMDemangle.a`. Check all imported targets resolve under the same prefix and require generated `mlir/Config/mlir-config.h` to contain `BSPUB_DAVINCI_BISHENGIR 1`. Record compiler/stdlib, RTTI, assertions, architecture and checksum manifest. For the local build fallback, restore `-DBSPUB_DAVINCI_BISHENGIR=ON` alongside the existing LLVM_* flags, confirm the header, then check only the failed TU before resuming incrementally.
2. Alternatively obtain a complete BiShengIR build/install prefix at `efb7141581c009bbd1d676b18941ed15ede62a68`, with source commit and patch manifest, `bin/{bishengir-opt,bishengir-compile}`, supported helper tools, `lib/` including c310 meta-op assets, CMake cache/build command and dependent shared libraries. Record absolute JIT tool selections and test the candidate TCB patch with the existing minimal MLIR before device integration.
3. Keep the LLVM 22 producer separate. Preserve the PR Head `libtriton.so`, `triton-opt`, `triton-mlir-opt`, and matching source/backend assets. Obtain the Ascend `libdevice.10.bc` from the matching packaging environment and verify the path selected by `get_libdevice()`. See the R5 report for the offline adapter/parser split and GDB result.

For the active R5 repair, keep the existing LLVM build directory and inspect `logs/gather-r5-sdk-resume.log` and its exit file before starting any build. A clean exit unlocks `repro/r5_build_bishengir.sh`. The restored Ascend libdevice checksums are in the R5 evidence directory.

R5 parser evidence includes the original captured dot adapter and the producer/consumer text parser matrix. Prefer a typed or generic serializer at the producer boundary, verified with both toolchains; avoid a shape-specific textual rewrite in production. Check Python memory safety independently of parser return status.

R6 uses `repro/r6_resume_bishengir.sh` with the existing LLVM 19 build directory. Check its build log and exit file before starting any Ninja task. `repro/r6_dot_regression.sh` verifies the official Python-to-ELF path and requires a clean process exit. The recorded R6 invocation produced ELF but exited 139. The captured UB pass input is under evidence.

R7 dot hardware replay from the project root: `bash build-phase1/gather-r2/r7_dot_device.sh`. Copy the matching R7 scripts from the records directory if they are absent from that build directory. The Gather script uses isolated gate admission and requires `R7_BISHENGIR_ROOT` set to the selected tool prefix. The patched toolchain build uses the existing R6 build script and the extra `patches/r7-matmul-namespace.patch` in the pinned compiler tree.

A patched Gather replay is queued via `repro/r7_run_patched_when_ready.sh`, which checks build exit status and binary hashes before using NPU 2. The stock tool attempt timed out in JIT. The earlier dot test did exit cleanly on the same device.

## R8 · GCC build resume

Apply patches/r8-arith-aptype-gcc.patch to the pinned compiler after the existing TCB and Matmul patches when restoring elsewhere. The failed ArithToHIVMAVE.cpp.o target passed. Inspect logs/gather-r8-build.log and .exit before starting another Ninja invocation. The R8 build targets bishengir-opt and bishengir-compile together with 16 jobs. R7 already verified ordinary dot on A5. Continue with TCB, Split, PlanMemory and the isolated Gather L1 replay on an idle NPU.

Apply patches/r9-static-link.patch after R8. Both targets linked in the existing -j16 build. Stage matching CANN 9.2.1 c310 meta-op and host bitcode in the isolated compiler prefix lib directory. Check logs/gather-r9-device-metaop.log and logs/gather-r9-offline.log for the production pipeline replay, and logs/gather-r9-{tcb,split}.mlir for the minimal check.

## R10 · Gather output ABI

On the isolated A5 workspace, inspect logs/gather-r10-offline.log and logs/gather-r10-device-launch.log. The current Gather adapter produces a rank-2 result that reaches the custom call as GM workspace, while the C310 device implementation expects rank-4 CBUF. Trace InsertLoadStoreForMixCV and matmul layout normalization to preserve the destination through TCB, Split and PlanMemory before retrying on hardware. Verify the scalar argument widths at the custom-call boundary. The diagnostic replay scripts are build-phase1/gather-r2/r10_gather_replay.{py,sh} and cover the captured FP16 16x32 case. Normal JIT still has an independent intermittent producer crash.

## R11 · Direct CBUF patch and recovery

Start with RESTORE_A5.md and repro/restore_a5.sh on a new machine. On the existing A5, the R11 pinned compiler patch built both tools with 16 jobs. The validated offline FP16/BF16 compiler artifacts and hashes are under build-phase1/gather-r2/r11. The standard generic producer adapter is required for bytecode replay. Consumer pretty-printed to_tensor syntax without the explicit result type is rejected by the producer parser. Use the AIC Gather asset and AIC launch metadata only for the verified single-core program. Keep raw captures and pass logs on authorized internal storage.

Use repro/make_gather_fixture.py and repro/replay_gather_device.sh as documented in RESTORE_A5.md if the old adapter or scripts are unavailable. The historical R5/R6/R7 scripts named above are present under repro/. The R10/R11 local diagnostic replay paths are historical, and the portable R11 replay supersedes them. The compiler checkout's build.sh is upstream source rather than a copy in these records.

The producer-only R11 probe used three fresh processes with no NPU launch and stopped at the TTIR boundary. Exit codes were 134, 0, 134. One process aborted inside TTIR compilation with a glibc double-free/corruption diagnostic and one reached the boundary before aborting during teardown. The first invalid memory access is still unknown. The adapter replay bypasses this producer stage and can continue independently.

## R12 · Expanded Gather checks

The c310 production bitcode target now includes both Gather L1 device variants. The Registry gate and the tutorial skip remain pending formal JIT. Use RESTORE_A5.md and pass --tile 32 --cols 64 when generating the fixtures. Set R12_TILE_SIZE=32 and R12_COLS=64 for the device replay. The harness checks consecutive, discrete, mixed, repeated, reverse and boundary indices for each dtype.

## R13 · x86_64 restore and consumer build

See R13_A5_RESTORE_REPORT.md for verified components and the remaining validation matrix. The consumer still uses compiler pin `efb7141581c009bbd1d676b18941ed15ede62a68` and LLVM 19 pin `06913395ef8aca66a9814723f4ccc616570b0fed`. Apply `r13-skew-shape-dependency.patch` after the existing patch series. It connects the generated loop-shape table to the object that reads it. Use the existing CMake build and the same lock to resume, with at most eight jobs.

The x86_64 CANN 9.2.1 package supplies ten consumer link assets in its AscendNPU-IR 2.0.0 payload. Stage the verified project-local files with `CANN_BISHENGIR_LIB`. The FlagTree producer and device bitcode are already built. Three isolated CPU-side TTIR checks reproduced heap corruption. Keep the public c310 gate and run device replay only after the offline ABI check and a fresh idle-device check.

The R13 consumer build completed. Eight offline cases produced ELF for both dtypes and shapes, using the standalone AIC asset and the formal c310 bundle. The final IR confirms the same rank-4 CBUF for the Gather output and MMAD B operand, with two i64 Gather scalars. The serial replay commands in RESTORE_A5.md use the validated local artifacts. The later 950PR replay result is recorded below.

Three fresh-process FP16 compile-only probes kept the normal JIT stages and the process-local diagnostic admission. None produced ELF. Exit codes were 137, 124 and 124, with a segmentation fault in the first and allocator corruption in the other two. The initial device replay was deferred until shared low-load use was approved.

## R14 · Review candidates and PR hardware validation

Ascend950PR_9579 adapter replay passed all 24 groups and 72 synchronized launches with maximum absolute error 0.0. The BF16 32×64 retry supplied the final six groups. Do not rerun this matrix for PR preparation. See R13_A5_RESTORE_REPORT.md for the local candidate commits, proposed PR descriptions, and the separation between hardware replay and normal JIT.

For performance, use the manual command in RESTORE_A5.md. The legacy UB route writes through GM workspace and its 950PR offline ELF is available. Treat shared-device timings as preliminary.
