# R13 A5 Gather GM→L1 恢复与复核

## 环境与来源

| 项目 | 本轮观测 |
| --- | --- |
| 主机 | Ubuntu 24.04.5 LTS，Linux 6.8.0-151-generic，x86_64。R12 参考环境为 AArch64。 |
| CANN 与驱动 | 复用 CANN 9.2.1 的 x86_64 安装。运行时版本清单标记 20261026 构建，BiSheng 为 CANN clang 15.0.5（`5c68a1cb1231`），驱动为 `25.7.rc1`。 |
| Python | 复用 Python 3.11.14 的现有虚拟环境。设置 CANN 9.2.1 后，实际导入 torch `2.7.1+cpu` 和 torch_npu `2.7.1.post4`。 |
| 主机构建工具 | Clang 18.1.3，GCC 13.3.0，CMake 4.4.3，Ninja 1.13.2，pybind11 3.1.0。 |
| FlagTree v3.6 | 从 `feature/a5-gather-gm-to-l1-r2` 的 `079e5e937e27c2c4c7b705b1c1bac93ab856cc5d` 恢复。CommonIR 使用 FLIR `a61dd3428d21ab36beab689509b363d88ce7479c`。 |
| LLVM 22 producer SDK | 复用 x86_64 SDK，报告 `22.0.0git`，嵌入修订号 `f6ded0be897e2878612dd903f7e8bb85448269e5`，包含 LLVM/MLIR CMake exports。R11 清单中的 AArch64 主机工具哈希用于参考。 |
| LLVM 19 consumer 与 BiShengIR | compiler checkout 为 `efb7141581c009bbd1d676b18941ed15ede62a68`，LLVM 子模块为 `06913395ef8aca66a9814723f4ccc616570b0fed`。GitCode 的 `feature/a5-customop-l1-tcb` 远程 HEAD 核对为 `3f8c7c37420ecbd366ddf7484fc24933d23a55a4`。 |
| 构建隔离 | 采用独立 checkout 和全新 CMake 配置。producer 和 consumer 使用同一构建锁，Ninja 并发上限为 8。保留本机的增量产物。 |

## 补丁和设备资产

- 在准确的 compiler pin 上依次应用 `pinned-compiler`、`r7-matmul-namespace`、`r8-arith-aptype-gcc`、`r9-static-link`、`r11-gather-cbuf-abi` 和 `r13-skew-shape-dependency`。源码 diff 通过 `git diff --check`。
- 从 FlagTree 打包源恢复 Ascend `libdevice.10.bc`。SHA256 为 `0858d34606aa6cfb11425fb7e85223ca7b7f03dfe1485ee92b599c0dc7825013`，Git blob 为 `aa92cc6564bdba4635bdef1d193432dfaedf3036`，两个值都与恢复清单一致。
- 用 CANN 9.2.1 的 ccec 生成独立的 `gather-normal.bc` 和 `gather-mix.bc`。本轮 SHA256 分别为 `fa737a55d0b686da792bf459ce135b2e73ea70e77e91a883127b9a30596d3a2f` 和 `2303038be6517781ccae4a850bd1f6162d59e99d88571f9e29d6e6e40ae11c18`。两者与 R11 参考构建的输出哈希不同。
- 正式 `AscendCustomOpsBitcode` 目标完成 c310 打包。用同版 LLVM linker 读取 `custom_ops.c310.bc`，确认 FP16/BF16 各有 AIC-only 入口和带 `.cube` 后缀的 Mix 入口；四个定义的 `tile_size` 和 `cols` 均为 `i64`。该检查覆盖设备 bitcode 导出 ABI。
- 共享 CANN 安装里的 BiShengIR 链接资产权限模式为 `0550`，当前账号无法读入。已从华为官方 x86_64 CANN 9.2.1 包的 AscendNPU-IR 2.0.0 子包提取 10 个链接资产。下载包 SHA256 为 `b758ffbdc0903a235f98fd220b0110c348dee1e99d8e3170f8f7c9900df5d68d`，校验通过。提取的八个 c310 meta-op 和两个 host 文件均为 LLVM bitcode，逐个校验本轮 SHA256。资产位于项目独立目录 `cann-assets/extracted/bishengir/lib`。 [华为 CANN 软件包索引](https://repo.huaweicloud.com/ascend/repos/conda/linux-64/)
- 第一次 consumer 构建因 `ShapeRegistry.cpp.o` 缺少生成头文件停止。编译命令已包含生成目录，但 Ninja 对象边缺少该头文件。R13 补丁为源文件增加 `OBJECT_DEPENDS`。Ninja 查询确认依赖，单独生成目标产出 7 个键，失败对象独立重编通过。

## 复核结果

| 验证层 | 本轮状态 |
| --- | --- |
| FlagTree native extension / producer tools | 已构建并实际导入 FlagTree 3.6.0，对两个 LLVM 22 producer 工具和扩展完成本地 SHA256 校验。两种尺寸均已生成 generic adapter。 |
| LLVM 19 patched consumer | 增量构建退出码 0。实际执行工作区内的 `bishengir-opt` 和 `bishengir-compile` 均报告 BiShengIR 2.0.0、compiler `efb7141581c0` 和 LLVM 19.1.7 `06913395ef8a`。两套工具及十个库均通过本轮 SHA256 校验；构建前缀的库链接解析到项目内的 CANN 提取目录。 |
| TCB、Split、PlanMemory、CustomOp lowering ABI | 通过。独立 TCB fixture 标记 Gather 的 CBUF，八份 pass dump 均覆盖 TCB、Split 和 PlanMemoryRegBase。最终 Gather 输出与 MMAD 的 B 输入为同一个 CBUF SSA 值，两个标量均为 i64。16×32 的 NZ 形状为 2×1×16×16，32×64 为 4×2×16×16。唯一的 ND2NZ 转换 query 输入，未观察到 Gather 输出的 GM 中转。 |
| FP16/BF16 完整离线链接 | 通过。FP16/BF16 × 16×32/32×64 × 独立 AIC 资产/正式 c310 包，八个合成用例均生成可校验的目标 ELF。正式包同时包含 Mix 导出，本轮合成用例覆盖 AIC 执行路径。 |
| adapter 实机回放 | **通过**。Ascend950PR_9579 / CANN 9.2.1，物理卡 2 映射为逻辑卡 0。用同一工具链为该 target 重新生成四份 ELF。四种 dtype/尺寸组合各覆盖六种索引，24/24 组通过，共 72 次执行及同步，最大绝对误差均为 0.0。 |
| 普通 Python/JIT | 三次无设备 TTIR 探针使用独立 Python 进程和空缓存，均出现 glibc 堆损坏报错并返回超时码 124。第 1 次在到达 TTIR 边界后报错，第 2、3 次未打印到达标记。另三次保留标准编译阶段的 FP16 正式 JIT 编译探针使用独立进程和空缓存，进程内临时放行 c310。三次均未生成 ELF，退出码依次为 137、124、124。第 1 次段错误后由超时器强制结束，第 2 次报告 PassManager 错误及 double free/corruption，第 3 次报告 corrupted size。探针未启动设备。 |

记录来自 `build/r13-pr/manual-20261130-112728/` 和 `build/r13-pr/bf16-32x64-retry-20261130-114419.log`。首轮 BF16 32×64 未产生 PASS，采用单独补测的六条 PASS，用户确认退出码为 0。每条 PASS 在三次同步和 PyTorch 比较完成后记录该组最大绝对误差。c310 公共门控保留。

## R14 双仓 PR 候选

### AscendNPU-IR

- **标题** `[HIVM] fix: Preserve A5 Gather output in CBUF`
- **候选** `pr/r14-gather-l1-compiler`，提交 `a12c79dca4ff7ae9cbdad3f61ceb807ad908f8bf`。目标为 `Ascend/AscendNPU-IR:release/v2.0.x`，整理基线 `f94ebe365e88f7b22c79172cc10c42bd60e4d66b`。
- **描述** 在 Ascend950 上标记 MTE2 CustomOp 的 L1 目标为 TCB。仅融合同块、单一使用者、静态整砖且连续、无填充的 FP16/BF16 Gather ND2NZ。将两个 i32 标量扩展为 i64，由设备函数写入最终四维 NZ/CBUF，让 MMAD 继续消费该缓冲区。MixCV 识别已布局的 rank-4 L1 Gather 目标；常规 A3 二维 ABI 保持原路径。
- **来源审查** GitCode 开发 HEAD `3f8c7c37420ecbd366ddf7484fc24933d23a55a4` 包含相同方向的 TCB、折叠和 propagation，同时带独立 `PromoteL1Gather` 实现，整体 diff 与验收 patch 不等价。候选直接使用验收的 `pinned-compiler` 和 `r11-gather-cbuf-abi` 功能补丁，独立于构建兼容性补丁。
- **测试** 新增正例检查 TCB、两个 i64、同一个四维 CBUF 被 MMAD 消费，以及沿途无 Gather ND2NZ/GM。未知 symbol 和 Ascend910B1 反例保留原路径。三段 FileCheck 使用已验收的 patched consumer 运行通过。目标分支候选应用检查通过，候选未重建。

### FlagTree Draft

- **标题** `[Draft][Ascend] Package the A5 Gather GM-to-L1 device implementation`
- **候选** `pr/r14-gather-l1-flagtree`，提交 `bf72bf014910a9ad9211b2feb3588e36fd6c2400`。代码基于验收的 v3.6 PR #1767 历史 head `e27584c7977d8f0818d50e8115a7308552042a0b`。Draft 应叠在 #1767 集成分支，集成完成后目标为 `flagos-ai/FlagTree:main`。当前 #1767 head 已推进，发布前需核对基线。
- **描述** c310 使用 AscendC ND2NZ 并在返回前同步 MTE2，CMake 和手工脚本均打包 Gather。FP16/BF16 继续使用原 i64 标量及四维 CBUF 设备签名，正式包具备 AIC-only 与 Mix 四个入口。c220 保留原设备实现。Draft 明确依赖上述 AscendNPU-IR PR，公共 c310 门控保持关闭，正式 JIT 稳定性仍待解决。
- **测试** 已有正式包入口核验、DT 的 8 个离线链接用例、PR 的 4 个离线 ELF 和 24/24 组实机 adapter 回放。候选仅改设备实现和两处打包入口；记录、恢复脚本及通用 adapter serializer 留在开发分支。候选未做单独整包重建或 A3 实机测试。

## 剩余验收

- **性能** 新 MixCV 处理 UB 基线时在 Split 后留下未写入的 CBUF 分配，触发 `read before first write`。同一 950PR FP16 16×32 UB fixture 使用 legacy MixCV 生成 ELF，最终 IR 显示 UB 写入 GM workspace，AIC 再加载到 L1。手工对照比较这条 legacy 路径和直接 GM→L1，包含相同 MMAD。benchmark 命令见 RESTORE_A5.md。尚无实机性能数据。
- **独立 JIT 问题** 历史 PR #1767 的普通 `tl.dot` 日志已经记录 `double free or corruption`，证明该症状曾在没有 Gather 的普通算子中出现。R14 使用现有 950PR producer 对普通 `tl.dot` 做三次无设备编译探针，退出码均为 124，未得到新的 allocator 诊断或 ELF。两次环境的结果不能定位同一根因。

## R15 master 共享卡复查

2026-12-01 15:42（UTC+8）按约 10 秒间隔采样三次。NPU 0 三次利用率均为 0%，HBM 使用量为 9716、9716、9717 MiB，总容量 131072 MiB。NPU 1 和 2 三次利用率均为 100%。三张卡健康状态均为 Alarm。

NPU 0 启动前复查时利用率升至 100%，详情报告驱动不可恢复错误、AIV 模块不可修复错误和服务超时（8C4BA00C、80CB8001、80CB800A）。按硬件异常停止条件结束本轮。AIC 和 Mix 实机均未启动，执行次数为 0，暂无新同步或数值误差结果。三次原始采样含进程列表，保存在本地 `build/r15-validation/shared.zu8ho4/`。

### R15 master NPU 2 / NPU 1 启动前复查

按优先顺序检查 NPU 2 和 NPU 1，两张卡的利用率均为 100%，HBM 使用率分别为 7% 和 6%。两张卡均明确报告 AIV 模块不可修复错误和服务超时。NPU 2 另报 HBMA 配置错误，NPU 1 另报 HWTS/Stars-TS 总线错误。两张卡均在启动前触发设备故障停止条件。

FP16 AIC、BF16 AIC、FP16 Mix、BF16 Mix 均未启动，两个尺寸共 0 次设备执行，无同步结果、数值误差或测试进程退出码。现有四个 AIC ELF 保留。原始设备与进程快照保存在本地 `build/r15-validation/device-check.knILHg/`。

### R15 master 现有 ELF 直连回放

按物理 NPU 2、NPU 1 的顺序执行 FP16 AIC 16×32，使用 SHA256 校验通过的现有 master ELF。两张卡均识别 Ascend950PR_9579，并进入连续索引用例的首次 launch 调用。首轮临时适配缺少 launcher 所需的启动元数据，NPU 2 进程退出 124，NPU 1 退出 1。补齐临时适配后，两张卡均读入既有 ELF，进程在首次 launch 调用后超时退出 124。日志未确认内核已提交或同步成功，未产生数值误差。

其余索引模式、BF16 AIC、FP16/BF16 Mix 和全部 32×64 用例未执行。当前已有 ELF 仅覆盖 AIC。日志在本地 `build/r15-validation/direct.kHuXSE/`，修正后运行对应 `launch-npu*-16x32-fp16.log` 和 `.exit`。

## R16 · R14 与 master 的回放对照

R14 的实际 consumer 是 patched pin `efb7141581c0` 和 LLVM 19.1.7 `06913395ef8a`。R14 后来整理的 release/v2.0.x PR 候选是另一棵工作树。master 使用 `6200a4a0f345` 和 LLVM 19.1.7 `5ff425258dfa`。两边复用 FlagTree 3.6 producer（LLVM 22 `f6ded0be`）、CANN 9.2.1 及同一 `gather-normal.bc`。R14 日志确认使用物理 2、逻辑 0、Ascend950PR_9579 和原回放入口。

可从日志和缓存复原当时的 FP16 16×32 回放配置。以下是原入口的单尺寸调用，该入口会依次跑两个 dtype。会话其余环境变量没有完整快照。

```bash
cd "$HOME/workspace/r13-a5"
root="$PWD"
export PATH="$root/build/llvm19-bishengir/bin:$root/build/flagtree/third_party/ascend/bin:$PATH"
export R13_TARGET=Ascend950PR_9579 R13_ALLOW_SHARED_DEVICE=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R12_TILE_SIZE=16 R12_COLS=32 bash \
  "$root/FlagTree/development_records/a5-gather-gm-to-l1/repro/replay_gather_device.sh" \
  "$root/FlagTree" "$root/build/flagtree" "$HOME/.venvs/tla-build-A/bin/python" \
  "$root/build/llvm19-bishengir" /data/mcl/Ascend-9.2.1/cann-9.2.1 \
  "$root/assets/gather-normal.bc" "$root/build/r13-pr/16x32/fp16.ttadapter" \
  "$root/build/r13-pr/16x32" "$root/build/r13-pr/r16-reference" 2
```

| 检查项 | FP16 AIC 16×32 对照 |
| --- | --- |
| 实际 ELF | R14 成功回放缓存的 `.npubin` 与 R14 离线 ELF SHA256 一致，为 `a2b206bb3b43ab7ba67005016366cae1262eb8115a4ba8d493638f701cbe9545`。master 为 `be318c13335a728b6b7504c50f5ea47449b649ca66994b53893276b9e598ebd8`。 |
| TCB、Split、PlanMemory | 两边经过 TCB 和 Split，最终 module/func 为 AIC。master 将 PlanMemoryRegBase 合并为 PlanMemory，并添加 UB bank group 数量属性。 |
| Gather ABI | 同一 `custom_gather_gm_to_l1_half`，依次传入 GM FP16 源、GM i32 索引、i64 16、i64 32 和 CBUF 目标。源 strides 为 [32,1]，索引为 [1,1]。 |
| CBUF 与 MMAD | Gather CBUF 基址字节偏移 0，描述符为 identity layout、shape [2,1,16,16]，元素 strides [256,256,16,1]。query CBUF 基址字节偏移 1024。两边 MMAD 对 Gather CBUF 使用同一 SSA 值，无 Gather GM 中转。 |
| ELF 与符号 | 两者均为 elf64-hiipu、hiipu64、相同入口 `gather_gm_to_l1_dot_kernel` 和 64 字节参数区。master 入口大小为 0x29c，R14 为 0x214，master 留下独立 MMAD helper，ELF 的 ascend.meta 也有字节差异。 |
| Launcher | R14 缓存记录 `aic` / `simd`、tensor kinds [0,1]、AutoBlockify 开、无 grid mapping 或 persistent cap。原 launcher 使用当前设备 stream，按后端选择 ACL 或 RT API，并由回放用 `torch.npu.synchronize()` 后比较输出。回放未自建 timing event。历史日志未记录底层 API 返回码或 stream handle。R15 超时使用临时 ELF 注入并重建 metadata，未复用这个成功缓存。 |

R14 原日志的 FP16 16×32 六个索引均在每组三次同步后通过，最大误差 0.0。R15 的最后可证实阶段是 Python 进入 launch 调用并读取 ELF。日志未记录底层 binary load、enqueue 或同步的返回值，无法进一步归因。当前 NPU 2 和 1 都处于 100% 利用率，且明确报告 AIV 不可修复错误与服务超时。因此本轮控制组和目标组均未执行，没有新的 launch 返回、同步或误差数据。

本轮没有证据要求改 master Gather lowering。当前可见差异是 master 的机器码和 ELF metadata、临时回放构造的 launcher metadata，以及设备状态。待有合适设备时，先用成功的 FP16 缓存及原生 launcher 复现一个索引，再复制同一缓存并只替换 ELF。记录 binary load、enqueue、synchronize 各自的返回，再判断是否需修复 kernel 生成或 launcher 适配。BF16、32×64 和 Mix 仍待这组对照完成。完整 IR 与 ELF 差异保存在本地 `build/r15-validation/r16-compare/`。

## R17 · ELF 指令和启动阶段对照

R14 成功缓存与 R14 离线 ELF 哈希一致。使用同一 CANN 9.2.1 llvm-objdump 反汇编 R14 和 master，结果及差异保存在本地 `build/r15-validation/r17-compare/`。两版均为 hiipu64，ELF entry 为 0，flags 为 0x9a0000，runtime 按同名 kernel 符号取入口，参数区均为 64 B，数据段均为 0xf10 B。master 的可执行段从 0x438 增至 0x7c8，text relocation 从两条增至三条，Ascend metadata 中一个 32 位值从 0x208 变为 0x378。通用 readelf 对两版 vendor note 都报格式警告，该字节差异的语义尚未确认。

Gather 符号两版均为 500 B，指令字哈希不同，反汇编引用的 X 寄存器集合相同。入口从 532 增至 668 B，master 入口额外引用 X21；master 增加 784 B 的独立 MMAD helper。寄存器引用集合不能用来推断硬件分配数量、spill 或 occupancy。当前 loader 给通用接口的寄存器和 spill 字段返回 0，暂无实际资源用量证据。代码段、重定位和 vendor metadata 是加载阶段的对照点，入口与 MMAD 指令则需通过实际执行对照。

R14 原成功缓存保存 AIC/SIMD、参数类型顺序、tensor kinds [0,1]、AutoBlockify 开、无网格重映射，回放为 grid (1,) 的四个 tensor 指针和固定 16×32 常量。R15 首次临时回放缺少 AutoBlockify 元数据，明确在创建 launcher 时失败，早于 binary load。临时补齐两个布尔量后的超时仅记录了 Python launch 入口及 ELF 读取。原 launcher 的后续阶段依次为创建 launcher、load_binary、当前 stream enqueue、torch.npu.synchronize、回读并与 PyTorch 比较。受控对照应使用原缓存和原 launcher，复制缓存后只替换 ELF，以 load start/end、launch enter/exit 和同步前后标记确定边界。异步路径的 launch 返回只证明宿主调用返回，设备完成仍由同步确认。

本轮一次性复查时 NPU 2 和 1 均为 100% 利用率，仍报告 AIV 不可修复错误和服务超时。两组连续索引单用例暂未执行。R15 补齐元数据后的超时目前无法判定发生在 launcher 初始化、binary load、enqueue 或 device synchronization。没有输出对比或受控 A/B 证据能将其归因于 ELF、runtime 或设备执行。
