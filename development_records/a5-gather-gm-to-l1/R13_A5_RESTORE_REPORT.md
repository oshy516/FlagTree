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
| adapter 实机回放 | 未运行。设备枚举映射为逻辑 0/1/2 对应物理 0/1/2，三张卡均显示 `Ascend950PR`。最近一轮检查三张卡均有进程，两张卡报告 `Alarm`。0、1、2 号卡均已确认分配；重复检查均未找到健康且空闲的卡。已有两种尺寸的 generic adapter 和对应离线校验文件，实机运行命令见 RESTORE_A5.md。 |
| 普通 Python/JIT | 三次无设备 TTIR 探针使用独立 Python 进程和空缓存，均出现 glibc 堆损坏报错并返回超时码 124。第 1 次在到达 TTIR 边界后报错，第 2、3 次未打印到达标记。另三次保留标准编译阶段的 FP16 正式 JIT 编译探针使用独立进程和空缓存，进程内临时放行 c310。三次均未生成 ELF，退出码依次为 137、124、124。第 1 次段错误后由超时器强制结束，第 2 次报告 PassManager 错误及 double free/corruption，第 3 次报告 corrupted size。探针未启动设备。 |

设备验收矩阵为 FP16/BF16 × `(16,32)`、`(32,64)` × 连续、离散、混合、重复、逆序、边界索引 × 3 次，共 72 次。各结果应与 PyTorch 参考比较，按每组 3 次的最大绝对误差记录。本轮实机误差无样本，无法报告数值。c310 公共门控保留。

本轮迁移已独立复现构建与离线 ABI。实机回归仍待健康空闲卡，正式 JIT 编译稳定性复测未通过。
