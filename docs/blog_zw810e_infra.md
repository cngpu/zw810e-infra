# 在平头哥真武 810E（PPU）上补齐七块开源基础设施拼图：`zw810e-infra` 实机工程笔记

> **摘要**：平头哥真武 810E（`PPU-ZW810E` / `ppu_10`，96 GiB HBM2e、64 MiB L2、`vsolar_0` 300 Gbps SolarRDMA）在官方 SAIL 生态下已经拥有相当完整的基础 LLM 推理与训练栈。本文记录我们在真实 810E 单卡与双节点跨机环境下，围绕**官方生态尚未覆盖的七个真实工程缺口**构建开源工具集 `zw810e-infra` 的完整实践：涵盖 LMCache PCIe Gen5 KV 卸载、VeOmni / Wan2.2 多模态训练核、W4A16 量化与批不变确定性、Mooncake 新一代 TENT `BarexTransport`、Multi-LoRA `ppu-punica`、诊断剖析 CLI，以及利用 810E **260.7 TOPs INT8 Tensor Core** 加速真实 5.00B `Wan2.2-TI2V-5B` 视频扩散推理的 `ppu_int8_dit` 引擎。全仓 **761/761** 项统一单元测试与 **172/172** 项上游 Mooncake C++ 单测已在实机通过。

---

## 一、为什么做这件事：先看清官方生态已经做好了什么

在国产加速卡上做开源基础设施，最容易犯的错误就是重复造官方已经在维护的轮子。动手之前，我们先系统梳理了真武 PPU 现有的官方与社区栈：

- **LLM 推理服务**：`vllm-project/vllm-sail`、`t-head/sglang-for-sail` 已经覆盖主流 LLM 部署、HGGC VMM 内存池与在线量化。
- **底层编译器、GEMM、Attention 与集合通信**：`pytorch-for-sail`、`triton-for-sail`、`tilelang-for-sail`、`DeepGEMM-for-sail`、`FlashMLA-for-sail`、`flash-attention-for-sail`、`pccl`、`MoonEP-for-sail`、`QLean-for-SAIL` 已经把核心计算与通信主干搭了起来。
- **跨机 PD 分离与 RL 后训练**：`kvcache-ai/Mooncake` 已在旧引擎合并 `USE_BAREX`（`#1045`），`flytiger-eco/sail-train-recipes`、`miles-for-sail` 与 `alibaba/ROLL` 也已跑通 M890/PPU 的 RL 训练。

但当你真正把业务切到 **810E（`ppu_10`）** 上跑长上下文 KV 卸载、多模态/视频模型（Wan2.2 / VeOmni / WAM / VLA）、W4A16 量化、多租户 LoRA、确定性 RL Rollout 或下一代 Mooncake TENT 传输引擎时，很快会撞上七个非常具体的空白：

1. **`LMCache` 缺少原生 PPU KV 卸载通路**：小页（8–16 KB）零散拷贝在 Python/逐次 `cudaMemcpyAsync` 下只能跑到 1–6 GB/s，远低于 PCIe Gen5 x8 的 32 GB/s 物理上限。
2. **`VeOmni` / WAM / VLA / Wan2.2 多模态训练缺少原生 `fwd+bwd` 融合核**：3D 视觉/视频 RoPE、SwiGLU、RMSNorm、DiT AdaLN 调制在 Eager 模式下既吃启动开销又吃激活显存。
3. **810E 不支持 Marlin W4A16，且 BF16 存在批间非确定性漂移**：AWQ/GPTQ 4-bit 推理缺少融合解码核；同时 Batch-1 与 Batch-N 输出差异会破坏 RL Rollout 一致性。
4. **`Mooncake` 新一代 TENT 引擎还没有 `BarexTransport`**：且旧引擎在 `-DUSE_BAREX=ON` 下存在未初始化 `desc.barex_port` 的真实 Bug。
5. **Multi-LoRA 缺少原生 `ppu-punica` 融合核**：`vllm-sail` 尚未内置原生 Punica BGMV/SGMV，多适配器推理依赖 Triton 或 Python 循环。
6. **810E 缺少开箱即用的环境体检、Eager 热点剖析与分布式训练审计 CLI**。
7. **视频/DiT 推理没有用上 810E 接近 2 倍于 BF16 的原生 INT8 算力**：810E（`sm_80` / `ppu_10`）没有原生 FP8 Tensor Core，但实测 INT8 算力高达 **260.7 TOPs**（BF16 为 **132.2 TFLOPs**），官方 INT8 工具链主要面向 LLM，DiT / Wan2.2 仍停留在 BF16。

`zw810e-infra` 的定位非常克制：**只补这七块正交缺口，不侵入系统 PyTorch/vLLM，全部提供可逆 Hook、原生 C++/CUDA/HGCC 源码与上游 PR 补丁。**

---

## 二、真武 810E 实机摸底：六个值得提前知道的硬件与 SDK 细节

在写第一行 kernel 之前，我们在空闲 `PPU-ZW810E`（`64 MPs @ 1700 MHz`、`64 MiB L2`、`96 GiB HBM2e`、`PCIe Gen5 x8`、`vsolar_0` 300 Gbps SolarRDMA、`PPU_SDK 2.0.0` / `v2.1.0`）上做了一轮完整探针，发现了六个对工程落地影响极大的事实：

1. **算力与精度天花板**：`4096^3` 矩阵乘实测 BF16 为 **`132.2 TFLOPs`**（`1.040 ms`），`torch._scaled_mm` FP8 明确报错不支持（仅 M890 / `ppu_15` 支持原生 FP8），而 **`torch._int_mm` INT8 实测达 `260.7 TOPs`（`0.527 ms`，`1.97×` BF16）**。这直接决定了 810E 上视频/DiT 推理最划算的量化路径就是动态 W8A8 INT8。
2. **CUDA-free 原生 HGCC 编译**：除了 `nvcc -arch=sm_80`，使用 `/usr/local/PPU_SDK/bin/clang++ -x hggc --offload-arch=ppu001 -std=c++17 -O2 -fPIC -shared -L/usr/local/PPU_SDK/lib -lhggcrt1` 可以**完全不引入任何 CUDA 头文件**直接编译 `.cu`/`.hg` 源码。注意 `hgcc` 包装脚本默认目标架构偏向 `ppu0015` 且不接受 `-shared`，在 810E 上需显式使用 `clang++ -x hggc --offload-arch=ppu001`。
3. **`vsolar_0` SolarRDMA 的 64 MiB VRAM MR 硬限制**：对超过 64 MiB 的显存直接调用 `RegUserMr` 会返回 `BAREX_ERR_MR (3)`；同时开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 的 VMM 显存与 RDMA/IPC 存在冲突，且 810E VMM 分配粒度为 `8 MiB`。
4. **SDK 运行时与显存接口细节**：非登录 Shell 若未先 `source /usr/local/PPU_SDK/envsetup.sh`，`import torch` 会因缺少 `libhggcrt1.so` 刷屏报错；`cudaMemGetInfo` 在空闲卡上会出现 `free > total`（实测 `+19.29 MiB`），写显存审计脚本时必须做钳位修正。
5. **BF16 批间数值漂移**：实测 810E 上 `4096×4096` / `8192×8192` 线性层在 Batch-1 与 Batch-N 间的 BF16 最大绝对误差可达 **`0.0078125 / 0.015625`**，Attention 亦有 **`0.000488`** 漂移。
6. **跨容器版本 ABI 兼容**：在 CUDA 12.8 宿主机与 CUDA 13.0 容器间分发仅依赖 Driver API（`cuInit`、`cuPointerGetAttribute`、`cuMemRetainAllocationHandle`）的通信共享库时，避免链接 `libcudart` 而只链接 `-lcuda -laccl_barex -libverbs` 可以直接跨版本加载运行。

我们把上述探针全部固化进了零依赖命令 **`ppu-opt doctor [--json]`**（不 source SDK、不装 `torch` 也能运行），让新机器上线前 1 秒钟就能扫清所有环境坑。

---

## 三、七大模块架构与实机验证结果

### 1. Track 1：`LMCache-for-PPU` & `ppu_kvcacheio`（PCIe Gen5 x8 跑满 90%）

针对小页 KV Cache 卸载瓶颈，我们用原生 `uint4`（16B 对齐）GPU Staging 融合核替代逐页拷贝，并在单一 kernel 内完成跨全部 32 层的聚散搬运，同时实现双缓冲异步逐层预取（Mode C）：

- **PCIe Gen5 x8 Pinned 实测天花板**：H2D **`28.98 GB/s`（90.6%）** / D2H **`28.51 GB/s`（89.1%）**，对比 pageable 内存（`13.75 / 13.94 GB/s`）翻倍。
- **32 层 vLLM Paged KV 卸载（`64 MiB`, BF16, FlashAttention NHD）**：

| 页大小 | Naive Python (`H2D / D2H`) | C++ 逐页 `cudaMemcpyAsync` | **LMCache 32L 原生融合 (`H2D / D2H`)** | 加速比（vs Naive / vs C++） |
| :---: | :---: | :---: | :---: | :---: |
| **`8 KB`** | `1.20 / 1.25 GB/s` | `3.92 / 3.84 GB/s` | **`24.22 / 25.66 GB/s`** | **`20.2× / 20.6×`** · `6.2× / 6.7×` |
| **`16 KB`** | `2.10 / 2.23 GB/s` | `5.99 / 5.50 GB/s` | **`24.39 / 26.02 GB/s`** | **`11.6× / 11.7×`** · `4.1× / 4.7×` |
| **`64 KB`** | `9.62 / 10.34 GB/s` | `12.89 / 12.97 GB/s` | **`24.62 / 26.07 GB/s`** | **`2.56× / 2.52×`** · `1.91× / 2.01×` |

- **Mode C 异步逐层预取**：在合成 32 层 GQA 模型（直接执行 32 层联合 causal FlashAttention-2，无单层外推）上，16K–64K 前缀实现了 **`95.8%–96.83%`** 的 DMA-计算重叠率（有效带宽 `28.87–28.96 GB/s`），并提供通过 `git apply --check` 的上游 `LMCache` v0.4.7 补丁。

---

### 2. Track 2：`VeOmni` & WAM / VLA 多模态训练核（真实 5.00B `Wan2.2-TI2V-5B` 省显存 8.51 GiB）

我们实现了四个支持完整 `fwd + bwd` PyTorch Autograd 的原生融合核：
- **`fused_vision_rope_3d`**：支持零拷贝任意 stride `qkv.unbind()` 及 half-split / interleaved DiT 布局（`2.31×–5.74×` vs Eager）；
- **`fused_swiglu`**：采用 Cody-Waite log2 + `frexp`/`ldexp` 消除大负/大正门控下溢与上溢（`5.29×–6.47×`，有效带宽高达 **`1,865.1 GB/s`**）；
- **`fused_rmsnorm`**：单遍寄存器缓存前向 + 确定性无原子两阶段反向（`3.62×–7.96×`，`884.1 GB/s`）；
- **`fused_dit_adaln_modulate`**：单 kernel 融合 LayerNorm/RMSNorm 与 `(1 + scale) * norm(x) + shift` 调制（`5.83×–6.98×`，`688.2 GB/s`）。

更重要的是，我们不仅在合成模型上测了数据，还在 **真实 5.00B `Wan2.2-TI2V-5B`（30 层，`dim=3072`, `ffn=14336`，全量 825 个 `safetensors` 权重 `strict=True` 加载）** 上完成了 BF16 端到端训练前反向验证（启用 61 次 AdaLN + 120 次 QK-RMSNorm + 30 次 3D 轴向视频 RoPE）：

| 序列规格 (`text_len=128`) | `fwd` (Eager → Fused) | `fwd + bwd` (Eager → Fused) | 峰值显存 (`fwd + bwd`) | 数值一致性 (`fwd` / `dx` cos) |
| --- | :---: | :---: | :---: | :---: |
| **`S=1536`** (`F=4, H=32, W=48`) | `157.98 → 129.28 ms` (**`1.222×`**) | `500.34 → 423.16 ms` (**`1.182×`**) | `21,325.8 → 19,141.3 MiB` (**`-2.13 GiB / -10.24%`**) | `0.999777` / `0.999929` |
| **`S=3072`** (`F=8, H=32, W=48`) | `316.85 → 265.37 ms` (**`1.194×`**) | `1,056.52 → 894.37 ms` (**`1.181×`**) | `32,840.8 → 24,123.0 MiB` (**`-8.51 GiB / -26.55%`**) | `0.999786` / `0.999903` |

在 `S=3072` 时，仅通过消除中间激活张量，单卡峰值 HBM 就直接省下 **8.51 GiB（-26.55%）**，同时 `fwd+bwd` 提速 **1.18×**。

---

### 3. Track 7：`ppu_int8_dit` — 释放 810E 260.7 TOPs INT8 加速 5.00B Wan2.2 视频推理

这是本次最具 810E 芯片特色的模块。既然 810E 没有原生 FP8、但 INT8 Tensor Core 吞吐高达 BF16 的近两倍，我们构建了一套面向 DiT / Wan2.2 / VLA 的**动态 W8A8 INT8 推理引擎**：

- **三个零主机同步（CUDA Graph 安全）融合核**（同时支持 `nvcc -arch=sm_80` 与 CUDA-free `clang++ -x hggc --offload-arch=ppu001` 双编译）：
  1. `fused_dynamic_quant_int8`：单遍寄存器缓存 + 512B 合并 `uint4` 写出 + 可选融合 SmoothQuant `inv_smooth_scale`（`6.88×` vs Eager，`676.7 GB/s`）；
  2. `fused_adaln_dynamic_quant_int8`：把 LayerNorm/RMSNorm、AdaLN 调制与动态 INT8 量化合为一遍，**零中间 BF16 激活写回 HBM**（`4.09×` vs Eager），并且 Q/K/V 共享同一份预量化 INT8 激活；
  3. `fused_int32_dequant_epilogue`：融合 `INT32 GEMM` 反量化、bias、DiT gate 与残差相加 `out = residual + gate * (c_int32 * row_scale * col_scale + bias)`，在 FP64 精度内做 scale 乘积防溢出，带宽实测高达 **`1,518.3 GB/s`（`7.58×` vs Eager）**。
- **工程防呆设计**：
  - 针对 `torch.int8` 含 `-128` 时超大 `K` 累加可能绕回 `int32` 符号位的问题，设置严格安全阈值 `K <= 131071`（`INT32_MAX // (128 * 128)`），超限自动切分块累加；
  - 核内自带极值 FP64 回退（即便遇到 `±1e20` 交替输入或 `(+Inf) * 0 -> NaN` 调制溢出的极端边界也不会崩溃）；
  - `enable_dit_int8_inference()` / `restore_dit_int8_inference()` 采用两阶段事务提交与按边回滚，自动保留 `patch_embedding`、`time_embedding`、`text_embedding`、`head` 等 6 个敏感层为 BF16，并对 300 个 Block Linear 量化 + 30 个规范 Block 融合。

在 **真实 5.00B `Wan2.2-TI2V-5B`（全量 825 权重 `strict=True`）** 上的实测结果（权重显存从 `9,536.3 MiB` 压缩至 `4,861.1 MiB`，**`1.96×`**）：

| 序列规格 (`text_len=128`) | BF16 Eager | BF16 + Track 2 | **W8A8 INT8 (`ppu_int8_dit`)** | 加速比（vs Eager / vs T2） | 峰值 HBM（节省量） | `cos_sim` vs Eager |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S=1536`** (`F=4, H=32, W=48`) | `154.38 ms` | `133.71 ms` | **`88.63 ms`** | **`1.742×`** / **`1.509×`** | `9,695.5 → 5,094.5 MiB` (**`-47.46% / -4.49 GiB`**) | **`0.998996`** |
| **`S=3072`** (`F=8, H=32, W=48`) | `319.16 ms` | `275.88 ms` | **`183.81 ms`** | **`1.736×`** / **`1.501×`** | `9,845.8 → 5,310.5 MiB` (**`-46.06% / -4.43 GiB`**) | **`0.999342`** |

在不损失语义一致性（`0.9990–0.9993` 余弦相似度）的前提下，真实 5B 视频模型推理速度提升 **1.74×**、峰值显存几乎腰斩（**-47.5%**）。

---

### 4. Track 3：810E W4A16（AWQ/GPTQ）+ 批不变确定性

- **W4A16 融合核（`ppu_w4a16`）**：使用 `lop3.b32` 位解包与 `mma.sync.aligned.m16n8k16` 替代在 810E 上不可用的 Marlin。`M=1` Decode 在 `Qwen3-8B` / `Llama3-8B` / `Qwen2.5-72B` / `Llama3-70B` 典型形状上实测 **`1.79×–2.64×`** vs BF16（**`5.01×–6.62×`** vs `dequant + matmul`，逻辑带宽最高 **`1,165.2 GB/s`**，`cos = 0.999998–0.999999`）；`M >= 32` 自动切换至 512B 合并反量化 + HGBLAS。
- **批不变确定性（`ppu_opt.batch_invariant_mode()`）**：线性层 `4096×4096` / `8192×8192` 的 BF16 批间漂移从 `0.0078125 / 0.015625` 降为精确 **`0.0`**（`BS=1..64` 逐位一致）；Attention 漂移从 `0.000488` 归零的同时还带来 **`1.84×` 加速**（`0.450 ms → 0.245 ms`）。

---

### 5. Track 4：上游 `Mooncake` 修复 + 新一代 `TENT BarexTransport`（真实双节点跨机 226 Gbps）

围绕 `kvcache-ai/Mooncake@adde1b8a`，我们准备了两个可直接向上游提交的补丁：

1. **`0001-fix-barex-uninit-rpc-port.patch`**：修复 `-DUSE_BAREX=ON` 下默认新 RPC 分支未初始化 `desc.barex_port` 栈垃圾的真实 Bug，并堵住早退路径的 `sockfd` 泄漏。
2. **`0002-tent-barex-transport.patch`**：完整实现下一代 TENT `BarexTransport`——包括透明 **`64 MiB` VRAM MR 自动分块**、Fail-Closed VMM 显存守卫、每网卡 `lkey`/`rkey` 绑定、`shared_ptr` 异步安全析构、`allocateLocalMemory()` `UNSPEC` 回退、与上游双解析器完全同构的 `MC_FORCE_TCP=1`/`MC_TENT_CONF` 优先级控制，以及原生 `tebench --xport_type=barex`。

我们不仅在单机 `PPU-ZW810E` 上完成了完整上游 Mooncake TENT CMake 构建并跑通 **`172/172`** 项上游 C++ 单测和双进程 `tebench --xport_type=barex`（VRAM 64 MiB 达 **`27.27 GB/s` 写 / `24.40 GB/s` 读**），还在 **PAI-DLC 两个独立 `PPU-ZW810E` 节点（`vsolar_0` 300 Gb/s 12X EDR）** 上完成了真实跨机 RDMA 实测（全档位 SHA-256 / 0 字节差异，含 `63 MiB + 4 MiB` 跨块边界测试）：

| 传输大小 | 分块 / Spans | 跨节点 RDMA Write (`p50` / 带宽) | 跨节点 RDMA Read (`p50` / 带宽) | 完整性校验 |
| :---: | :---: | :---: | :---: | :---: |
| **`4 KiB`** | `1` | `23.7 µs` (`1.38 Gbps`) | `23.1 µs` (`1.42 Gbps`) | SHA-256 / 0 diff |
| **`1 MiB`** | `1` | `60.6 µs` (`17.31 GB/s` · `138.4 Gbps`) | `64.8 µs` (`16.19 GB/s` · `129.5 Gbps`) | SHA-256 / 0 diff |
| **`16 MiB`** | `1` | `628.9 µs` (`26.68 GB/s` · `213.4 Gbps`) | `723.3 µs` (`23.20 GB/s` · `185.6 Gbps`) | SHA-256 / 0 diff |
| **`64 MiB`** | `1` | `2.39 ms` (`28.04 GB/s` · `224.3 Gbps`) | `2.78 ms` (`24.16 GB/s` · `193.3 Gbps`) | SHA-256 / 0 diff |
| **`128 MiB`** | **`2` (2×64 MiB)** | **`4.74 ms` (`28.30 GB/s` · `226.4 Gbps`)** | **`5.51 ms` (`24.34 GB/s` · `194.7 Gbps`)** | **SHA-256 / 0 diff** |

实证了原始 128 MiB 单次注册确实触发 `BAREX_ERR_MR (3)`，而透明 `2×64 MiB` 分块几乎无损跑出 **28.30 GB/s（226.4 Gbps）** 跨机写带宽。

---

### 6. Track 5 & Track 6：`ppu-punica` Multi-LoRA 与 `ppu-opt` 剖析/审计工具链

- **`ppu-punica` Multi-LoRA（HGCC `.hg` + NVCC 双编译）**：融合 1/2/3-slice `BGMV` 与 Tensor Core `SGMV`，在 `vLLM 0.7.2` `PunicaWrapperGPU` 端到端补丁中，Decode QKV 提速 **`1.63×–1.69×`**（`M=1..64, R=32`），Prefill `M=2048` 提速 **`1.35×`**（对比 vLLM Triton）；并附带通过 `vllm-sail` `plugin_manifest.py` 与 `torch.compile(fullgraph=True)` 零图断裂验证的上游 PR 蓝图。
- **`ppu-opt profile` & `train-audit`**：一行命令抓取 Eager Launch Cliff（`< 15 µs` 碎核）、非 GEMM 胶水热点（`> 10%` 设备耗时）与隐式主机同步停顿，可选接入平头哥 Asight `--asys`；`train-audit {env|memory|timing|checkpoint}` 提供 100% 脱敏的分布式训练预检、慢节点归因与严格断点续训校验。

---

## 四、把代码打磨到生产级：多轮独立对抗审计抓出的真实坑

如果只是“跑通基准数字”，工程往往只完成了一半。在 `zw810e-infra` 中，我们对全部 7 条 Track 引入了**独立代码审查与对抗性边界探测闭环**，每一条 Track 都必须拿到无遗留缺陷的 `SOLID PASS` 才算完成。下面几个真实被抓出的边界 Bug 非常值得记录：

1. **大 `K` INT8 矩阵乘静默符号翻转**：`torch.int8` 取值包含 `-128`，当 `K=133144` 且输入 `-128`、权重 `127` 时，单行累加值超出 `INT32_MAX` 直接绕回正数 `+2130706432`。将安全阈值收紧到 `131071` 并增加分块累加后彻底根除。
2. **CUDA `fmaxf` 静默吞掉 `NaN`**：在带权重 AdaLN 融合核中，当归一化值 `2`、权重 `2e38`、调制 scale `-1` 时，`xh * w` 溢出为 `+Inf`，再乘 `1 + (-1) = 0` 变成 `NaN`；而 CUDA `fmaxf(acc, NaN)` 会直接忽略 `NaN`，导致原本依赖 `max_abs` 判断的 FP64 回退失效。最终通过每线程显式标记 + `block_reduce_or` 彻底解决。
3. **热路径校验打破 CUDA Graph 零同步承诺**：在量化封装里用 `.item()` 检查 GPU `inv_smooth_scale` 合法性，会在 `torch.cuda.set_sync_debug_mode("error")` 下报错且造成 Eager 与 CUDA Graph 行为不一致。改为核内逐元素校验并在非法 scale 时统一将 `row_scale` 置 `NaN`，既实现零主机同步又保证两种执行模式完全一致。
4. **Mooncake 配置重载的解析器语义差**：上游 `Mooncake` 对 `hp_tcp` 使用 `dumpSubtree()` 对象解析，对其他 18 种传输使用 `Config::get<bool>()`，且标量环境变量（如 `MOONCAKE_LOCAL_HOSTNAME`）也会修改配置快照。只有严格在 `MC_TENT_CONF` 实际替换文档时触发恢复、并对两类解析器分别同构处理，才能在不破坏任何既有配置语义的前提下支持 `tebench --xport_type=barex`。

---

## 五、快速复现与诚实边界

项目已配置纯 Python 轻量级 [`pyproject.toml`](../pyproject.toml)（`uv build --wheel` 自动打包全部 7 条 Track 的 C++/CUDA/HGCC 源码、补丁与脚本，无 `torch` 环境亦可直接运行 `ppu-opt doctor` / `train-audit`）：

```bash
set +u && source /usr/local/PPU_SDK/envsetup.sh
export TMPDIR=/tmp TRITON_CACHE_DIR=/tmp/zw810e_triton_cache

# 1. 可编辑安装（不改动系统 torch/vllm）
pip install --no-build-isolation --no-deps -e .

# 2. 一键编译全部 6 个原生库并运行 761 项统一测试（Tracks 1-7）
bash scripts/verify_all.sh
```

最后明确几条**实事求是的边界**：
- **单卡 vs 跨机**：Track 4 已在 2 节点 PAI-DLC 真实跨机 `vsolar_0` 实测（28.30 / 24.34 GB/s）；其余 6 条 Track 均为单卡空闲 `PPU-ZW810E` 实测。
- **真实权重 vs 合成模型**：Track 2 与 Track 7 已在真实 5.00B `Wan2.2-TI2V-5B` 全量 825 个 `safetensors` 权重上跑通端到端评测（由独立复核者校验官方分片 SHA-256 并复现）；Track 1 Mode C 预取重叠率为 32 层合成 GQA 模型实测，后续接入真实 `vllm-sail` 长上下文端到端服务仍有进一步优化空间。
- **上游协同**：Track 1（LMCache）、Track 4（Mooncake `0001`/`0002`）与 Track 5（`vllm-sail`）均已准备好可独立应用的补丁与蓝图，下一步重点是按上游社区规范逐一提交 PR 并跟进 CI 合入。
