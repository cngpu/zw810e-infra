# zw810e-infra: Production Infrastructure Toolkit for Alibaba T-Head Zhenwu 810E (PPU)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

> **CNGPU Ecosystem:** [cngpu.org](https://cngpu.org) · Canonical cards, errata & baselines in [`cngpu/cngpu-data`](https://github.com/cngpu/cngpu-data) · Unified agent CLI in [`cngpu/cngpu-kit`](https://github.com/cngpu/cngpu-kit)

An open-source, silicon-verified infrastructure toolkit for **Alibaba T-Head Zhenwu 810E (`PPU-ZW810E` / `Beethoven` / `ppu_10`, 64 MPs, 64 MiB L2, 96 GiB HBM2e, `vsolar_0` SolarRDMA)** filling seven genuine gaps left open by the official SAIL ecosystem:

1. **Track 1 — `LMCache-for-PPU` & `ppu_kvcacheio`**: Native PPU (`sm_80`/`ppu001`) GPU-staged PCIe Gen5 x8 KV offload engine, LMCache v0.4.7 V2 drop-in `PPUGPUConnector` across all 6 paged KV layouts, Mode C double-buffered async layerwise prefetcher, and a `git apply --check`-verified upstream `LMCache` patch.
2. **Track 2 — `VeOmni` & WAM / VLA Multimodal Training Kernels (`ppu_train_ops`)**: Native `fwd+bwd` PyTorch autograd kernels (`fused_vision_rope_3d` with zero-copy non-contiguous `qkv.unbind()` and interleaved DiT layouts, Cody-Waite log2 overflow/underflow-safe `fused_swiglu`, `fused_rmsnorm`, and `fused_dit_adaln_modulate`) plus reversible `VeOmni` / HuggingFace `Qwen2.5-VL` / `Wan2.2` / `Diffusers` hooks — verified on real **5.00B `Wan2.2-TI2V-5B`** weights (`1.18×–1.22×` wall-time, `-8.51 GiB` / `-26.55%` peak HBM).
3. **Track 3 — 810E W4A16 (`ppu_w4a16`) + Batch-Invariant Determinism + `ppu-opt doctor`**: Native AWQ & GPTQ (v1/v2) W4A16 fused decode & `mma.sync.aligned.m16n8k16` kernels (replacing Marlin, which is unavailable on 810E), `batch_invariant_mode()` eliminating 810E Batch-1 vs Batch-N drift to exact `0.0`, hot-reload-safe `vLLM` AWQ/GPTQ patch, and a zero-dependency `ppu-opt doctor` CLI.
4. **Track 4 — Upstream `Mooncake` Barex Bug PR + Next-Gen `TENT BarexTransport` (`vsolar_0` SolarRDMA)**: Upstream fix for uninitialized `desc.barex_port` (`-DUSE_BAREX=ON`), next-generation Mooncake TENT `BarexTransport` (pinned against `kvcache-ai/Mooncake@adde1b8a`, full upstream CMake build + **`172/172`** upstream C++ tests + live 2-process `tebench --xport_type=barex`), transparent 64 MiB VRAM MR chunking + VMM guard, standalone `libtent_barex_ppu.so`, and **real 2-node cross-node PAI-DLC `vsolar_0` RDMA verification (`28.30 GB/s` / `226.4 Gbps` Write, `24.34 GB/s` / `194.7 Gbps` Read at 128 MiB across 2×64 MiB chunks, 0-byte mismatch)**.
5. **Track 5 — `ppu-punica` Multi-LoRA Fused Kernels (`BGMV` / `SGMV`) + `vLLM` / `vllm-sail` Integration**: Dual-build (CUDA-free T-Head HGCC `.hg` + `nvcc -arch=sm_80`) fused 1/2/3-slice decode `BGMV` and `mma.sync.aligned.m16n8k16` prefill `SGMV` kernels with IEEE-FP32 FMA accumulation, reversible `vLLM` 0.7.2 `PunicaWrapperGPU` patch (`1.63×–1.69×` decode QKV / `1.35×` prefill `M=2048` vs vLLM Triton; up to `62.89×` vs loop / `7.78×` vs padded BMM), and a compile-/manifest-/fullgraph-verified upstream `vllm-sail` PR blueprint.
6. **Track 6 — `ppu-opt profile` & Open-Source `ppu-opt train-audit`**: One-command 810E profiler (default `torch.profiler` + optional Alibaba Asight `--asys`) with automated Eager Launch Cliff, Non-GEMM Glue Hotspot, and Host Sync / `aten::copy_` Stall diagnostics, plus a 100%-sanitized distributed training auditor (`ppu-opt train-audit env|memory|timing|checkpoint`).
7. **Track 7 — `ppu_int8_dit` (810E 260.7 TOPs Dynamic W8A8 INT8 DiT / Wan2.2 Inference Engine)**: Dual-build (CUDA-free T-Head HGCC `ppu001` + `nvcc -arch=sm_80`) fused `dynamic_quant_int8`, `adaln_dynamic_quant_int8`, and `int32_dequant_epilogue` (bias + gate + residual, up to `1,518 GB/s`) + transactional reversible `PPUInt8Linear` / SmoothQuant hooks, unlocking 810E's native INT8 Tensor Cores (`1.97×` BF16) on real **5.00B `Wan2.2-TI2V-5B`** weights (**`1.74×` end-to-end speedup**, **`-47.5%` peak HBM**, `cos_sim = 0.9990–0.9993`).

> **Verification Status (`2026-12-08`, idle `PPU-ZW810E`, `PPU_SDK 2.0.0`, `torch 2.6.0+cu128` + 2-node PAI-DLC `PPU_SDK v2.1.0`, `torch 2.9.0`)**:
> **`761 / 761` unified pytest PASS** (`95` Track 1 · `149` Track 2 · `55` Track 3 · `71` Track 4 · `82` Track 5 · `17` Track 6 · `292` Track 7) + **`172 / 172`** full upstream Mooncake TENT C++ tests + **real 2-node cross-node `vsolar_0` RDMA pass** + **real 5.00B `Wan2.2-TI2V-5B` safetensors verification**, with all 7 tracks independently code-reviewed and verified on real silicon.

---

## Official & Community PPU Ecosystem (What Already Exists vs. What `zw810e-infra` Adds)

Before adopting any component here, note that T-Head, Alibaba Cloud, and the broader community **already maintain strong official/open-source PPU stacks** for core LLM serving, Mooncake PD disaggregation, and M890 RL training. **`zw810e-infra` is explicitly designed to complement — not duplicate — those official stacks:**

| Capability | Existing Official / Community Stack (Use These Directly!) | Distinct Gap Filled by `zw810e-infra` |
| --- | --- | --- |
| **Core LLM Serving (`vLLM` / `SGLang`)** | [`vllm-project/vllm-sail`](https://github.com/vllm-project/vllm-sail) (incl. native HGGC VMM `cumem_allocator` in `#411`/`#412`), [`t-head/sglang-for-sail`](https://github.com/t-head/sglang-for-sail), [`sgl-project/sglang#37519`](https://github.com/sgl-project/sglang/issues/37519) | 810E **W4A16 (AWQ/GPTQ) fused kernels** (`vllm-sail` documents Marlin as unavailable on 810E), **Multi-LoRA `ppu-punica` BGMV/SGMV kernels** (`vllm-sail` currently lacks native Punica), and **Batch-1 vs Batch-N determinism guard** (`0.0` drift) |
| **Compilers, GEMM, Attention & Collectives** | [`t-head/pytorch-for-sail`](https://github.com/t-head/pytorch-for-sail), [`triton-for-sail`](https://github.com/t-head/triton-for-sail), [`tilelang-for-sail`](https://github.com/t-head/tilelang-for-sail), [`actlize`](https://github.com/t-head/actlize), [`DeepGEMM-for-sail`](https://github.com/t-head/DeepGEMM-for-sail), [`FlashMLA-for-sail`](https://github.com/t-head/FlashMLA-for-sail), [`flash-attention-for-sail`](https://github.com/t-head/flash-attention-for-sail), [`pccl`](https://github.com/t-head/pccl), [`MoonEP-for-sail`](https://github.com/t-head/MoonEP-for-sail), [`QLean-for-SAIL`](https://github.com/t-head/QLean-for-SAIL) | **Multimodal & Embodied (VeOmni / WAM / VLA / DiT) `fwd+bwd` training kernels** (`fused_vision_rope_3d`, `fused_swiglu`, `fused_rmsnorm`, `fused_dit_adaln_modulate`) |
| **Cross-Node Mooncake RDMA & PD Disaggregation** | [`kvcache-ai/Mooncake`](https://github.com/kvcache-ai/Mooncake) (`#1045` `USE_BAREX` merged in legacy engine, `#6088` fast path), [Alibaba Cloud 810E Mooncake + BAREX Guide](https://help.aliyun.com/zh/document_detail/3184855.html), `vllm-sail` (`#414`/`#462`), [`flitai-io/gpuworks`](https://github.com/flitai-io/gpuworks/blob/master/docs-en/how-to/pd-disaggregation.md) | **Upstream Mooncake `barex_port` bug fix + Next-Gen TENT `BarexTransport`** (upstream TENT currently has no Barex backend) with transparent 64 MiB MR chunking, **plus `LMCache` PPU/HGGC KV offloading** (`ppu_kvcacheio`) |
| **RL Post-Training (`verl` / `slime` / `Miles` / `ROLL`)** | [`flytiger-eco/sail-train-recipes`](https://github.com/flytiger-eco/sail-train-recipes) (`#29` verl, `#22` slime on 8× M890), [`flytiger-eco/miles-for-sail`](https://github.com/flytiger-eco/miles-for-sail) ([upstream `#4992`](https://github.com/radixark/miles/pull/4992)), [`alibaba/ROLL`](https://github.com/alibaba/ROLL) (`#172`/`#489`/`#518`) | **810E Batch-Invariant Rollout Determinism** (eliminating `0.015625` BF16 decode & `0.000488` attention drift) + **`ppu-opt doctor` / `profile` / `train-audit`** silicon/SDK/RDMA/VMM/CPFS diagnostics |
| **Multimodal Training & Video/DiT Inference (`VeOmni` / Wan2.2 / WAM / VLA)** | [`ByteDance-Seed/VeOmni`](https://github.com/ByteDance-Seed/VeOmni) currently has **no PPU backend**, and official INT8/FP8 serving stacks focus on LLMs (810E lacks native FP8 but has **260.7 TOPs** native INT8) | Native PPU `fwd+bwd` multimodal training kernels (`ppu_train_ops`) **plus `ppu_int8_dit` dynamic W8A8 INT8 DiT/Wan2.2 inference engine** (`1.74×` faster, `-47.5%` peak HBM on real 5.0B `Wan2.2-TI2V-5B`) |

---

## Verified Uncontended Silicon Results (`PPU-ZW810E`)

All single-node numbers below were measured sequentially on an **idle 1× `PPU-ZW810E`** (`64 MPs`, `64 MiB L2`, `96 GiB HBM2e @ 1800 MHz`, `PCIe Gen5 x8`, `96 GiB Host RAM`, `vsolar_0`, `PPU_SDK 2.0.0`, `torch 2.6.0+cu128`). Track 4 cross-node RDMA numbers were measured on **2 distinct PAI-DLC `PPU-ZW810E` pods** (`PPU_SDK v2.1.0`, `torch 2.9.0`, `vsolar_0` 300 Gb/s 12X EDR). Raw JSONs live in `results/`.

### Track 1 — `LMCache-for-PPU` & `ppu_kvcacheio` (`95/95` pytest, `results/track1_kvcacheio.json`)

- **PCIe Gen5 x8 Pinned Ceiling**: **`28.98 GB/s` H2D (`90.6%` of 32 GB/s)** / **`28.51 GB/s` D2H (`89.1%`)** vs `13.75 / 13.94 GB/s` pageable.
- **Matched 32-Layer vLLM Paged KV Offload (`64 MiB`, BF16, FlashAttention NHD)**:

| Page Size | Naive Python (`H2D / D2H`) | C++ Scattered `cudaMemcpyAsync` | Mode B `uint4` Staged | **LMCache 32L Native (`H2D / D2H`)** | Speedup vs Naive / vs C++ Scattered |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`8 KB`** | `1.20 / 1.25 GB/s` | `3.92 / 3.84 GB/s` | `19.47 / 19.40 GB/s` | **`24.22 / 25.66 GB/s`** | **`20.2× / 20.6×`** · **`6.2× / 6.7×`** |
| **`16 KB`** | `2.10 / 2.23 GB/s` | `5.99 / 5.50 GB/s` | `19.44 / 19.40 GB/s` | **`24.39 / 26.02 GB/s`** | **`11.6× / 11.7×`** · **`4.1× / 4.7×`** |
| **`64 KB`** | `9.62 / 10.34 GB/s` | `12.89 / 12.97 GB/s` | — | **`24.62 / 26.07 GB/s`** | **`2.56× / 2.52×`** · **`1.91× / 2.01×`** |
| **`128 KB`** | `19.04 / 19.72 GB/s` | `16.05 / 15.59 GB/s` | — | **`24.56 / 26.04 GB/s`** | **`1.29× / 1.32×`** · **`1.53× / 1.67×`** |

- **Mode C Async Layerwise Prefetcher** (synthetic 32-layer GQA BF16 transformer using direct 32-layer joint bottom-right causal FlashAttention-2, zero 1-layer extrapolation):
  - **16K prefix (`1.0 GiB` KV) + 512 suffix**: **`95.8%`** DMA-compute overlap (`28.87 GB/s`), **`19.19×`** synthetic causal TTFT speedup (`2,381.0 ms → 124.0 ms`), `1.29×` vs serial restore (`64 MiB` GPU ping-pong VRAM).
  - **32K prefix (`2.0 GiB` KV) + 512 suffix**: **`96.05%`** overlap (`28.90 GB/s`), **`32.83×`** TTFT speedup (`6,235.5 ms → 189.9 ms`).
  - **64K prefix (`4.0 GiB` KV) + 512 suffix**: **`96.83%`** overlap (`28.96 GB/s`), **`57.70×`** TTFT speedup (`18,521.1 ms → 321.0 ms`), `1.45×` vs serial restore (`256 MiB` GPU ping-pong VRAM).
- **Upstream LMCache Patch**: [`integrations/lmcache_ppu/upstream_pr_patch.md`](integrations/lmcache_ppu/upstream_pr_patch.md) passes `git apply --check` cleanly against `LMCache/LMCache@e541035`.

### Track 2 — `VeOmni` & WAM / VLA Multimodal Training Kernels (`149/149` pytest, `results/track2_train_ops.json`)

| Kernel (`fwd + bwd`, BF16/FP16) | Speedup vs Eager | Speedup vs `torch.compile` | Peak Logical Effective Bandwidth | Key Properties |
| --- | :---: | :---: | :---: | --- |
| **`fused_vision_rope_3d`** | **`2.31× – 5.74×`** | `0.85× – 1.22×` | `452.6 GB/s` | Zero-copy arbitrary-stride `qkv.unbind()`, half-split & interleaved DiT layouts |
| **`fused_swiglu`** | **`5.29× – 6.47×`** | **`1.03× – 1.61×`** | **`1,865.1 GB/s`** | Cody-Waite log2 + `frexp`/`ldexp` overflow/underflow-safe (`g = -1000..+88`), split & packed |
| **`fused_rmsnorm`** | **`3.62× – 7.96×`** | **`1.23× – 2.71×`** | `884.1 GB/s` | Single-pass register-cached `fwd` + deterministic atomic-free 2-stage `bwd` |
| **`fused_dit_adaln_modulate`** | **`5.83× – 6.98×`** (`2.54×–2.96×` vs FP32 `F.layer_norm`) | **`1.14× – 1.86×`** | `688.2 GB/s` | LayerNorm/RMSNorm + `(1+scale)*norm(x)+shift`, `[B, H]` & `[B, S, H]` conditioning |

- **Synthetic 12-Layer `WamDiTModel`** (FastWAM / Wan2.2-1.3B dims, `B=2, S=1024, H=1536, BF16`): **`1.45×` fwd** (`23.21 → 16.03 ms`), **`1.32×` fwd+bwd** (`71.70 → 54.27 ms`), and **`-37.6%` (`-1,539 MiB`) peak `torch.cuda.max_memory_allocated()`** (`4,096.1 → 2,556.7 MiB`).
- **Real 5.00B `Wan2.2-TI2V-5B` Weights Verification** (`results/track2_wan22_5b_real_weights.json`, 30 layers, `dim=3072`, `ffn=14336`, all **825** safetensors loaded `strict=True`, `BF16`):

| Sequence Shape (`text_len=128`) | `fwd` Eager → Fused | `fwd + bwd` Eager → Fused | Peak HBM (`fwd + bwd`) | Parity (`fwd` / `dx` cos) |
| --- | :---: | :---: | :---: | :---: |
| **`S=1536`** (`F=4, H=32, W=48`) | `157.98 → 129.28 ms` (**`1.222×`**) | `500.34 → 423.16 ms` (**`1.182×`**) | `21,325.8 → 19,141.3 MiB` (**`-2.13 GiB / -10.24%`**) | `0.999777` / `0.999929` |
| **`S=3072`** (`F=8, H=32, W=48`) | `316.85 → 265.37 ms` (**`1.194×`**) | `1,056.52 → 894.37 ms` (**`1.181×`**) | `32,840.8 → 24,123.0 MiB` (**`-8.51 GiB / -26.55%`**) | `0.999786` / `0.999903` |

### Track 3 — 810E W4A16 (AWQ/GPTQ) + Batch-Invariant Determinism + `ppu-opt doctor` (`55/55` pytest, `results/track3_w4a16_det.json`)

- **W4A16 AWQ & GPTQ (`ppu_marlin_decode` / `mma_m16` / `dequant_matmul`, `cos = 0.999998–0.999999`)**:

| Layer Shape | `M=1` Decode (Logical GB/s) | `M=1` vs BF16 / vs `deq+mm` | `M=4..16` `mma_m16` vs BF16 / vs `deq+mm` |
| --- | :---: | :---: | :---: |
| `Qwen3-8B_mlp` (`4096×12288`, `24.75 MiB` W4) | `0.0223 ms` (**`1,165.2 GB/s`**) | **`2.64×`** / **`6.62×`** | **`1.01× – 1.16×`** / **`2.50× – 2.88×`** |
| `Llama3-8B_mlp` (`4096×14336`, `28.88 MiB` W4) | `0.0266 ms` (**`1,138.4 GB/s`**) | **`2.36×`** / **`6.22×`** | **`1.02× – 1.12×`** / **`2.65× – 2.94×`** |
| `Qwen2.5-72B_proj` (`8192×8192`, `33.0 MiB` W4) | `0.0357 ms` (**`969.2 GB/s`**) | **`1.79×`** / **`5.01×`** | `0.74× – 0.84×` / **`1.85× – 2.09×`** |
| `Llama3-70B_mlp` (`8192×28672`, `115.5 MiB` W4) | `0.1138 ms` (**`1,064.7 GB/s`**) | **`1.83×`** / **`5.28×`** | `0.79× – 0.85×` / **`2.12× – 2.30×`** |

  *(At `M >= 32`, `auto` cleanly hands off to fast 512B-coalesced dequant + cuBLAS/HGBLAS GEMM; cached-dequant BF16 baselines are reported alongside in `results/track3_w4a16_det.json`.)*
- **810E Batch-Invariant Determinism (`ppu_opt.batch_invariant_mode()`)**:
  - Linear `4096×4096` / `8192×8192`: BF16 batch drift **`0.0078125 / 0.015625 → 0.0`** (`BS=1..64` bit-exact; `1.60×–1.85×` BS32 latency overhead).
  - Attention `decode_q1_kv2048` & `chunked_q16_kv2048`: BF16 drift **`0.000488 → 0.0`** AND **`1.84×` faster (`0.54×–0.55×` latency)** (`0.450 ms → 0.245 ms`).
- **`ppu-opt doctor [--json]`**: Runs cleanly **with or without** `PPU_SDK/envsetup.sh` sourced, catching `hgcc` default `ppu0015` arch traps, `8 MiB` VMM granularity, `cudaMemGetInfo` `free > total` (`+19.29 MiB`), `64 MiB` `vsolar_0` MR cap, `expandable_segments:True` RDMA/IPC conflicts, and CPFS `TMPDIR`/`TRITON_CACHE_DIR` `Errno 116` traps.

### Track 4 — Upstream `Mooncake` Bug PR & Next-Gen `TENT BarexTransport` (`71/71` pytest + `172/172` full upstream Mooncake C++ tests, `results/track4_mooncake_tent_2node.json`)

- **Upstream Mooncake Patches (pinned to `kvcache-ai/Mooncake@adde1b8a6aea3c4b2a230d373b9942d26a61e799`, full upstream CMake build + `172/172` C++ unit tests + live `tebench --xport_type=barex`)**:
  - [`0001-fix-barex-uninit-rpc-port.patch`](integrations/mooncake_tent_ppu/patches/0001-fix-barex-uninit-rpc-port.patch): Fixes uninitialized `desc.barex_port` stack garbage under `-DUSE_BAREX=ON` in the default new RPC mapping branch (and prevents `desc.sockfd` leak on early failure).
  - [`0002-tent-barex-transport.patch`](integrations/mooncake_tent_ppu/patches/0002-tent-barex-transport.patch): Full next-gen TENT `BarexTransport` backend with transparent `64 MiB` VRAM MR chunking, fail-closed `cuMemRetainAllocationHandle` VMM guard, per-NIC `lkey`/`rkey` binding, `shared_ptr<BarexRuntimeCore>` safe async teardown, `"barex"` routing in `tent/config/transfer-engine.json`, `allocateLocalMemory` `UNSPEC` fallback, `MC_FORCE_TCP=1` / `MC_TENT_CONF` precedence alignment, and `tebench --xport_type=barex` support (**`172/172`** upstream C++ tests across 7 suites + live 2-process `tebench --backend=tent --metadata_type=p2p --xport_type=barex` reaching **`27.27 GB/s` Write / `24.40 GB/s` Read** at 64 MiB VRAM and byte-exact DRAM `--check_consistency=true`).
- **Real 2-Node Cross-Node PAI-DLC `vsolar_0` SolarRDMA Verification (`2×1` `PPU-ZW810E`, `300 Gb/s` 12X EDR, `PPU_SDK v2.1.0`, `results/track4_mooncake_tent_2node.json`)**:
  - Empirically confirmed raw `128 MiB` VRAM `RegUserMr` fails with `BAREX_ERR_MR (3)` while transparent `2×64 MiB` chunking succeeds cleanly across both `channels=1` and `channels=4`, including `63 MiB + 4 MiB` boundary-crossing `spans=2` transfers (`write_sha256_match=true`, `read_diff_bytes=0`).

| Payload Size | Chunks / Spans | Cross-Node RDMA Write (`p50` / BW) | Cross-Node RDMA Read (`p50` / BW) | Integrity |
| :---: | :---: | :---: | :---: | :---: |
| **`4 KiB`** | `1` | `23.7 µs` (`1.38 Gbps`) | `23.1 µs` (`1.42 Gbps`) | SHA-256 / 0 diff |
| **`64 KiB`** | `1` | `25.4 µs` (`2.58 GB/s` · `20.6 Gbps`) | `25.3 µs` (`2.59 GB/s` · `20.7 Gbps`) | SHA-256 / 0 diff |
| **`1 MiB`** | `1` | `60.6 µs` (`17.31 GB/s` · `138.4 Gbps`) | `64.8 µs` (`16.19 GB/s` · `129.5 Gbps`) | SHA-256 / 0 diff |
| **`4 MiB`** | `1` | `186.9 µs` (`22.45 GB/s` · `179.6 Gbps`) | `198.6 µs` (`21.12 GB/s` · `168.9 Gbps`) | SHA-256 / 0 diff |
| **`16 MiB`** | `1` | `628.9 µs` (`26.68 GB/s` · `213.4 Gbps`) | `723.3 µs` (`23.20 GB/s` · `185.6 Gbps`) | SHA-256 / 0 diff |
| **`64 MiB`** | `1` | `2.39 ms` (`28.04 GB/s` · `224.3 Gbps`) | `2.78 ms` (`24.16 GB/s` · `193.3 Gbps`) | SHA-256 / 0 diff |
| **`128 MiB`** | **`2` (2×64 MiB)** | **`4.74 ms` (`28.30 GB/s` · `226.4 Gbps`)** | **`5.51 ms` (`24.34 GB/s` · `194.7 Gbps`)** | **SHA-256 / 0 diff** |

### Track 5 — `ppu-punica` Multi-LoRA Kernels (`BGMV` / `SGMV`) + `vLLM` / `vllm-sail` (`82/82` pytest, `results/track5_punica.json`)

- **Dual Native Compiler Support**: Compiles cleanly with **both** CUDA-free T-Head HGCC (`clang++ -x hggc --offload-arch=ppu001`, zero CUDA include paths) and `nvcc -arch=sm_80`, with IEEE-FP32 FMA inner products and bit-exact `-1` base-only token preservation.
- **Standalone Multi-LoRA Kernel Speedups (`PPU-ZW810E`, BF16, `repeats=25`)**:
  - **Fused 3-Slice QKV Decode (`BGMV`)**: up to **`62.89×`** vs PyTorch per-adapter loop (`M=64, H=4096, R=16`: `0.0847 ms`) and **`7.78×`** vs pre-allocated padded BMM (`M=64, H=8192, R=64`: `0.2151 ms`, **`721.4 GB/s`** logical effective bandwidth).
  - **Single-Slice `bgmv_shrink` / `bgmv_expand`**: up to **`45.91×`** vs loop / **`11.73×`** vs padded BMM (`1,202.2 GB/s` logical effective bandwidth at `M=64, H=8192, R=64`).
  - **Tensor Core `sgmv_shrink` / `sgmv_expand` (`mma.sync.aligned.m16n8k16`)**: **`1.50×–5.14×`** vs loop and **`1.12×–3.41×`** vs padded BMM.
- **End-to-End `vLLM 0.7.2` `PunicaWrapperGPU` Patch (`H=4096, slices=[4096,1024,1024], R=32, repeats=25`)**:

| vLLM Workload | `vLLM` Triton (`ms`) | **`ppu-punica` Patched (`ms`)** | Speedup vs `vLLM` Triton |
| --- | :---: | :---: | :---: |
| Decode QKV (`M=1, R=32`) | `0.2663` | **`0.1576`** | **`1.69×`** |
| Decode QKV (`M=32, R=32`) | `0.2671` | **`0.1607`** | **`1.66×`** |
| Decode QKV (`M=64, R=32`) | `0.2686` | **`0.1645`** | **`1.63×`** |
| Prefill QKV (`M=2048, 16 segs, R=32`) | `0.4800` | **`0.3551`** | **`1.35×`** |

- **Upstream `vllm-sail` PR Blueprint**: [`kernels/ppu_punica/upstream_vllm_sail_pr.md`](kernels/ppu_punica/upstream_vllm_sail_pr.md) verified against `vllm-sail@9fc95319` (`plugin_manifest.py` `.hg` parsing, `pytorch-for-sail` 2.11 Stable ABI compile/link, padding-safe V1 gather/scatter, and live `torch.compile(fullgraph=True)` smoke test with `0` graph breaks).

### Track 6 — `ppu-opt profile` & Sanitized `ppu-opt train-audit` (`17/17` Track 6 + `55/55` Track 3 pytest, `results/track6_profile_audit.json`)

- **`ppu-opt profile [--asys] [--top N] [--max-steps K] [--json-out FILE] -- <cmd>`**:
  - Default `torch.profiler` mode captures device kernels, union device busy time, host-to-device idle gap, eager vs CUDA Graph launch counts, and flags **Eager Launch Cliff** (`< 15 µs`), **Slow Non-GEMM Glue Hotspots** (`> 10%` device time), and **Blocking Host Sync / `aten::copy_` Stalls** (`.item()`/`.cpu()`/pageable copies). On `benchmarks/bench_track6_profile_demo.py --mode antipatterns`, flags all 3 patterns (`55.05%` glue time, `8.34 µs` mean kernel, `24` scalar syncs, `99.66%` host-device gap).
  - Optional `--asys` mode wraps Alibaba Asight (`asys profile` + `asys stats -f csv`), reporting clean `0.41%` glue time / `0` false-positive findings on the clean GEMM demo (`max_steps=2`), and gracefully returning `status="unavailable"` when `asys` is absent.
- **`ppu-opt train-audit {env|memory|timing|checkpoint}`**: 100% open-source sanitized distributed training auditor covering CPFS/env/RDMA/VMM preflight, HBM headroom & `free > total` quirk correction, complete-rank per-step straggler attribution (`world_size` consistency & malformed-row quarantine), and strict symlink-safe checkpoint resume readiness (`STRICT_RESUME_READY` vs `INCOMPLETE_REJECTED`).

### Track 7 — `ppu_int8_dit`: 810E Dynamic W8A8 INT8 DiT / Wan2.2 Inference Engine (`292/292` pytest, `results/track7_int8_dit.json`)

- **Why INT8 on 810E**: `PPU-ZW810E` (`sm_80` / `ppu_10`) does not support native FP8 `torch._scaled_mm`, but delivers **`258.1–260.7 TOPs`** native INT8 Tensor Core throughput (`1.97×` BF16 `132.2 TFLOPs`). `ppu_int8_dit` compiles cleanly under **both** `nvcc -arch=sm_80` and CUDA-free T-Head HGCC (`clang++ -x hggc --offload-arch=ppu001`) with zero CUDA host syncs (CUDA Graph safe), FP64 overflow guards for extreme finite values, `K <= 131071` INT32 accumulator safety, and transactional reversible hooks (`enable_dit_int8_inference` / `restore_dit_int8_inference`).
- **Standalone Kernel & Linear Speedups (`PPU-ZW810E`, BF16)**:
  - `fused_dynamic_quant_int8` (`S=3072, K=14336`): **`6.88×`** vs PyTorch eager (`1.3428 → 0.1953 ms`, `676.7 GB/s`).
  - `fused_adaln_dynamic_quant_int8` (`S=4096, H=3072`): **`4.09×`** vs PyTorch eager (`0.5747 → 0.1404 ms`, `269.2 GB/s`).
  - `fused_int32_dequant_epilogue` (`S=3072, N=14336`, bias + gate + residual): **`7.58×`** vs PyTorch eager (`1.7595 → 0.2322 ms`, **`1,518.3 GB/s`**).
  - `PPUInt8Linear` (`S=3072, 14336×3072`): **`1.67×`** end-to-end / **`1.95×`** prequantized vs BF16 (`258.1 TOPs` raw `_int_mm`, `cos_sim = 0.99991–0.99993`); fused `AdaLN + Quant + QKV` (`S=4096, H=3072`): **`1.74×`** vs BF16 eager (`cos_sim = 0.99992`).
- **Real 5.00B `Wan2.2-TI2V-5B` Weights End-to-End Inference** (`results/track7_int8_dit.json`, all **825** safetensors loaded `strict=True`, `300` block linears quantized W8A8 + `30` blocks fused, `6` sensitive layers kept BF16; weights `9,536.3 → 4,861.1 MiB`, **`1.96×`** compression):

| Sequence Shape (`text_len=128`) | BF16 Eager | BF16 + Track 2 | **W8A8 INT8 (`ppu_int8_dit`)** | Speedup (vs Eager / vs T2) | Peak HBM (Saved) | `cos_sim` vs Eager |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S=1536`** (`F=4, H=32, W=48`) | `154.38 ms` | `133.71 ms` | **`88.63 ms`** | **`1.742×`** / **`1.509×`** | `9,695.5 → 5,094.5 MiB` (**`-47.46%` / `-4.49 GiB`**) | **`0.998996`** |
| **`S=3072`** (`F=8, H=32, W=48`) | `319.16 ms` | `275.88 ms` | **`183.81 ms`** | **`1.736×`** / **`1.501×`** | `9,845.8 → 5,310.5 MiB` (**`-46.06%` / `-4.43 GiB`**) | **`0.999342`** |

---

## Repository Layout

| Path | Purpose |
| --- | --- |
| `kernels/ppu_kvcacheio/` | Track 1: Native PPU (`sm_80`/`ppu001`) `uint4` GPU-staged PCIe Gen5 x8 KV DMA engine, LMCache multi/single-layer kernels, per-stream OOB tracking, and Mode C async layerwise prefetcher. |
| `integrations/lmcache_ppu/` | Track 1: Drop-in LMCache v0.4.7 V2 `PPUGPUConnector`, `vLLMOffloadAdapter`, and `git apply --check`-verified `upstream_pr_patch.md`. |
| `kernels/train_ops/` | Track 2: Native `fwd+bwd` PyTorch autograd training kernels (`fused_vision_rope_3d`, `fused_swiglu`, `fused_rmsnorm`, `fused_dit_adaln_modulate`). |
| `integrations/veomni_ppu/` | Track 2: Reversible `enable_veomni_ppu_ops()` (VeOmni / HuggingFace Qwen2.5-VL) and `enable_wam_dit_ppu_ops()` (Wan2.2 / Diffusers / `WamDiTModel`) hooks. |
| `kernels/w4a16_marlin/` | Track 3: Native 810E W4A16 (AWQ & GPTQ v1/v2) `lop3.b32` + `mma.sync.aligned.m16n8k16` kernels, FP32 bias epilogue, and zero-requantization repackers. |
| `integrations/mooncake_tent_ppu/` | Track 4: Upstream Mooncake patches (`0001`, `0002`), standalone `libtent_barex_ppu.so` (`tent_barex_engine.{h,cpp}` + `barex_bridge.py`), and 2-node PAI-DLC `run_2node_barex_worker.py`. |
| `kernels/ppu_punica/` | Track 5: Dual HGCC + NVCC `ppu-punica` Multi-LoRA `BGMV`/`SGMV` kernels, reversible `vLLM` `PunicaWrapperGPU` patch, and `vllm-sail` PR blueprint. |
| `ppu_opt/` | Tracks 3 & 6: `batch_invariant_mode()`, `apply_vllm_w4a16_patch()`, `ppu-opt doctor`, `ppu-opt profile [--asys]`, and sanitized `ppu-opt train-audit`. |
| `kernels/ppu_int8_dit/` | Track 7: Dual HGCC + NVCC 810E W8A8 INT8 DiT/Wan2.2 inference kernels (`dynamic_quant`, `adaln_dynamic_quant`, `int32_dequant_epilogue`), `PPUInt8Linear`, SmoothQuant, and transactional reversible hooks. |
| `tests/`, `benchmarks/`, `results/`, `scripts/` | 761-test unified `pytest` suite across Tracks 1–7, isolated silicon benchmarks, verified JSONs (incl. 2-node DLC RDMA & real 5.0B `Wan2.2-TI2V-5B`), and one-command `scripts/verify_all.sh`. |

---

## Quick Start (Zhenwu 810E)

```bash
# Always source PPU SDK first (required for libhggcrt1.so on PPU_SDK 2.0)
set +u && source /usr/local/PPU_SDK/envsetup.sh
export TMPDIR=/tmp TRITON_CACHE_DIR=/tmp/zw810e_triton_cache

# 1. Editable install (no system torch/vllm mutation)
pip install --no-build-isolation --no-deps -e .

# 2. Run environment diagnostics & profiling
ppu-opt doctor
ppu-opt train-audit env
ppu-opt profile --top 10 --max-steps 2 -- python3 benchmarks/bench_track6_profile_demo.py --mode antipatterns

# 3. Build all 6 native libraries & run all 761 unified verification tests
bash scripts/verify_all.sh

# 4. (Optional) Re-run isolated sequential silicon benchmarks (Tracks 1-7)
RUN_BENCHMARKS=1 bash scripts/verify_all.sh
```
