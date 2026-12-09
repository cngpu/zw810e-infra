# Track 4: Upstream `kvcache-ai/Mooncake` Barex Bug Fix + Next-Gen `TENT BarexTransport` for PPU-ZW810E (`vsolar_0` SolarRDMA)

This package delivers two `git apply --check`-verified upstream [`kvcache-ai/Mooncake`](https://github.com/kvcache-ai/Mooncake) patches plus a standalone silicon-verified C++/Python engine (`libtent_barex_ppu.so`) and 2-node PAI-DLC `PyTorchJob` worker targeting **Alibaba T-Head PPU-ZW810E** (`ppu_10`/`sm_80`) with **SolarRDMA (`vsolar_0`, 12X × 50 Gbps = 600 Gbps, `alixpu_peermem`, `accl-barex-cuda 1.5.2`, `ali-rdma-core 2511.1-1`, `eic-sdk 1.3.9`)**.

---

## 1. Pinned Upstream Reference

| Item | Value |
| --- | --- |
| Upstream Repo | `https://github.com/kvcache-ai/Mooncake` |
| Pinned Commit SHA | `adde1b8a6aea3c4b2a230d373b9942d26a61e799` |
| Patch 1 | [`patches/0001-fix-barex-uninit-rpc-port.patch`](patches/0001-fix-barex-uninit-rpc-port.patch) |
| Patch 2 | [`patches/0002-tent-barex-transport.patch`](patches/0002-tent-barex-transport.patch) |

Both patches pass `git apply --check` cleanly (Patch 1 alone and Patch 2 stacked on Patch 1) against `adde1b8a6aea3c4b2a230d373b9942d26a61e799`. In addition, Patch 2's `tent/src/transport/barex/barex_transport.cpp` was compile-verified (`-std=c++20 -O2 -Wall -Wextra -DUSE_CUDA=1 -DUSE_BAREX=1 -DCMAKE_INCLUDE=1`) against TENT's real headers, ACCL-Barex 1.5.2 headers, and PPU CUDA 12.8 headers.

---

## 2. Upstream Patch Summaries

### Patch 1 — Fix `-DUSE_BAREX=ON` Uninitialized RPC Listen Port (`0001-fix-barex-uninit-rpc-port.patch`)
- **Bug**: In `mooncake-transfer-engine/src/transfer_engine_impl.cpp:168-231`, `desc.barex_port = findAvailableTcpPort(tmp_fd, true)` was placed exclusively inside the `if (getenv("MC_LEGACY_RPC_PORT_BINDING") || metadata_conn_string == P2PHANDSHAKE)` branch. Under the default `else` ("new RPC mapping") branch used by etcd/redis/http metadata stores, `desc.barex_port` was left completely uninitialized (reading stack garbage in `LOG(INFO)`, publishing garbage via `addRpcMetaEntry()`, and passing garbage to `XListener::NewInstance()` in `barex_transport.cpp:1537`). In addition, `TransferMetadata::RpcMetaDesc::barex_port` and `HandShakeDesc::barex_port` (`include/transfer_metadata.h`) lacked default zero-initializers, leaking stack garbage even when `USE_BAREX=0` at runtime.
- **Fix**:
  1. Zero-initialize `uint16_t barex_port{0};` in `RpcMetaDesc` and `uint16_t barex_port = 0;` in `HandShakeDesc`.
  2. Move the `#ifdef USE_BAREX` `findAvailableTcpPort(tmp_fd, true)` allocation block after the `if/else` RPC port binding block so both legacy/P2P and default new-RPC-mapping paths allocate a valid `barex_port` (and after `desc.sockfd` is bound to `desc.rpc_port`, eliminating port collision).
  3. Add a placement-new default-initialization regression test (`BarexMetadataDefaultsTest.BarexPortsAreZeroInitialized`) in `tests/transfer_metadata_test.cpp`.

### Patch 2 — Next-Gen `TENT BarexTransport` (`0002-tent-barex-transport.patch`)
- Implements `mooncake::tent::BarexTransport` matching TENT's full `Transport` interface (`install`, `uninstall`, `quiesce`, `allocateSubBatch`, `freeSubBatch`, `submitTransferTasks`, `getTransferStatus`, `addMemoryBuffer`, `removeMemoryBuffer`, `tracksLocalBuffer`, `capabilities`, `supportsParallelBatchSubmit`).
- Wired into TENT CMake (`-DUSE_BAREX=ON` -> `TENT_WITH_BAREX`, `tent_xport_barex`), `TransportType::BAREX = 19` / `TRANSPORT_BAREX`, `pybind.cpp`, `transport_loader.cpp`, `transfer_engine_impl.cpp`, `transfer-engine.json`, `transport_selector_test.cpp`, and `/sys/module/alixpu_peermem` peer-memory detection in `tent/include/tent/platform/cuda_utils.h`.
- Enforces all three empirically verified **PPU-ZW810E + `vsolar_0`** hardware invariants:
  1. **64 MiB VRAM MR Chunking**: Automatically splits VRAM buffers `> 64 MiB` into `<= 64 MiB` `XSimpleMempool::RegUserMr` chunks with reverse rollback on error — avoiding the hard `vsolar_0` `128 MiB -> ibv_reg_mr() errno=12 (ENOMEM) -> BAREX_ERR_MR` driver cap.
  2. **Fail-Closed CUDA VMM / `expandable_segments:True` Guard**: Proactively detects CUDA VMM (`cuMemCreate`/`cuMemMap`) allocations via `cuMemRetainAllocationHandle` (which returns `CUDA_SUCCESS` on all `expandable_segments:True` tensors, even `4..32 MiB` where single-slab `RegUserMr` would otherwise silently pin remappable VA pages, while `64 MiB` fails with `errno=22 EINVAL`), and rejects them fail-closed with an actionable diagnostic recommending `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`.
  3. **Multi-Chunk Boundary-Crossing Transfer Splitting**: `planBarexTransferSpans()` splits arbitrary `(local_addr, remote_addr, length)` requests across local and remote 64 MiB MR chunk boundaries (1:1, 1:N, N:1, and N:M) into exact `rw_memp_t` entries for `XChannel::WriteBatch` / `ReadBatch` with all-or-nothing submission and atomic task completion tracking.

---

## 3. Standalone Silicon-Verified Engine & Tests

Because `1023` lacks full Mooncake CMake third-party dependencies (`glog`, `yalantinglibs`), `csrc/tent_barex_engine.{h,cpp}` compiles the exact TENT `BarexTransport` core directly against `libaccl_barex.so` (`1.5.2`), `libibverbs.so` (`ali-rdma-core`), and `PPU_SDK` CUDA 12.8 into `libtent_barex_ppu.so` with a zero-dependency `ctypes` bridge (`barex_bridge.py`).

- **Tensor Lifetime & Undrained Teardown Safety (`barex_bridge.py`)**: `TentBarexBridge.register_tensor()` retains strong references to caller-owned tensors in `_registered_tensors[(addr, length)]` until `unregister_tensor()` / `unregister_buffer()` succeeds cleanly. `tent_barex_destroy()` returns `0` on clean drain and `ETIMEDOUT` if teardown abandons active/quarantined DMA; on non-zero return, `TentBarexBridge.close()` moves any remaining registered tensors into module-level `_GLOBAL_QUARANTINED_TENSORS` (preventing Python GC from freeing VRAM/host pages still referenced by hardware DMA) and raises `RuntimeError`.

### Build & Run Tests on `PPU-ZW810E`
```bash
set +u && source /usr/local/PPU_SDK/envsetup.sh >/dev/null 2>&1
bash integrations/mooncake_tent_ppu/scripts/build_and_test.sh

# Include loopback benchmark (writes results/track4_mooncake_tent.json):
RUN_BENCHMARK=1 bash integrations/mooncake_tent_ppu/scripts/build_and_test.sh
```

---

## 4. Verified Silicon Loopback Results (`PPU-ZW810E` + `vsolar_0`)

> **Measurement Scope**: All numbers below are **Single-Node `vsolar_0` Loopback** measurements recorded on real `PPU-ZW810E` (`1023`, `accl-barex 1.5.2`, `alixpu_peermem`, `results/track4_mooncake_tent.json`). Every payload size verified **0 differing bytes** on distinct zero-initialized buffers with non-trivial PRNG patterns.
> **2-Node Cross-Node PAI-DLC Status**: **Pending Coordinator DLC Run** (worker script verified in `--loopback` mode; ready for 2-node `PyTorchJob` launch after Codex audit).

### Empirical Hardware Invariants Verified on Silicon
- Raw unchunked `128 MiB` VRAM `RegUserMr`: **Fails with `BAREX_ERR_MR (3)` (`ibv_reg_mr errno=12 ENOMEM`)**.
- Automatic chunked `128 MiB` VRAM `TentBarexEngine`: **Auto-splits into `2 × 64 MiB` MRs, succeeds with `0` differing bytes**.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (`4 MiB` & `64 MiB`): **`cuMemRetainAllocationHandle` detects VMM (`True`) and fails closed**; raw `64 MiB` probe fails with **`BAREX_ERR_MR (3)` (`ibv_reg_mr errno=22 EINVAL`)**.
- Boundary-crossing `offset = 63 MiB, length = 4 MiB` (symmetric `2:2`, asymmetric `2:1` and `1:2`, batched): **`spans=2`, `0` differing bytes, `0` bytes touched outside target slice**.

### Single-Node `vsolar_0` Loopback Bandwidth & Latency (`results/track4_mooncake_tent.json`)

| Payload Size | MR Spans | VRAM-to-VRAM `WriteBatch` (`p50 μs` / `GB/s`) | VRAM-to-VRAM `ReadBatch` (`p50 μs` / `GB/s`) | Host-to-Host `WriteBatch` (`p50 μs` / `GB/s`) | Host-to-Host `ReadBatch` (`p50 μs` / `GB/s`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`4 KiB`** | `1` | `19.02 μs` / `0.215 GB/s` | `19.60 μs` / `0.209 GB/s` | `19.26 μs` / `0.213 GB/s` | `19.00 μs` / `0.216 GB/s` |
| **`64 KiB`** | `1` | `22.00 μs` / `2.979 GB/s` | `21.64 μs` / `3.029 GB/s` | `20.52 μs` / `3.194 GB/s` | `21.07 μs` / `3.110 GB/s` |
| **`1 MiB`** | `1` | `57.71 μs` / `18.170 GB/s` | `62.96 μs` / `16.654 GB/s` | `40.11 μs` / `26.141 GB/s` | `62.41 μs` / `16.802 GB/s` |
| **`4 MiB`** | `1` | `173.50 μs` / `24.174 GB/s` | `194.03 μs` / `21.617 GB/s` | `108.15 μs` / `38.782 GB/s` | `199.59 μs` / `21.014 GB/s` |
| **`16 MiB`** | `1` | `660.77 μs` / `25.391 GB/s` | `725.13 μs` / `23.137 GB/s` | `372.92 μs` / `44.989 GB/s` | `720.92 μs` / `23.272 GB/s` |
| **`64 MiB`** | `1` | `2,487.67 μs` / **`26.977 GB/s`** | `2,791.43 μs` / **`24.041 GB/s`** | `1,406.34 μs` / **`47.719 GB/s`** | `2,774.53 μs` / **`24.187 GB/s`** |
| **`128 MiB`** | **`2`** | `4,970.15 μs` / **`27.005 GB/s`** | `5,525.25 μs` / **`24.292 GB/s`** | `2,771.12 μs` / **`48.434 GB/s`** | `5,529.51 μs` / **`24.273 GB/s`** |

*(Note: Single-node VRAM-to-VRAM loopback traverses the single PPU's PCIe Gen5 x8 link on both egress and ingress (~27 GB/s effective unidirectional payload throughput, ~54 GB/s combined PCIe traffic). On a 2-node cross-node PAI-DLC run, each GPU uses its own PCIe link across the 600 Gbps `vsolar_0` fabric.)*

---

## 5. Cross-Node 2-Node PAI-DLC `PyTorchJob` Worker (`scripts/run_2node_barex_worker.py`)

Standard PAI-DLC `PyTorchJob` env vars (`MASTER_ADDR`, `MASTER_PORT`, `RANK`, `WORLD_SIZE=2`) are consumed automatically (Rank 0 starts `XListener` and publishes its `vsolar_0` IP, Barex port, and chunked MR metadata over TCP control; Rank 1 connects via `XConnector` over `vsolar_0` SolarRDMA, verifies 0-byte-mismatch across `4 KiB..128 MiB` + `63 MiB + 4 MiB` boundary crossing, and records cross-node JSON metrics):

```bash
# Local single-node loopback dry-run (verified on 1023):
set +u && source /usr/local/PPU_SDK/envsetup.sh >/dev/null 2>&1
python3 integrations/mooncake_tent_ppu/scripts/run_2node_barex_worker.py \
  --loopback --output /tmp/track4_loopback.json

# 2-node PAI-DLC PyTorchJob entrypoint (launched by coordinator after Codex sign-off):
set +u && source /usr/local/PPU_SDK/envsetup.sh >/dev/null 2>&1
export ACCL_LOG_LEVEL=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
python3 integrations/mooncake_tent_ppu/scripts/run_2node_barex_worker.py \
  --output /tmp/track4_2node_dlc_rank${RANK}.json
```
