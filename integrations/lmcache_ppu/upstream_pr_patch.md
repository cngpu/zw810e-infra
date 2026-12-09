# Upstreaming PPU-ZW810E Support into `LMCache/LMCache`

This guide documents the exact build flags, `git apply --check`-verified upstream patch, and connector contract mapping required to run **Alibaba T-Head PPU-ZW810E** (`Beethoven` / `ppu_10` / `sm_80`) with [`LMCache/LMCache`](https://github.com/LMCache/LMCache).

---

## 1. Pinned Upstream References & Connector Contract Mapping

| Target | Pinned Ref / Commit | Connector Surface |
| --- | --- | --- |
| **Upstream Build Patch** | `dev` @ `e54103500c85cff1164562dc84124935666c9cad` | Policy-driven `setup_extensions/build_profiles/cuda.py` + `csrc/cuda/mem_kernels.cu` |
| **Drop-In Connector API** | `v0.4.7` @ `307439a1d7a4eb49fcaac1b565ad5c3b3b3f918f` | `VLLMPagedMemGPUConnectorV2` (`to_gpu`, `from_gpu`, `batched_to_gpu`, `batched_from_gpu`, `from_metadata`, `vllm_cached_tokens`, `layout_hints`, `use_mla`, CPU sync) |

### Mapping `VLLMPagedMemGPUConnectorV2` (`v0.4.7`) vs `LMCacheMPConnector` (`dev`)
- On **`v0.4.7`**, vLLM workers invoke `VLLMPagedMemGPUConnectorV2` in-process (`lmcache/v1/gpu_connector/gpu_connectors.py`), passing `kvcaches`, `slot_mapping`, and `vllm_cached_tokens` to `to_gpu`/`from_gpu`/`batched_to_gpu`/`batched_from_gpu`. Our `integrations.lmcache_ppu.PPUGPUConnector` implements this exact contract natively on `ppu_kvcacheio`.
- On **`dev`**, LMCache refactored the in-process connector toward the multiprocess server architecture (`lmcache/v1/multiprocess/` + `LMCacheMPConnector` + `csrc/cuda/mp_mem_kernels.cu`), while keeping the same physical `EngineKVFormat` layouts (`csrc/engine_kv_format.h`) and `csrc/cuda/mem_kernels.cu` transfer kernels. The patch below applies cleanly to `dev` (`e54103500c85cff1164562dc84124935666c9cad`) so `lmcache.cuda_ops` builds on PPU-ZW810E.

---

## 2. Silicon & Toolchain Summary (`PPU-ZW810E`)

| Property | Value |
| --- | --- |
| Device / Arch | `PPU-ZW810E` (`sm_80` via CUDA 12.8 compat, `ppu001` via native `hgcc`) |
| Compute / Cache | 64 MPs (1700 MHz), 64 MB L2, 96 GiB HBM2e |
| DMA / Host Link | **3× Async Copy Engines**, PCIe Gen5 x8 (~32 GB/s theoretical, ~28.9 GB/s pinned bulk measured) |
| SDK Environment | `source /usr/local/PPU_SDK/envsetup.sh` (`/usr/local/PPU_SDK/release.yaml`: `2.0.0-715aa1`) |
| Critical `hgcc` Pitfall | `hgcc` defaults to `ppu0015`! Always pass `-arch=sm_80` (`nvcc`) or `--gpu-architecture=ppu001` (`hgcc`). |

### Key PPU-ZW810E Runtime Findings
1. **Adjacent `cudaHostAlloc` DMA boundary**: Two distinct `cudaHostAlloc` / `pin_memory=True` allocations that happen to land at adjacent virtual addresses cannot be spanned by a single `cudaMemcpyAsync` (the PPU DMA driver returns `cudaErrorInvalidValue`). Always issue one `cudaMemcpyAsync` per pinned allocation (or allocate a single contiguous `[2, L, T, D]` buffer).
2. **Staged Bulk DMA beats zero-copy pinned kernel reads/writes**: Packing scattered paged KV into GPU HBM2e staging via `uint4` vectorized loads/stores + issuing a single bulk `cudaMemcpyAsync` sustains ~26–27.5 GB/s across 8–128 KB pages (89–95% of bulk PCIe Gen5 x8 ceiling).
3. **Preserving `-1` holes on staged D2H**: When `slot_mapping` contains `-1` prefix/padding holes, staged D2H must copy ONLY contiguous valid token runs back to the host destination so `-1` positions are never overwritten with stale staging bytes.
4. **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` & unpinned buffers**: Disable raw pointer caching when `expandable_segments:True` is active, and bounce pageable CPU buffers through pinned staging.

---

## 3. Verified Upstream Diff (`LMCache/LMCache` `dev` @ `e54103500c85cff1164562dc84124935666c9cad`)

Verified with `git apply --check` (exit code `0`) against `LMCache/LMCache` commit `e54103500c85cff1164562dc84124935666c9cad`:

```diff
diff --git a/csrc/cuda/mem_kernels.cu b/csrc/cuda/mem_kernels.cu
index 1a587d8..35e9d87 100644
--- a/csrc/cuda/mem_kernels.cu
+++ b/csrc/cuda/mem_kernels.cu
@@ -8,7 +8,7 @@
 #include <algorithm>
 #ifdef USE_ROCM
   #include <hip/hip_fp8.h>
-#else
+#elif !defined(LMCACHE_PPU_ZW810E)
   #include <cuda_fp8.h>
 #endif
 
diff --git a/setup_extensions/build_profiles/cuda.py b/setup_extensions/build_profiles/cuda.py
index 1ed2d93..f70a95d 100644
--- a/setup_extensions/build_profiles/cuda.py
+++ b/setup_extensions/build_profiles/cuda.py
@@ -146,6 +146,14 @@ class CudaProfile(BuildProfile):
             % (max_jobs, nvcc_threads)
         )
         nvcc_flags = [flag_cxx_abi]
+        # PPU-ZW810E (Beethoven / ppu_10) targets sm_80 via CUDA 12.8 compat SDK.
+        if os.environ.get("LMCACHE_TARGET_PPU") == "1" or os.path.isdir(
+            "/usr/local/PPU_SDK/CUDA_SDK"
+        ):
+            os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0")
+            nvcc_flags.extend(
+                ["-gencode=arch=compute_80,code=sm_80", "-DLMCACHE_PPU_ZW810E=1"]
+            )
         # --threads=1 is a no-op; omit it to keep the historical command line.
         if nvcc_threads > 1:
             nvcc_flags.append(f"--threads={nvcc_threads}")
```

### Build Commands on PPU-ZW810E
```bash
source /usr/local/PPU_SDK/envsetup.sh
git checkout e54103500c85cff1164562dc84124935666c9cad
git apply lmcache_ppu_zw810e.patch
export LMCACHE_TARGET_PPU=1
export LMCACHE_CUDA_MAJOR=12
export TORCH_CUDA_ARCH_LIST="8.0"
export MAX_JOBS=2
export NVCC_THREADS=2
pip install --no-build-isolation --no-deps -e .
```

---

## 4. Drop-In Runtime Usage (`v0.4.7` Contract) Without Rebuilding `LMCache`

```python
from integrations.lmcache_ppu import PPUGPUConnector

connector = PPUGPUConnector.from_metadata(
    metadata,
    device=0,
    layout_hints={"kv_cache_layout": "NHD"},
)
# CPU offload syncs before return by default (matching VLLMPagedMemGPUConnectorV2)
connector.from_gpu(mem_obj, start=0, end=num_tokens, kvcaches=kvcaches, slot_mapping=slot_mapping)
# Batched restore supports vllm_cached_tokens prefix skip and syncs before return
connector.batched_to_gpu(
    [mem_obj], [0], [num_tokens],
    kvcaches=kvcaches,
    slot_mapping=slot_mapping,
    vllm_cached_tokens=cached_prefix_len,
)
```
