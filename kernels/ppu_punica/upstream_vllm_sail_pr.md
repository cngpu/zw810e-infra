# Upstream Integration Guide & PR Blueprint for `vllm-project/vllm-sail`

## Target Upstream Pin & Motivation

In [`vllm-project/vllm-sail`](https://github.com/vllm-project/vllm-sail) (verified against `vllm-sail@9fc95319` and pinned upstream vLLM commit **`baf1dbedbdfdd45ef1f77740c7a9752b520998c0`** in `.github/vllm-main-verified.commit`), `PPUPlatform` (`vllm_sail/platform.py`) currently inherits `get_punica_wrapper` directly from `vllm.platforms.cuda.NvmlCudaPlatform`:

```python
# vllm_sail/platform.py (current main)
# Deliberately inherited from NvmlCudaPlatform (do not re-implement):
# ..., get_punica_wrapper, ...
```

At pinned vLLM commit `baf1dbed`, upstream `PunicaWrapperGPU` (`vllm/lora/punica_wrapper/punica_gpu.py`) unifies multi-slice LoRA execution around `LoRAKernelMeta` (`self.token_mapping_meta` and `self.prompt_mapping_meta`) and fused Triton `lora_shrink` / `lora_expand` kernels (with `lora_bias_stacked` removed from `add_expand` and `add_lora_linear`). However, on Alibaba T-Head **PPU-ZW810E (`ppu_10` / `sm_80`)**, Triton's generic LoRA kernels still suffer from JIT compilation overhead, Split-K global atomics, and suboptimal coalescing on 810E's 64 MPs and 512-byte warp transactions.

Following `vllm_sail/patch/README.md`'s **Escalation Order**:
> 1. A registry / registration API (`torch.library` / `_ppu_C` stable ABI)
> 2. A platform hook (`PPUPlatform.get_punica_wrapper`)
> 3. An attention backend
> 4. Only then, a runtime patch

Multi-LoRA Punica acceleration belongs cleanly at **Tier 1 + Tier 2** — **zero runtime monkey-patching required upstream**!

---

## Upstream Architecture in `vllm-project/vllm-sail`

### 1. Native Plugin Kernels (`csrc/plugin/lora/` -> `vllm_sail._C`)

Add `csrc/plugin/lora/punica_ppu.h` (copied from `kernels/ppu_punica/csrc/punica_ppu.h`), `csrc/plugin/lora/punica_ppu.hg` (copied/symlinked from `kernels/ppu_punica/csrc/punica_ppu.cu`, which already includes a CUDA-free `#if defined(__HGGC__) && !defined(__NVCC__)` HGCC header/runtime mapping `<hggc_runtime.h>`, `<hggc_fp16.h>`, `<hggc_bf16.h>`, `__ppu_bfloat16`, `hggcStream_t`, `hggcError_t`, `hggcGetDevice`/`hggcSetDevice`/`hggcGetLastError` so it compiles directly as `.hg` under `vllm-sail`'s CUDA-free HGCC toolchain with zero `<cuda_*.h>` dependency), `csrc/plugin/lora/punica_gather_scatter.h` + `csrc/plugin/lora/punica_gather_scatter.hg` (pure CUDA-free HGCC `<hggc_runtime.h>` active-segment V1 gather/scatter kernels with overflow-free segment bounds), and `csrc/plugin/lora/punica_ops.cpp` implementing and registering four stable-ABI ops under `vllm_sail`'s plugin-private namespace `_ppu_C` (Phase-1 decision D2 — never under upstream `vllm` / `_C`, mirroring `csrc/plugin/ppu_bindings.cpp`).

Key design details for **`torch.compile(fullgraph=True)`**, **pinned `t-head/pytorch-for-sail` 2.11 Stable ABI**, and **`baf1dbed`** parity:
- **Explicit mutability annotations**: `Tensor(a!)[] y_list` on both shrink schemas and `Tensor(a!) y` on both expand schemas.
- **No-LoRA fast-exit inside C++ op**: `no_lora_flag_cpu` (1-element CPU `torch.bool` tensor, mirroring `baf1dbed` `lora_shrink_op.py#L258-L278`) is passed directly into the C++ op, which checks `*no_lora_flag_cpu.const_data_ptr<bool>()` (using `t-head/pytorch-for-sail`'s Stable ABI typed read-only accessor `torch::stable::Tensor::const_data_ptr<T>()`) and returns early (without zeroing `y_list`) or zeroes `y_list` and launches the `extern "C"` `ppu_punica_*` kernel — **zero `.item()` graph breaks** in Python!
- **Pinned Stable ABI compliance**: `punica_ops.cpp` uses ONLY APIs present in `t-head/pytorch-for-sail` 2.11 (`torch::stable::Tensor`, `const_data_ptr`, `mutable_data_ptr`, `size`, `stride`, `dim`, `get_device_index`, `device`, `element_size`, `torch::stable::empty`, `torch::stable::zero_`) and global `::get_current_cuda_stream(dev)` from `csrc/upstream/torch_utils.h` (never `vllm::get_current_cuda_stream`, `torch::stable::sort`, or `torch::stable::index_select`).
- **Padding-safe V1 gather/scatter**: `punica_gather_scatter.hg` iterates strictly over active segments (`lora_indices[s] >= 0 && seg_lens[s] > 0`, `seg_indptr[s] <= k < seg_indptr[s] + seg_lens[s]`), so inactive `-1` rows and V1 CUDA-graph padding rows (where `token_indices_sorted_by_lora_ids` may contain stale indices) are **never** read or overwritten!
- **Accumulator epilogue control (`cast_acc_before_add`)**: Inner products use **higher-precision IEEE FP32 FMA accumulation** (matching PyTorch FP32 reference, cuBLAS, and NVIDIA Punica CUDA), while `cast_acc_before_add` matches `baf1dbed` `kernel_utils.py#L199-L233` epilogue rounding before residual addition.

```cpp
// csrc/plugin/lora/punica_gather_scatter.h
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Gather active LoRA segments from src[orig_row, :] into dst[k, :] for
// 0 <= s < num_segs with lora_indices[s] >= 0 and seg_lens[s] > 0,
// where seg_indptr[s] <= k < seg_indptr[s] + seg_lens[s] and
// orig_row = token_indices_sorted[k]. Inactive & padding rows are never touched.
int ppu_punica_gather_active_segments(
    int device_id,
    void* stream,
    const void* src,
    int64_t src_stride_m,
    void* dst,
    int64_t dst_stride_m,
    const void* seg_indptr,
    const void* seg_lens,
    const void* lora_indices,
    const void* token_indices_sorted,
    int idx_is_int64,
    int sorted_idx_is_int64,
    int num_segs,
    int M_total,
    int cols,
    int elem_bytes);

// Scatter active LoRA segments from src[k, :] back into dst[orig_row, :] for
// 0 <= s < num_segs with lora_indices[s] >= 0 and seg_lens[s] > 0.
// Inactive & padding rows in dst are never touched.
int ppu_punica_scatter_active_segments(
    int device_id,
    void* stream,
    const void* src,
    int64_t src_stride_m,
    void* dst,
    int64_t dst_stride_m,
    const void* seg_indptr,
    const void* seg_lens,
    const void* lora_indices,
    const void* token_indices_sorted,
    int idx_is_int64,
    int sorted_idx_is_int64,
    int num_segs,
    int M_total,
    int cols,
    int elem_bytes);

#ifdef __cplusplus
}
#endif
```

```cpp
// csrc/plugin/lora/punica_gather_scatter.hg
// Dual CUDA-free HGCC (.hg) and NVCC (.cu) active-segment gather/scatter helper.
#include "punica_gather_scatter.h"
#include "punica_ppu.h"

#if defined(__HGGC__) && !defined(__NVCC__)
#include <hggc_runtime.h>
using punica_gs_stream_t = hggcStream_t;
using punica_gs_err_t = hggcError_t;
static constexpr hggcError_t kPunicaGsSuccess = hggcSuccess;
#define punicaGsGetDevice hggcGetDevice
#define punicaGsSetDevice hggcSetDevice
#define punicaGsGetLastError hggcGetLastError
#else
#include <cuda_runtime.h>
using punica_gs_stream_t = cudaStream_t;
using punica_gs_err_t = cudaError_t;
static constexpr cudaError_t kPunicaGsSuccess = cudaSuccess;
#define punicaGsGetDevice cudaGetDevice
#define punicaGsSetDevice cudaSetDevice
#define punicaGsGetLastError cudaGetLastError
#endif
#include <stdint.h>

namespace {

struct ScopedDeviceGuard {
  int prev_dev = -1;
  bool switched = false;
  explicit ScopedDeviceGuard(int target_dev) {
    if (punicaGsGetDevice(&prev_dev) == kPunicaGsSuccess &&
        prev_dev != target_dev) {
      if (punicaGsSetDevice(target_dev) == kPunicaGsSuccess) {
        switched = true;
      }
    }
  }
  ~ScopedDeviceGuard() {
    if (switched && prev_dev >= 0) {
      (void)punicaGsSetDevice(prev_dev);
    }
  }
};

__device__ __forceinline__ int64_t load_idx(const void* ptr, int64_t i,
                                            int is_int64) {
  return is_int64 ? reinterpret_cast<const int64_t*>(ptr)[i]
                  : static_cast<int64_t>(
                        reinterpret_cast<const int32_t*>(ptr)[i]);
}

template <bool kIsScatter>
__global__ void active_segment_row_copy_kernel(
    const uint8_t* __restrict__ src,
    int64_t src_stride_bytes,
    uint8_t* __restrict__ dst,
    int64_t dst_stride_bytes,
    const void* __restrict__ seg_indptr,
    const void* __restrict__ seg_lens,
    const void* __restrict__ lora_indices,
    const void* __restrict__ token_indices_sorted,
    int idx_is_int64,
    int sorted_idx_is_int64,
    int M_total,
    int64_t row_bytes) {
  const int s = blockIdx.x;
  const int64_t lora_id = load_idx(lora_indices, s, idx_is_int64);
  const int64_t seg_len = load_idx(seg_lens, s, idx_is_int64);
  const int64_t seg_start = load_idx(seg_indptr, s, idx_is_int64);
  // Overflow-free segment bounds check (safe even if seg_len == INT64_MAX):
  if (lora_id < 0 || seg_start < 0 || seg_start >= M_total || seg_len <= 0) {
    return;
  }
  const int64_t max_len = static_cast<int64_t>(M_total) - seg_start;
  const int64_t eff_len = (seg_len <= max_len) ? seg_len : max_len;

  for (int64_t off = blockIdx.y; off < eff_len; off += gridDim.y) {
    const int64_t k = seg_start + off;  // Guaranteed 0 <= k < M_total without overflow
    const int64_t orig_row =
        load_idx(token_indices_sorted, k, sorted_idx_is_int64);
    if (orig_row < 0 || orig_row >= M_total) continue;

    const uint8_t* s_row = src + (kIsScatter ? k : orig_row) * src_stride_bytes;
    uint8_t* d_row = dst + (kIsScatter ? orig_row : k) * dst_stride_bytes;

    const bool aligned16 =
        ((row_bytes & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(s_row) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(d_row) & 15) == 0);
    if (aligned16) {
      const int64_t n_vec = row_bytes >> 4;
      const uint4* sv = reinterpret_cast<const uint4*>(s_row);
      uint4* dv = reinterpret_cast<uint4*>(d_row);
      for (int64_t j = threadIdx.x; j < n_vec; j += blockDim.x) {
        dv[j] = sv[j];
      }
    } else {
      const int64_t n_u16 = row_bytes >> 1;
      const uint16_t* su = reinterpret_cast<const uint16_t*>(s_row);
      uint16_t* du = reinterpret_cast<uint16_t*>(d_row);
      for (int64_t j = threadIdx.x; j < n_u16; j += blockDim.x) {
        du[j] = su[j];
      }
    }
  }
}

template <bool kIsScatter>
int launch_active_segment_copy(
    int device_id,
    void* stream,
    const void* src,
    int64_t src_stride_m,
    void* dst,
    int64_t dst_stride_m,
    const void* seg_indptr,
    const void* seg_lens,
    const void* lora_indices,
    const void* token_indices_sorted,
    int idx_is_int64,
    int sorted_idx_is_int64,
    int num_segs,
    int M_total,
    int cols,
    int elem_bytes) {
  if (num_segs <= 0 || M_total <= 0 || cols <= 0) return PPU_PUNICA_OK;
  if (!src || !dst || !seg_indptr || !seg_lens || !lora_indices ||
      !token_indices_sorted) {
    return PPU_PUNICA_ERR_INVALID_ARG;
  }
  if ((elem_bytes != 2 && elem_bytes != 4) || src_stride_m < cols ||
      dst_stride_m < cols) {
    return PPU_PUNICA_ERR_INVALID_ARG;
  }
  ScopedDeviceGuard guard(device_id);
  const dim3 grid(static_cast<unsigned int>(num_segs), 4u, 1u);
  const dim3 block(256u, 1u, 1u);
  active_segment_row_copy_kernel<kIsScatter>
      <<<grid, block, 0, static_cast<punica_gs_stream_t>(stream)>>>(
          reinterpret_cast<const uint8_t*>(src),
          src_stride_m * elem_bytes,
          reinterpret_cast<uint8_t*>(dst),
          dst_stride_m * elem_bytes,
          seg_indptr,
          seg_lens,
          lora_indices,
          token_indices_sorted,
          idx_is_int64,
          sorted_idx_is_int64,
          M_total,
          static_cast<int64_t>(cols) * elem_bytes);
  return (punicaGsGetLastError() == kPunicaGsSuccess) ? PPU_PUNICA_OK
                                                      : PPU_PUNICA_ERR_CUDA;
}

}  // namespace

extern "C" int ppu_punica_gather_active_segments(
    int device_id,
    void* stream,
    const void* src,
    int64_t src_stride_m,
    void* dst,
    int64_t dst_stride_m,
    const void* seg_indptr,
    const void* seg_lens,
    const void* lora_indices,
    const void* token_indices_sorted,
    int idx_is_int64,
    int sorted_idx_is_int64,
    int num_segs,
    int M_total,
    int cols,
    int elem_bytes) {
  return launch_active_segment_copy<false>(
      device_id, stream, src, src_stride_m, dst, dst_stride_m, seg_indptr,
      seg_lens, lora_indices, token_indices_sorted, idx_is_int64,
      sorted_idx_is_int64, num_segs, M_total, cols, elem_bytes);
}

extern "C" int ppu_punica_scatter_active_segments(
    int device_id,
    void* stream,
    const void* src,
    int64_t src_stride_m,
    void* dst,
    int64_t dst_stride_m,
    const void* seg_indptr,
    const void* seg_lens,
    const void* lora_indices,
    const void* token_indices_sorted,
    int idx_is_int64,
    int sorted_idx_is_int64,
    int num_segs,
    int M_total,
    int cols,
    int elem_bytes) {
  return launch_active_segment_copy<true>(
      device_id, stream, src, src_stride_m, dst, dst_stride_m, seg_indptr,
      seg_lens, lora_indices, token_indices_sorted, idx_is_int64,
      sorted_idx_is_int64, num_segs, M_total, cols, elem_bytes);
}
```

```cpp
// csrc/plugin/lora/punica_ops.cpp
#include "punica_gather_scatter.h"
#include "punica_ppu.h"
#include "torch_utils.h"

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/headeronly/core/ScalarType.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace {

using torch::headeronly::ScalarType;

inline bool should_skip_no_lora(const torch::stable::Tensor& no_lora_flag_cpu) {
  STD_TORCH_CHECK(no_lora_flag_cpu.is_cpu() &&
                      no_lora_flag_cpu.scalar_type() == ScalarType::Bool &&
                      no_lora_flag_cpu.numel() == 1,
                  "no_lora_flag_cpu must be a 1-element CPU bool tensor");
  return *no_lora_flag_cpu.const_data_ptr<bool>();
}

inline int to_punica_dtype(ScalarType st) {
  if (st == ScalarType::Half) return PPU_PUNICA_DTYPE_FP16;
  if (st == ScalarType::BFloat16) return PPU_PUNICA_DTYPE_BF16;
  if (st == ScalarType::Float) return PPU_PUNICA_DTYPE_FP32;
  STD_TORCH_CHECK(false, "ppu_punica supports only fp16, bf16, and fp32");
  return -1;
}

inline int index_is_int64(const torch::stable::Tensor& idx) {
  if (idx.scalar_type() == ScalarType::Int) return 0;
  if (idx.scalar_type() == ScalarType::Long) return 1;
  STD_TORCH_CHECK(false, "index tensor must be int32 or int64");
  return 0;
}

inline void extract_weight_2d_strides(const torch::stable::Tensor& w,
                                      int64_t& lora_stride,
                                      int64_t& row_stride) {
  const int64_t ndim = w.dim();
  STD_TORCH_CHECK(ndim == 3 || (ndim == 4 && w.size(1) == 1),
                  "LoRA weight must have shape [L, D_out, D_in] or [L, 1, D_out, D_in]");
  STD_TORCH_CHECK(w.stride(ndim - 1) == 1,
                  "LoRA weight inner dimension must be contiguous");
  lora_stride = w.stride(0);
  row_stride = w.stride(ndim - 2);
}

inline void validate_disjoint_shrink_outputs(
    const std::vector<torch::stable::Tensor>& y_list,
    int64_t M,
    int64_t R) {
  const size_t n = y_list.size();
  uintptr_t starts[PPU_PUNICA_MAX_SLICES];
  uintptr_t ends[PPU_PUNICA_MAX_SLICES];
  bool any_enclosing_overlap = false;
  for (size_t s = 0; s < n; ++s) {
    const auto& yi = y_list[s];
    STD_TORCH_CHECK(yi.dim() == 2 && yi.size(0) == M && yi.size(1) == R &&
                        yi.stride(1) == 1,
                    "y_list[s] must be 2D [M, R] with contiguous inner dim");
    STD_TORCH_CHECK(yi.stride(0) >= 0 && (M <= 1 || yi.stride(0) >= R),
                    "y_list[s] has zero/negative/overlapping row stride");
    const uintptr_t base = reinterpret_cast<uintptr_t>(yi.const_data_ptr());
    const uint64_t elem_b = static_cast<uint64_t>(yi.element_size());
    const uint64_t span_elems =
        (M > 0) ? (static_cast<uint64_t>(M - 1) *
                       static_cast<uint64_t>(yi.stride(0)) +
                   static_cast<uint64_t>(R))
                : 0u;
    starts[s] = base;
    ends[s] = base + static_cast<uintptr_t>(span_elems * elem_b);
    for (size_t prev = 0; prev < s; ++prev) {
      if (!(ends[s] <= starts[prev] || ends[prev] <= starts[s])) {
        any_enclosing_overlap = true;
      }
    }
  }
  if (!any_enclosing_overlap || M <= 0 || R <= 0) return;

  // Exact per-row byte-interval sweep (allows genuinely disjoint interleaved strided views,
  // rejects any actual byte overlap across slices or rows).
  std::vector<std::pair<uintptr_t, uintptr_t>> intervals;
  intervals.reserve(n * static_cast<size_t>(M));
  for (size_t s = 0; s < n; ++s) {
    const auto& yi = y_list[s];
    const uintptr_t base = reinterpret_cast<uintptr_t>(yi.const_data_ptr());
    const uint64_t elem_b = static_cast<uint64_t>(yi.element_size());
    const uint64_t row_stride_b = static_cast<uint64_t>(yi.stride(0)) * elem_b;
    const uint64_t row_bytes = static_cast<uint64_t>(R) * elem_b;
    for (int64_t m = 0; m < M; ++m) {
      const uintptr_t lo = base + static_cast<uintptr_t>(static_cast<uint64_t>(m) * row_stride_b);
      intervals.emplace_back(lo, lo + static_cast<uintptr_t>(row_bytes));
    }
  }
  std::sort(intervals.begin(), intervals.end());
  for (size_t i = 1; i < intervals.size(); ++i) {
    STD_TORCH_CHECK(intervals[i - 1].second <= intervals[i].first,
                    "y_list contains overlapping or aliased output slices");
  }
}

void ppu_bgmv_shrink_op(
    const torch::stable::Tensor& x,
    std::vector<torch::stable::Tensor> lora_a_list,
    std::vector<torch::stable::Tensor> y_list,
    const torch::stable::Tensor& lora_indices,
    const torch::stable::Tensor& no_lora_flag_cpu,
    double scale,
    bool add_inputs) {
  if (x.size(0) == 0 || should_skip_no_lora(no_lora_flag_cpu)) return;

  const int num_slices = static_cast<int>(lora_a_list.size());
  STD_TORCH_CHECK(num_slices >= 1 && num_slices <= PPU_PUNICA_MAX_SLICES &&
                      y_list.size() == lora_a_list.size(),
                  "invalid slice count for ppu_bgmv_shrink");
  STD_TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1,
                  "x must be 2D with contiguous inner dim");

  const int num_loras = static_cast<int>(lora_a_list[0].size(0));
  const int R = static_cast<int>(y_list[0].size(1));
  validate_disjoint_shrink_outputs(y_list, x.size(0), R);

  if (!add_inputs) {
    for (auto& yi : y_list) {
      torch::stable::zero_(yi);
    }
  }

  const void* w_ptrs[PPU_PUNICA_MAX_SLICES];
  int64_t w_lora_strides[PPU_PUNICA_MAX_SLICES];
  int64_t w_row_strides[PPU_PUNICA_MAX_SLICES];
  void* y_ptrs[PPU_PUNICA_MAX_SLICES];
  int64_t y_row_strides[PPU_PUNICA_MAX_SLICES];

  for (int s = 0; s < num_slices; ++s) {
    extract_weight_2d_strides(lora_a_list[s], w_lora_strides[s], w_row_strides[s]);
    w_ptrs[s] = lora_a_list[s].const_data_ptr();
    y_ptrs[s] = y_list[s].mutable_data_ptr();
    y_row_strides[s] = y_list[s].stride(0);
  }

  const int dev_idx = static_cast<int>(x.get_device_index());
  void* stream = reinterpret_cast<void*>(::get_current_cuda_stream(dev_idx));
  const int status = ppu_punica_bgmv_shrink(
      dev_idx,
      stream,
      x.const_data_ptr(),
      x.stride(0),
      w_ptrs,
      w_lora_strides,
      w_row_strides,
      y_ptrs,
      y_row_strides,
      lora_indices.const_data_ptr(),
      index_is_int64(lora_indices),
      num_slices,
      static_cast<int>(x.size(0)),
      static_cast<int>(x.size(1)),
      R,
      num_loras,
      static_cast<float>(scale),
      add_inputs ? 1 : 0,
      to_punica_dtype(x.scalar_type()),
      to_punica_dtype(y_list[0].scalar_type()));
  STD_TORCH_CHECK(status == PPU_PUNICA_OK, ppu_punica_last_error());
}

void ppu_bgmv_expand_slice_op(
    std::vector<torch::stable::Tensor> x_list,
    std::vector<torch::stable::Tensor> lora_b_list,
    torch::stable::Tensor& y,
    const torch::stable::Tensor& lora_indices,
    const torch::stable::Tensor& no_lora_flag_cpu,
    std::vector<int64_t> slice_offsets,
    std::vector<int64_t> slice_sizes,
    double scale,
    bool add_inputs,
    bool cast_acc_before_add) {
  if (y.size(0) == 0 || should_skip_no_lora(no_lora_flag_cpu)) return;

  const int num_slices = static_cast<int>(lora_b_list.size());
  STD_TORCH_CHECK(num_slices >= 1 && num_slices <= PPU_PUNICA_MAX_SLICES &&
                      x_list.size() == lora_b_list.size() &&
                      slice_offsets.size() == lora_b_list.size() &&
                      slice_sizes.size() == lora_b_list.size(),
                  "invalid slice metadata for ppu_bgmv_expand_slice");
  STD_TORCH_CHECK(y.dim() == 2 && y.stride(1) == 1,
                  "y must be 2D with contiguous inner dim");

  const void* x_ptrs[PPU_PUNICA_MAX_SLICES];
  int64_t x_row_strides[PPU_PUNICA_MAX_SLICES];
  const void* w_ptrs[PPU_PUNICA_MAX_SLICES];
  int64_t w_lora_strides[PPU_PUNICA_MAX_SLICES];
  int64_t w_row_strides[PPU_PUNICA_MAX_SLICES];
  int offsets_i32[PPU_PUNICA_MAX_SLICES];
  int sizes_i32[PPU_PUNICA_MAX_SLICES];

  const int num_loras = static_cast<int>(lora_b_list[0].size(0));
  const int R = static_cast<int>(x_list[0].size(1));
  for (int s = 0; s < num_slices; ++s) {
    STD_TORCH_CHECK(x_list[s].dim() == 2 && x_list[s].stride(1) == 1,
                    "x_list[s] must be 2D with contiguous inner dim");
    x_ptrs[s] = x_list[s].const_data_ptr();
    x_row_strides[s] = x_list[s].stride(0);
    extract_weight_2d_strides(lora_b_list[s], w_lora_strides[s], w_row_strides[s]);
    w_ptrs[s] = lora_b_list[s].const_data_ptr();
    offsets_i32[s] = static_cast<int>(slice_offsets[s]);
    sizes_i32[s] = static_cast<int>(slice_sizes[s]);
  }

  const int dev_idx = static_cast<int>(y.get_device_index());
  void* stream = reinterpret_cast<void*>(::get_current_cuda_stream(dev_idx));
  const int status = ppu_punica_bgmv_expand(
      dev_idx,
      stream,
      x_ptrs,
      x_row_strides,
      w_ptrs,
      w_lora_strides,
      w_row_strides,
      y.mutable_data_ptr(),
      y.stride(0),
      static_cast<int>(y.size(1)),
      lora_indices.const_data_ptr(),
      index_is_int64(lora_indices),
      num_slices,
      offsets_i32,
      sizes_i32,
      static_cast<int>(y.size(0)),
      R,
      num_loras,
      static_cast<float>(scale),
      add_inputs ? 1 : 0,
      cast_acc_before_add ? 1 : 0,
      to_punica_dtype(x_list[0].scalar_type()),
      to_punica_dtype(lora_b_list[0].scalar_type()));
  STD_TORCH_CHECK(status == PPU_PUNICA_OK, ppu_punica_last_error());
}

void ppu_sgmv_shrink_op(
    const torch::stable::Tensor& x,
    std::vector<torch::stable::Tensor> lora_a_list,
    std::vector<torch::stable::Tensor> y_list,
    const torch::stable::Tensor& seg_indptr,
    const torch::stable::Tensor& seg_lens,
    const torch::stable::Tensor& lora_indices,
    const torch::stable::Tensor& token_indices_sorted,
    const torch::stable::Tensor& no_lora_flag_cpu,
    double scale,
    bool add_inputs) {
  const int64_t M = x.size(0);
  if (M == 0 || should_skip_no_lora(no_lora_flag_cpu)) return;

  const int num_slices = static_cast<int>(lora_a_list.size());
  STD_TORCH_CHECK(num_slices >= 1 && num_slices <= PPU_PUNICA_MAX_SLICES &&
                      y_list.size() == lora_a_list.size(),
                  "invalid slice count for ppu_sgmv_shrink");
  STD_TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1,
                  "x must be 2D with contiguous inner dim");
  const int idx64 = index_is_int64(lora_indices);
  STD_TORCH_CHECK(index_is_int64(seg_indptr) == idx64 &&
                      index_is_int64(seg_lens) == idx64,
                  "seg_indptr, seg_lens, and lora_indices must share index dtype");
  const int sorted64 = index_is_int64(token_indices_sorted);

  const int R = static_cast<int>(y_list[0].size(1));
  validate_disjoint_shrink_outputs(y_list, M, R);

  if (!add_inputs) {
    for (auto& yi : y_list) {
      torch::stable::zero_(yi);
    }
  }

  const int dev_idx = static_cast<int>(x.get_device_index());
  void* stream = reinterpret_cast<void*>(::get_current_cuda_stream(dev_idx));
  const int num_segs = static_cast<int>(lora_indices.size(0));
  const int H = static_cast<int>(x.size(1));
  const int num_loras = static_cast<int>(lora_a_list[0].size(0));

  // Padding-safe active-segment gather into contiguous scratch buffer
  auto x_sorted =
      torch::stable::empty({M, H}, x.scalar_type(), std::nullopt, x.device());
  int status = ppu_punica_gather_active_segments(
      dev_idx, stream, x.const_data_ptr(), x.stride(0),
      x_sorted.mutable_data_ptr(), x_sorted.stride(0),
      seg_indptr.const_data_ptr(), seg_lens.const_data_ptr(),
      lora_indices.const_data_ptr(), token_indices_sorted.const_data_ptr(),
      idx64, sorted64, num_segs, static_cast<int>(M), H,
      static_cast<int>(x.element_size()));
  STD_TORCH_CHECK(status == PPU_PUNICA_OK,
                  "ppu_punica_gather_active_segments(x) failed");

  std::vector<torch::stable::Tensor> y_sorted_list;
  y_sorted_list.reserve(num_slices);
  const void* w_ptrs[PPU_PUNICA_MAX_SLICES];
  int64_t w_lora_strides[PPU_PUNICA_MAX_SLICES];
  int64_t w_row_strides[PPU_PUNICA_MAX_SLICES];
  void* y_ptrs[PPU_PUNICA_MAX_SLICES];
  int64_t y_row_strides[PPU_PUNICA_MAX_SLICES];

  for (int s = 0; s < num_slices; ++s) {
    extract_weight_2d_strides(lora_a_list[s], w_lora_strides[s], w_row_strides[s]);
    w_ptrs[s] = lora_a_list[s].const_data_ptr();
    STD_TORCH_CHECK(y_list[s].dim() == 2 && y_list[s].stride(1) == 1,
                    "y_list[s] must be 2D with contiguous inner dim");
    auto y_sorted = torch::stable::empty(
        {M, R}, y_list[s].scalar_type(), std::nullopt, y_list[s].device());
    if (add_inputs) {
      status = ppu_punica_gather_active_segments(
          dev_idx, stream, y_list[s].const_data_ptr(), y_list[s].stride(0),
          y_sorted.mutable_data_ptr(), y_sorted.stride(0),
          seg_indptr.const_data_ptr(), seg_lens.const_data_ptr(),
          lora_indices.const_data_ptr(), token_indices_sorted.const_data_ptr(),
          idx64, sorted64, num_segs, static_cast<int>(M), R,
          static_cast<int>(y_list[s].element_size()));
      STD_TORCH_CHECK(status == PPU_PUNICA_OK,
                      "ppu_punica_gather_active_segments(y) failed");
    }
    y_ptrs[s] = y_sorted.mutable_data_ptr();
    y_row_strides[s] = y_sorted.stride(0);
    y_sorted_list.push_back(std::move(y_sorted));
  }

  status = ppu_punica_sgmv_shrink(
      dev_idx,
      stream,
      x_sorted.const_data_ptr(),
      x_sorted.stride(0),
      w_ptrs,
      w_lora_strides,
      w_row_strides,
      y_ptrs,
      y_row_strides,
      seg_indptr.const_data_ptr(),
      seg_lens.const_data_ptr(),
      lora_indices.const_data_ptr(),
      idx64,
      num_segs,
      num_slices,
      static_cast<int>(M),
      H,
      R,
      num_loras,
      static_cast<float>(scale),
      add_inputs ? 1 : 0,
      to_punica_dtype(x.scalar_type()),
      to_punica_dtype(y_list[0].scalar_type()));
  STD_TORCH_CHECK(status == PPU_PUNICA_OK, ppu_punica_last_error());

  // Scatter ONLY active segments back into y_list (padding / -1 rows stay untouched)
  for (int s = 0; s < num_slices; ++s) {
    status = ppu_punica_scatter_active_segments(
        dev_idx, stream, y_sorted_list[s].const_data_ptr(),
        y_sorted_list[s].stride(0), y_list[s].mutable_data_ptr(),
        y_list[s].stride(0), seg_indptr.const_data_ptr(),
        seg_lens.const_data_ptr(), lora_indices.const_data_ptr(),
        token_indices_sorted.const_data_ptr(), idx64, sorted64, num_segs,
        static_cast<int>(M), R, static_cast<int>(y_list[s].element_size()));
    STD_TORCH_CHECK(status == PPU_PUNICA_OK,
                    "ppu_punica_scatter_active_segments(y) failed");
  }
}

void ppu_sgmv_expand_slice_op(
    std::vector<torch::stable::Tensor> x_list,
    std::vector<torch::stable::Tensor> lora_b_list,
    torch::stable::Tensor& y,
    const torch::stable::Tensor& seg_indptr,
    const torch::stable::Tensor& seg_lens,
    const torch::stable::Tensor& lora_indices,
    const torch::stable::Tensor& token_indices_sorted,
    const torch::stable::Tensor& no_lora_flag_cpu,
    std::vector<int64_t> slice_offsets,
    std::vector<int64_t> slice_sizes,
    double scale,
    bool add_inputs,
    bool cast_acc_before_add) {
  const int64_t M = y.size(0);
  if (M == 0 || should_skip_no_lora(no_lora_flag_cpu)) return;

  const int num_slices = static_cast<int>(lora_b_list.size());
  STD_TORCH_CHECK(num_slices >= 1 && num_slices <= PPU_PUNICA_MAX_SLICES &&
                      x_list.size() == lora_b_list.size() &&
                      slice_offsets.size() == lora_b_list.size() &&
                      slice_sizes.size() == lora_b_list.size(),
                  "invalid slice metadata for ppu_sgmv_expand_slice");
  STD_TORCH_CHECK(y.dim() == 2 && y.stride(1) == 1,
                  "y must be 2D with contiguous inner dim");
  const int idx64 = index_is_int64(lora_indices);
  STD_TORCH_CHECK(index_is_int64(seg_indptr) == idx64 &&
                      index_is_int64(seg_lens) == idx64,
                  "seg_indptr, seg_lens, and lora_indices must share index dtype");
  const int sorted64 = index_is_int64(token_indices_sorted);

  const int dev_idx = static_cast<int>(y.get_device_index());
  void* stream = reinterpret_cast<void*>(::get_current_cuda_stream(dev_idx));
  const int num_segs = static_cast<int>(lora_indices.size(0));
  const int H_out = static_cast<int>(y.size(1));
  const int R = static_cast<int>(x_list[0].size(1));
  const int num_loras = static_cast<int>(lora_b_list[0].size(0));

  // Gather active rows of y (preserves residual & non-slice columns; skips padding rows)
  auto y_sorted =
      torch::stable::empty({M, H_out}, y.scalar_type(), std::nullopt, y.device());
  int status = ppu_punica_gather_active_segments(
      dev_idx, stream, y.const_data_ptr(), y.stride(0),
      y_sorted.mutable_data_ptr(), y_sorted.stride(0),
      seg_indptr.const_data_ptr(), seg_lens.const_data_ptr(),
      lora_indices.const_data_ptr(), token_indices_sorted.const_data_ptr(),
      idx64, sorted64, num_segs, static_cast<int>(M), H_out,
      static_cast<int>(y.element_size()));
  STD_TORCH_CHECK(status == PPU_PUNICA_OK,
                  "ppu_punica_gather_active_segments(y) failed");

  std::vector<torch::stable::Tensor> x_sorted_list;
  x_sorted_list.reserve(num_slices);
  const void* x_ptrs[PPU_PUNICA_MAX_SLICES];
  int64_t x_row_strides[PPU_PUNICA_MAX_SLICES];
  const void* w_ptrs[PPU_PUNICA_MAX_SLICES];
  int64_t w_lora_strides[PPU_PUNICA_MAX_SLICES];
  int64_t w_row_strides[PPU_PUNICA_MAX_SLICES];
  int offsets_i32[PPU_PUNICA_MAX_SLICES];
  int sizes_i32[PPU_PUNICA_MAX_SLICES];

  for (int s = 0; s < num_slices; ++s) {
    STD_TORCH_CHECK(x_list[s].dim() == 2 && x_list[s].stride(1) == 1,
                    "x_list[s] must be 2D with contiguous inner dim");
    auto x_sorted = torch::stable::empty(
        {M, R}, x_list[s].scalar_type(), std::nullopt, x_list[s].device());
    status = ppu_punica_gather_active_segments(
        dev_idx, stream, x_list[s].const_data_ptr(), x_list[s].stride(0),
        x_sorted.mutable_data_ptr(), x_sorted.stride(0),
        seg_indptr.const_data_ptr(), seg_lens.const_data_ptr(),
        lora_indices.const_data_ptr(), token_indices_sorted.const_data_ptr(),
        idx64, sorted64, num_segs, static_cast<int>(M), R,
        static_cast<int>(x_list[s].element_size()));
    STD_TORCH_CHECK(status == PPU_PUNICA_OK,
                    "ppu_punica_gather_active_segments(x) failed");
    x_ptrs[s] = x_sorted.const_data_ptr();
    x_row_strides[s] = x_sorted.stride(0);
    x_sorted_list.push_back(std::move(x_sorted));
    extract_weight_2d_strides(lora_b_list[s], w_lora_strides[s], w_row_strides[s]);
    w_ptrs[s] = lora_b_list[s].const_data_ptr();
    offsets_i32[s] = static_cast<int>(slice_offsets[s]);
    sizes_i32[s] = static_cast<int>(slice_sizes[s]);
  }

  status = ppu_punica_sgmv_expand(
      dev_idx,
      stream,
      x_ptrs,
      x_row_strides,
      w_ptrs,
      w_lora_strides,
      w_row_strides,
      y_sorted.mutable_data_ptr(),
      y_sorted.stride(0),
      H_out,
      seg_indptr.const_data_ptr(),
      seg_lens.const_data_ptr(),
      lora_indices.const_data_ptr(),
      idx64,
      num_segs,
      num_slices,
      offsets_i32,
      sizes_i32,
      static_cast<int>(M),
      R,
      num_loras,
      static_cast<float>(scale),
      add_inputs ? 1 : 0,
      cast_acc_before_add ? 1 : 0,
      to_punica_dtype(x_list[0].scalar_type()),
      to_punica_dtype(lora_b_list[0].scalar_type()));
  STD_TORCH_CHECK(status == PPU_PUNICA_OK, ppu_punica_last_error());

  // Scatter ONLY active rows back into y (padding and -1 rows stay bit-exact untouched!)
  status = ppu_punica_scatter_active_segments(
      dev_idx, stream, y_sorted.const_data_ptr(), y_sorted.stride(0),
      y.mutable_data_ptr(), y.stride(0), seg_indptr.const_data_ptr(),
      seg_lens.const_data_ptr(), lora_indices.const_data_ptr(),
      token_indices_sorted.const_data_ptr(), idx64, sorted64, num_segs,
      static_cast<int>(M), H_out, static_cast<int>(y.element_size()));
  STD_TORCH_CHECK(status == PPU_PUNICA_OK,
                  "ppu_punica_scatter_active_segments(y) failed");
}

}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_ppu_C, m) {
  m.def(
      "ppu_bgmv_shrink(Tensor x, Tensor[] lora_a_list, Tensor(a!)[] y_list, "
      "Tensor lora_indices, Tensor no_lora_flag_cpu, float scale, bool add_inputs) -> ()");
  m.def(
      "ppu_bgmv_expand_slice(Tensor[] x_list, Tensor[] lora_b_list, Tensor(a!) y, "
      "Tensor lora_indices, Tensor no_lora_flag_cpu, int[] slice_offsets, "
      "int[] slice_sizes, float scale, bool add_inputs, bool cast_acc_before_add) -> ()");
  m.def(
      "ppu_sgmv_shrink(Tensor x, Tensor[] lora_a_list, Tensor(a!)[] y_list, "
      "Tensor seg_indptr, Tensor seg_lens, Tensor lora_indices, Tensor token_indices_sorted, "
      "Tensor no_lora_flag_cpu, float scale, bool add_inputs) -> ()");
  m.def(
      "ppu_sgmv_expand_slice(Tensor[] x_list, Tensor[] lora_b_list, Tensor(a!) y, "
      "Tensor seg_indptr, Tensor seg_lens, Tensor lora_indices, Tensor token_indices_sorted, "
      "Tensor no_lora_flag_cpu, int[] slice_offsets, int[] slice_sizes, float scale, "
      "bool add_inputs, bool cast_acc_before_add) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_ppu_C, CUDA, m) {
  m.impl("ppu_bgmv_shrink", TORCH_BOX(&ppu_bgmv_shrink_op));
  m.impl("ppu_bgmv_expand_slice", TORCH_BOX(&ppu_bgmv_expand_slice_op));
  m.impl("ppu_sgmv_shrink", TORCH_BOX(&ppu_sgmv_shrink_op));
  m.impl("ppu_sgmv_expand_slice", TORCH_BOX(&ppu_sgmv_expand_slice_op));
}
```

### 2. Plugin Wrapper & Startup FakeTensor Registration (`vllm_sail/_custom_ops.py`)

Register FakeTensor implementations under the **exact `_ppu_C::` namespace** once during **extension / platform startup** (`_ext_loaded("_C")` right after `importlib.import_module("vllm_sail._C")` defines the `_ppu_C` schemas). Never register fakes at bare import time before `vllm_sail._C` loads, and **never** call `register_fake` inside the hot op body (which triggers Dynamo `Unsupported` under `torch.compile(fullgraph=True)`). Do **not** use `vllm.utils.torch_utils.direct_register_custom_op`, which registers under `vllm::` instead of `_ppu_C::`:

```python
# vllm_sail/_custom_ops.py (diff excerpt)
_LORA_FAKES_REGISTERED = False
_PPU_LORA_OPS = (
    "ppu_bgmv_shrink",
    "ppu_bgmv_expand_slice",
    "ppu_sgmv_shrink",
    "ppu_sgmv_expand_slice",
)


def _has_ppu_lora_ops() -> bool:
    ns = getattr(torch.ops, "_ppu_C", None)
    if ns is None:
        return False
    return all(hasattr(ns, op_name) for op_name in _PPU_LORA_OPS)


def _register_ppu_lora_fakes() -> bool:
    """Register FakeTensor impls under `_ppu_C::` once during extension init (never in hot op calls)."""
    global _LORA_FAKES_REGISTERED
    if _LORA_FAKES_REGISTERED:
        return True
    if not _has_ppu_lora_ops():
        return False

    try:
        @torch.library.register_fake("_ppu_C::ppu_bgmv_shrink")
        def _ppu_bgmv_shrink_fake(
            x, lora_a_list, y_list, lora_indices, no_lora_flag_cpu, scale, add_inputs
        ):
            return None

        @torch.library.register_fake("_ppu_C::ppu_bgmv_expand_slice")
        def _ppu_bgmv_expand_slice_fake(
            x_list, lora_b_list, y, lora_indices, no_lora_flag_cpu,
            slice_offsets, slice_sizes, scale, add_inputs, cast_acc_before_add,
        ):
            return None

        @torch.library.register_fake("_ppu_C::ppu_sgmv_shrink")
        def _ppu_sgmv_shrink_fake(
            x, lora_a_list, y_list, seg_indptr, seg_lens, lora_indices,
            token_indices_sorted, no_lora_flag_cpu, scale, add_inputs,
        ):
            return None

        @torch.library.register_fake("_ppu_C::ppu_sgmv_expand_slice")
        def _ppu_sgmv_expand_slice_fake(
            x_list, lora_b_list, y, seg_indptr, seg_lens, lora_indices,
            token_indices_sorted, no_lora_flag_cpu, slice_offsets, slice_sizes,
            scale, add_inputs, cast_acc_before_add,
        ):
            return None
    except (AttributeError, RuntimeError):
        return False

    _LORA_FAKES_REGISTERED = True
    return True


def _ext_loaded(name: str) -> bool:
    loaded = _ext_state[name]
    if loaded is None:
        try:
            importlib.import_module(f"vllm_sail.{name}")
            if name == "_C":
                _register_ppu_lora_fakes()
            loaded = True
        except ImportError:
            loaded = False
        _ext_state[name] = loaded
    return bool(loaded)


def ensure_lora_ops_initialized() -> bool:
    """Called at platform startup so `_ppu_C` schemas & FakeTensor impls exist before `torch.compile`.

    Returns False cleanly if `vllm_sail._C` fails to load or is an older build lacking
    the `_ppu_C::ppu_{bgmv,sgmv}_*` schemas, so `PPUPlatform.get_punica_wrapper()`
    falls back safely to `PunicaWrapperGPU`.
    """
    try:
        if not _ext_loaded("_C"):
            return False
        return _register_ppu_lora_fakes()
    except (ImportError, AttributeError, RuntimeError):
        return False


def ppu_bgmv_shrink(
    x: torch.Tensor,
    lora_a_list: list[torch.Tensor],
    y_list: list[torch.Tensor],
    lora_indices: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    scale: float,
    add_inputs: bool = False,
) -> None:
    # Hot path: zero `.item()`, zero lazy registration — traces cleanly under `torch.compile(fullgraph=True)`.
    torch.ops._ppu_C.ppu_bgmv_shrink(
        x, lora_a_list, y_list, lora_indices, no_lora_flag_cpu, scale, add_inputs
    )


def ppu_bgmv_expand_slice(
    x_list: list[torch.Tensor],
    lora_b_list: list[torch.Tensor],
    y: torch.Tensor,
    lora_indices: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    slice_offsets: list[int],
    slice_sizes: list[int],
    scale: float,
    add_inputs: bool = True,
    cast_acc_before_add: bool = True,
) -> None:
    torch.ops._ppu_C.ppu_bgmv_expand_slice(
        x_list, lora_b_list, y, lora_indices, no_lora_flag_cpu,
        slice_offsets, slice_sizes, scale, add_inputs, cast_acc_before_add,
    )


def ppu_sgmv_shrink(
    x: torch.Tensor,
    lora_a_list: list[torch.Tensor],
    y_list: list[torch.Tensor],
    seg_indptr: torch.Tensor,
    seg_lens: torch.Tensor,
    lora_indices: torch.Tensor,
    token_indices_sorted: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    scale: float,
    add_inputs: bool = False,
) -> None:
    # Hot path for V1 `is_prefill=True` SGMV shrink: traces cleanly under `torch.compile(fullgraph=True)`.
    torch.ops._ppu_C.ppu_sgmv_shrink(
        x, lora_a_list, y_list, seg_indptr, seg_lens, lora_indices,
        token_indices_sorted, no_lora_flag_cpu, scale, add_inputs,
    )


def ppu_sgmv_expand_slice(
    x_list: list[torch.Tensor],
    lora_b_list: list[torch.Tensor],
    y: torch.Tensor,
    seg_indptr: torch.Tensor,
    seg_lens: torch.Tensor,
    lora_indices: torch.Tensor,
    token_indices_sorted: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    slice_offsets: list[int],
    slice_sizes: list[int],
    scale: float,
    add_inputs: bool = True,
    cast_acc_before_add: bool = True,
) -> None:
    # Hot path for V1 `is_prefill=True` SGMV expand: traces cleanly under `torch.compile(fullgraph=True)`.
    torch.ops._ppu_C.ppu_sgmv_expand_slice(
        x_list, lora_b_list, y, seg_indptr, seg_lens, lora_indices,
        token_indices_sorted, no_lora_flag_cpu, slice_offsets, slice_sizes,
        scale, add_inputs, cast_acc_before_add,
    )
```

### 3. Startup Wiring & Platform Hook (`vllm_sail/platform.py` matching `vllm-sail@9fc95319`)

Wire `sail_ops.ensure_lora_ops_initialized()` directly inside `PPUPlatform.import_kernels()` (`platform.py#L179-L192`), `PPUPlatform.pre_register_and_update()`, and `PPUPlatform.get_punica_wrapper()` so `_ext_loaded("_C")` + `_register_ppu_lora_fakes()` are **guaranteed** to execute at startup before any `torch.compile(fullgraph=True)` trace:

```diff
--- a/vllm_sail/platform.py
+++ b/vllm_sail/platform.py
@@ -10,7 +10,7 @@ infrastructure wholesale. Only genuine PPU differences are overridden.
 
 Deliberately inherited from ``NvmlCudaPlatform`` (do not re-implement):
 ``set_device``, ``get_current_memory_usage``, ``get_vit_attn_backend``,
-``get_punica_wrapper``, ``get_device_communicator_cls``, ``supports_fp8``,
+``get_device_communicator_cls``, ``supports_fp8``,
 ``opaque_attention_op``, ``get_static_graph_wrapper_cls``,
 ...
@@ -179,11 +179,27 @@ class PPUPlatform(NvmlCudaPlatform):
     @classmethod
     def import_kernels(cls) -> None:
         from vllm_sail import native
+        from vllm_sail import _custom_ops as sail_ops
 
         native.install()
+        sail_ops.ensure_lora_ops_initialized()
         super().import_kernels()
 
+    @classmethod
+    def pre_register_and_update(cls, parser=None) -> None:
+        from vllm_sail import _custom_ops as sail_ops
+
+        sail_ops.ensure_lora_ops_initialized()
+        super().pre_register_and_update(parser)
+
+    @classmethod
+    def get_punica_wrapper(cls) -> str:
+        from vllm_sail import _custom_ops as sail_ops
+
+        if sail_ops.ensure_lora_ops_initialized():
+            return "vllm_sail.lora.punica_ppu.PunicaWrapperPPU"
+        return "vllm.lora.punica_wrapper.punica_gpu.PunicaWrapperGPU"
```

### 4. Fullgraph-Safe `PunicaWrapperPPU` Matching `baf1dbed` (`vllm_sail/lora/punica_ppu.py`)

Key alignments with pinned vLLM `baf1dbed`:
- **Zero `.item()` / data-dependent Python branches** inside `add_shrink`, `add_expand`, and `add_lora_linear` — passes `self.token_mapping_meta.no_lora_flag_cpu` straight into `_ppu_C` custom ops so `torch.compile(fullgraph=True)` traces with **0 graph breaks**!
- **No `lora_bias_stacked` parameter** on `add_expand` / `add_lora_linear`.
- **Expand slice offsets & rounding** matching `baf1dbed` `triton_ops/utils.py#L100-L114` and `kernel_utils.py#L199-L233`:
  - Slice widths and offsets advance by **B-weight output width** (`lora_b.shape[-2]`, NOT `output_slices`).
  - FP32 intermediate `x` is cast to `y_2d.dtype` before multiply (`CAST_TYPE=True`).
  - Passes `cast_acc_before_add=True` for epilogue cast-before-add parity (while inner products execute via higher-precision IEEE FP32 FMA rather than lossy half-product truncation).

```python
# vllm_sail/lora/punica_ppu.py (excerpt matching vllm@baf1dbed, fullgraph-safe)
from typing import Any

import torch
from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
from vllm_sail import _custom_ops as sail_ops


class PunicaWrapperPPU(PunicaWrapperGPU):
    """Native PPU-ZW810E multi-LoRA Punica wrapper targeting vllm@baf1dbed."""

    @staticmethod
    def _can_use_ppu_shrink(
        y: torch.Tensor,
        x_2d: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
    ) -> bool:
        num_slices = len(lora_a_stacked)
        if num_slices < 1 or num_slices > 3:
            return False
        if not (x_2d.is_cuda and y.is_cuda):
            return False
        if x_2d.dtype not in (torch.float16, torch.bfloat16):
            return False
        if y.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
        if y.dim() != 3 or y.size(0) < num_slices or y.size(1) != x_2d.size(0):
            return False
        if x_2d.stride(-1) != 1 or y.stride(2) != 1:
            return False
        M = y.size(1)
        r = y.size(2)
        h = x_2d.size(1)
        # Reject zero/negative strides on non-singleton dims and overlapping slice/row storage
        if y.stride(0) < 0 or y.stride(1) < 0:
            return False
        if M > 1 and y.stride(1) < r:
            return False
        if y.size(0) > 1:
            slice_span = ((M - 1) * y.stride(1) + r) if M > 0 else 0
            if y.stride(0) < slice_span:
                return False
        for w in lora_a_stacked:
            if (
                not w.is_cuda
                or w.dtype != x_2d.dtype
                or w.dim() not in (3, 4)
                or (w.dim() == 4 and w.size(1) != 1)
                or w.stride(-1) != 1
                or w.size(-2) != r
                or w.size(-1) != h
            ):
                return False
        return True

    @staticmethod
    def _can_use_ppu_expand(
        y_2d: torch.Tensor,
        x: torch.Tensor,
        lora_b_stacked: tuple[torch.Tensor, ...],
        weight_sizes: list[int],
        offset_start: int,
    ) -> bool:
        num_slices = len(lora_b_stacked)
        if num_slices < 1 or num_slices > 3 or offset_start < 0:
            return False
        if not (x.is_cuda and y_2d.is_cuda):
            return False
        if y_2d.dtype not in (torch.float16, torch.bfloat16):
            return False
        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
        if x.dim() != 3 or x.size(0) < num_slices or x.size(1) != y_2d.size(0):
            return False
        if x.stride(-1) != 1 or y_2d.stride(-1) != 1:
            return False
        if offset_start + sum(weight_sizes) > y_2d.size(1):
            return False
        r = x.size(2)
        for w, sz in zip(lora_b_stacked, weight_sizes):
            if (
                not w.is_cuda
                or w.dtype != y_2d.dtype
                or w.dim() not in (3, 4)
                or (w.dim() == 4 and w.size(1) != 1)
                or w.stride(-1) != 1
                or sz <= 0
                or w.size(-2) != sz
                or w.size(-1) != r
            ):
                return False
        return True

    def _ppu_segment_meta(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract fullgraph-safe `(seg_indptr, seg_lens, lora_indices, token_indices_sorted)`
        from `self.token_mapping_meta` (`LoRAKernelMeta` at pinned vLLM `baf1dbed`).

        Note: V1 sets `is_prefill=True` even during mixed-tenant decode; all four metadata
        tensors are pre-allocated device tensors updated in `update_metadata()`, requiring
        zero host syncs or `.item()` calls during `torch.compile(fullgraph=True)`.
        Inside `_ppu_C::ppu_sgmv_{shrink,expand_slice}`, `no_lora_flag_cpu` is checked first
        and `punica_gather_scatter.hg` iterates strictly over active segments (`lora_id >= 0`,
        `seg_len > 0`), so inactive `-1` and V1 padding rows are never read or overwritten.
        """
        meta = self.token_mapping_meta
        return (
            meta.lora_token_start_loc[:-1],
            meta.num_tokens_per_lora,
            meta.active_lora_ids,
            meta.token_indices_sorted_by_lora_ids,
        )

    def add_shrink(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        scale: float,
        **kwargs: Any,
    ) -> None:
        x_2d = x if x.dim() == 2 else x.view(-1, x.shape[-1])
        if not self._can_use_ppu_shrink(y, x_2d, lora_a_stacked):
            return super().add_shrink(y, x, lora_a_stacked, scale, **kwargs)

        # Fullgraph-safe: NO `.item()` in Python! `_ppu_C::ppu_bgmv_shrink` / `ppu_sgmv_shrink`
        # checks `no_lora_flag_cpu` in C++ (returning early without zeroing on no-LoRA batches,
        # otherwise zeroing `y_list` so `-1` rows never hold uninitialized memory — matching
        # pinned vLLM `baf1dbed` `lora_shrink_op.py#L258-L296`).
        y_list = [y[i] for i in range(len(lora_a_stacked))]
        no_lora_flag_cpu = self.token_mapping_meta.no_lora_flag_cpu
        if not self.is_prefill:
            sail_ops.ppu_bgmv_shrink(
                x_2d,
                list(lora_a_stacked),
                y_list,
                self.token_lora_indices,
                no_lora_flag_cpu,
                scale,
                add_inputs=False,
            )
        else:
            sail_ops.ppu_sgmv_shrink(
                x_2d,
                list(lora_a_stacked),
                y_list,
                *self._ppu_segment_meta(),
                no_lora_flag_cpu,
                scale,
                add_inputs=False,
            )

    def add_expand(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_b_stacked: tuple[torch.Tensor, ...],
        output_slices: tuple[int, ...],
        offset_start: int = 0,
        add_inputs: bool = True,
        **kwargs: Any,
    ) -> None:
        # Note: vllm@baf1dbed has NO `lora_bias_stacked` parameter on add_expand/add_lora_linear!
        y_2d = y if y.dim() == 2 else y.view(-1, y.shape[-1])
        # Match `baf1dbed` `triton_ops/utils.py#L100-L114`: advance offsets & widths by
        # B-weight output width (`w.shape[-2]`), not `output_slices`.
        weight_sizes = [int(w.shape[-2]) for w in lora_b_stacked]
        if not self._can_use_ppu_expand(y_2d, x, lora_b_stacked, weight_sizes, offset_start):
            return super().add_expand(
                y, x, lora_b_stacked, output_slices, offset_start=offset_start,
                add_inputs=add_inputs, **kwargs,
            )

        # Match `baf1dbed` `kernel_utils.py#L199-L233`: cast FP32 intermediate `x` to `y_2d.dtype`
        # before multiply and cast accumulator to `y_2d.dtype` before residual add
        # (`cast_acc_before_add=True`), while retaining IEEE FP32 FMA inner products.
        x_cast = x.to(y_2d.dtype) if x.dtype == torch.float32 else x
        x_list = [x_cast[i] for i in range(len(lora_b_stacked))]
        offsets = []
        cur = int(offset_start)
        for sz in weight_sizes:
            offsets.append(cur)
            cur += sz

        no_lora_flag_cpu = self.token_mapping_meta.no_lora_flag_cpu
        if not self.is_prefill:
            sail_ops.ppu_bgmv_expand_slice(
                x_list,
                list(lora_b_stacked),
                y_2d,
                self.token_lora_indices,
                no_lora_flag_cpu,
                offsets,
                weight_sizes,
                1.0,
                add_inputs=bool(add_inputs),
                cast_acc_before_add=True,
            )
        else:
            sail_ops.ppu_sgmv_expand_slice(
                x_list,
                list(lora_b_stacked),
                y_2d,
                *self._ppu_segment_meta(),
                no_lora_flag_cpu,
                offsets,
                weight_sizes,
                1.0,
                add_inputs=bool(add_inputs),
                cast_acc_before_add=True,
            )

    def add_lora_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        scale: float,
        output_slices: tuple[int, ...],
        *,
        buffer: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        assert len(lora_a_stacked) == len(lora_b_stacked) == len(output_slices)
        assert buffer is None
        r = lora_b_stacked[0].size(-1)
        # Fullgraph-safe: zeroing & no-LoRA early return live inside `_ppu_C::ppu_*_shrink`
        # (matching `baf1dbed` `lora_shrink_op.py#L258-L296` with zero `.item()` graph breaks).
        buf = torch.empty((len(output_slices), x.size(0), r), dtype=torch.float32, device=x.device)
        add_inputs = kwargs.pop("add_inputs", True)
        offset_start = kwargs.pop("offset_start", 0)
        self.add_shrink(buf, x, lora_a_stacked, scale, **kwargs)
        self.add_expand(
            y, buf, lora_b_stacked, output_slices,
            offset_start=offset_start, add_inputs=add_inputs, **kwargs,
        )
```

### 5. Standalone Drop-In Compatibility (Current `vllm 0.7.2` on 810E)

For deployments running `vllm 0.7.2+cu128` (where `PunicaWrapperGPU` still accepts `lora_bias_stacked` and separates decode `bgmv_*` from prefill `sgmv_*`), `kernels/ppu_punica/vllm_lora_patch.py` provides an immediately usable, signature-verified, atomically installed, epoch-guarded refcounted, identity-checked reversible hook:

```python
from kernels.ppu_punica import apply_vllm_punica_patch, remove_vllm_punica_patch

apply_vllm_punica_patch()   # hooks vLLM 0.7.2 PunicaWrapperGPU on PPU-ZW810E
# ... serve multi-LoRA models ...
remove_vllm_punica_patch()  # identity-checked restore
```

### 6. Build Manifest (`csrc/plugin/manifest.toml`) & Validation Checklist

Register the Punica device kernels (using the `.hg` extension required by `vllm_sail/native/plugin_manifest.py` — copy `kernels/ppu_punica/csrc/punica_ppu.h` to `csrc/plugin/lora/punica_ppu.h`, copy/symlink `kernels/ppu_punica/csrc/punica_ppu.cu` to `csrc/plugin/lora/punica_ppu.hg`, and add `csrc/plugin/lora/punica_gather_scatter.h` + `csrc/plugin/lora/punica_gather_scatter.hg`) and binding translation unit (`csrc/plugin/lora/punica_ops.cpp`) in `csrc/plugin/manifest.toml` under `[[extension]] name = "_C"` (matching `vllm-sail@9fc95319/csrc/plugin/manifest.toml#L5-L8`):

```toml
# csrc/plugin/manifest.toml (excerpt)
schema = 2

[[extension]]
name = "_C"
device_sources = [
  "csrc/plugin/sampler_bf16.hg",
  "csrc/plugin/step5/step5_native_prefill_h8.hg",
  "csrc/plugin/step5/step5_native_prefill_h16.hg",
  "csrc/plugin/step5/step5_native_bindings.hg",
  "csrc/plugin/step5/step5_dsa_selector_v2_256.hg",
  "csrc/plugin/step5/step5_dsa_selector_v2_1024.hg",
  "csrc/plugin/lora/punica_ppu.hg",
  "csrc/plugin/lora/punica_gather_scatter.hg",
]
bindings = [
  "csrc/plugin/ppu_bindings.cpp",
  "csrc/plugin/step5/step5_dsa_selector_v2_bindings.cpp",
  "csrc/plugin/lora/punica_ops.cpp",
]
```

Validation & CI checklist:
- Add `tests/ppu/ops/test_punica_ppu.py` mirroring `tests/test_track5_punica.py` (including `torch.compile(fullgraph=True)` smoke tests for BOTH decode BGMV and V1 `is_prefill=True` SGMV with `no_lora_flag_cpu` and padding rows, FP32-exact `sgmv_expand` cancellation `4097 - 4096 == 1`, asymmetric GQA 3-slice fusion, bit-exact `-1` preservation, overlapping/aliased/zero-stride output rejection, int64 overflow-proof segment validation, and `PunicaWrapperPPU` vs `PunicaWrapperGPU` parity).
- Register the test target in `scripts/ci/ppu_ops_tests.json` and build targets in `csrc/plugin/manifest.toml` + `CMakeLists.txt` (`csrc/plugin/lora/punica_ppu.hg` + `csrc/plugin/lora/punica_gather_scatter.hg` + `csrc/plugin/lora/punica_ops.cpp`, `VLLM_SAIL_HG_ARCH=ppu_15;ppu_10`, strictly **without** `--use_fast_math`).
