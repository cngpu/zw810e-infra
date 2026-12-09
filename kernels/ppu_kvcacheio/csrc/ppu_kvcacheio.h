/*
 * ppu_kvcacheio — Native PPU-ZW810E KV Cache DMA & LMCache Packing Library
 *
 * Pure extern "C" ABI (zero PyTorch C++ ABI dependency) targeting Alibaba T-Head
 * PPU-ZW810E (Beethoven / ppu_10 / sm_80, 64 MPs, 64 MB L2, 96 GiB HBM2e,
 * PCIe Gen5 x8 ~32 GB/s theoretical, 3 async copy engines).
 */

#ifndef PPU_KVCACHEIO_H_
#define PPU_KVCACHEIO_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Transfer direction constants */
enum PPUKVTransferDirection {
    PPU_KV_H2D = 0,  /* Host (Pinned CPU) -> Device (PPU HBM2e) */
    PPU_KV_D2H = 1,  /* Device (PPU HBM2e) -> Host (Pinned CPU) */
    PPU_KV_D2D = 2   /* Device -> Device */
};

/* Mode A coalescing modes */
enum PPUKVCoalesceMode {
    PPU_KV_COALESCE_NONE = 0,     /* Direct per-page cudaMemcpyAsync loop */
    PPU_KV_COALESCE_IN_ORDER = 1, /* Merge adjacent contiguous runs in order */
    PPU_KV_COALESCE_SORT = 2      /* Sort (src, dst) pairs then merge contiguous runs */
};

/* Paged KV cache layouts (aligned with upstream LMCache EngineKVFormat) */
enum PPUKVLayout {
    /* vLLM FlashAttention NHD: per layer [2, num_blocks, block_size, num_kv_heads, head_dim] */
    PPU_KV_LAYOUT_2_NB_BS_NH_HS = 1,
    /* vLLM FlashInfer NHD: per layer [num_blocks, 2, block_size, num_kv_heads, head_dim] */
    PPU_KV_LAYOUT_NB_2_BS_NH_HS = 2,
    /* MLA: per layer [num_blocks, block_size, head_dim] (kv_dim = 1) */
    PPU_KV_LAYOUT_MLA_NB_BS_HS = 3,
    /* vLLM FlashAttention HND: per layer [2, num_blocks, num_kv_heads, block_size, head_dim] */
    PPU_KV_LAYOUT_2_NB_NH_BS_HS = 6,
    /* vLLM FlashInfer HND: per layer [num_blocks, 2, num_kv_heads, block_size, head_dim] */
    PPU_KV_LAYOUT_NB_2_NH_BS_HS = 7,
    /* Separate K and V tensors per layer: 2*num_layers ptrs [k_0..k_{L-1}, v_0..v_{L-1}],
     * each [num_blocks, block_size, num_kv_heads, head_dim] */
    PPU_KV_LAYOUT_SEPARATE_KV_NB_BS_NH_HS = 100
};

/* LMCache contiguous buffer layout */
enum PPULMCacheBufLayout {
    PPU_LMC_LAYOUT_2LTD = 0, /* [kv_dim, num_layers, num_tokens, token_bytes] (standard LMCache KV_2LTD) */
    PPU_LMC_LAYOUT_L2TD = 1  /* [num_layers, kv_dim, num_tokens, token_bytes] */
};

/* Flags for ppu_lmcache_*_kv_transfer */
enum PPULMCacheTransferFlags {
    PPU_LMC_FLAG_NONE = 0,
    /* Skip synchronous host-side validation when caller passes device-only slot_mapping_d
     * and guarantees slots are already validated and free of -1 holes (H2D async fast path). */
    PPU_LMC_FLAG_SKIP_HOST_SLOT_FETCH = 1 << 0
};

/* ============================================================================
 * Pinned Host Memory & Runtime Utilities
 * ============================================================================ */

void* ppu_kv_alloc_pinned(size_t bytes);
int ppu_kv_free_pinned(void* ptr);
int ppu_kv_register_host(void* ptr, size_t bytes);
int ppu_kv_unregister_host(void* ptr);

/* Returns 1 if ptr is CUDA/PPU pinned host memory, 0 if pageable/unknown, <0 on error. */
int ppu_kv_is_pinned_host(const void* ptr);

/* Returns human-readable CUDA/PPU error string for status code. */
const char* ppu_kv_get_error_string(int err_code);

/* Release per-device internal descriptor ring buffers & events cleanly. */
int ppu_kv_release_scratch(int device_id);

/* Synchronize optional stream and consume any device-side OOB slot error flag
 * recorded by async LMCache kernels. Returns cudaErrorInvalidValue (1) if any
 * OOB slot was encountered, 0 otherwise. */
int ppu_kv_consume_oob_error(int device_id, void* cuda_stream);

/* Query PPU device properties (asyncEngineCount, multiProcessorCount, etc.). */
int ppu_kv_get_device_info(
    int device_id,
    int* out_major,
    int* out_minor,
    int* out_mp_count,
    int* out_async_engine_count,
    int* out_l2_bytes,
    size_t* out_total_mem_bytes
);

/* ============================================================================
 * Mode A: Direct / Contiguous-Run Coalesced PCIe DMA Engine
 * ============================================================================ */
int ppu_kv_transfer_coalesced(
    const uint64_t* src_ptrs,
    const uint64_t* dst_ptrs,
    int num_tensors,
    const int64_t* src_page_ids,
    const int64_t* dst_page_ids,
    int num_pages,
    size_t page_bytes,
    size_t src_page_stride_bytes,
    size_t dst_page_stride_bytes,
    int direction,
    int coalesce_mode,
    int device_id,
    void* cuda_stream,
    int* out_num_runs
);

/* ============================================================================
 * GPU-Only Vectorized uint4 Gather / Scatter (used by Mode C & custom pipelines)
 * ============================================================================ */
int ppu_kv_gather_gpu_only(
    void* staging_dst,
    const uint64_t* src_ptrs,
    int num_tensors,
    const int64_t* src_page_ids_h,
    const int64_t* src_page_ids_d,
    int num_pages,
    size_t page_bytes,
    size_t src_page_stride_bytes,
    int device_id,
    void* cuda_stream
);

int ppu_kv_scatter_gpu_only(
    const uint64_t* dst_ptrs,
    const void* staging_src,
    int num_tensors,
    const int64_t* dst_page_ids_h,
    const int64_t* dst_page_ids_d,
    int num_pages,
    size_t page_bytes,
    size_t dst_page_stride_bytes,
    int device_id,
    void* cuda_stream
);

/* ============================================================================
 * Mode B: Vectorized uint4 GPU Staging Gather/Scatter + Bulk PCIe Gen5 x8 DMA
 * ============================================================================ */
int ppu_kv_transfer_staged(
    const uint64_t* src_ptrs,
    const uint64_t* dst_ptrs,
    int num_tensors,
    const int64_t* src_page_ids_h,
    const int64_t* dst_page_ids_h,
    const int64_t* gpu_page_ids_d,
    int num_pages,
    size_t page_bytes,
    size_t src_page_stride_bytes,
    size_t dst_page_stride_bytes,
    int direction,
    void* gpu_staging_buf,
    size_t gpu_staging_bytes,
    void* host_staging_buf,
    size_t host_staging_bytes,
    int host_is_contiguous,
    int num_host_threads,
    int device_id,
    void* cuda_stream
);

/* ============================================================================
 * LMCache-Native Multi-Layer & Single-Layer KV Transfer Kernels
 *
 * Exact PPU-ZW810E equivalent of LMCache csrc/cuda/mem_kernels.cu:
 *   - Validates 0 <= slot < page_buffer_size and rejects duplicate positive H2D slots
 *   - Preserves -1 hole positions in caller's host buffer during staged D2H
 *     (copies ONLY valid contiguous token runs back to host!)
 *   - Supports KV_2LTD ([kv_dim, num_layers, num_tokens, hidden_dim]) and L2TD
 *   - Supports BF16, FP16, FP8 (float8_e4m3fn), FP32, INT8 (byte-generic uint4)
 * ============================================================================ */
int ppu_lmcache_multi_layer_kv_transfer(
    void* kv_buffer,
    int kv_buffer_on_device,
    const uint64_t* paged_kv_ptrs_h,
    const uint64_t* paged_kv_ptrs_d,
    int num_layers,
    const int64_t* slot_mapping_h,
    const int64_t* slot_mapping_d,
    int num_tokens,
    int skip_prefix_n_tokens,
    size_t token_bytes,
    int page_buffer_size,
    int block_size,
    size_t head_bytes,
    int64_t block_stride_bytes,
    int direction,
    int kv_layout,
    int lmc_layout,
    int flags,
    void* gpu_staging_buf,
    size_t gpu_staging_bytes,
    int device_id,
    void* cuda_stream
);

int ppu_lmcache_single_layer_kv_transfer(
    void* lmc_layer_buffer,
    int kv_buffer_on_device,
    uint64_t paged_kv_ptr_0,
    uint64_t paged_kv_ptr_1,
    const int64_t* slot_mapping_h,
    const int64_t* slot_mapping_d,
    int num_tokens,
    size_t token_bytes,
    int page_buffer_size,
    int block_size,
    size_t head_bytes,
    int64_t block_stride_bytes,
    int direction,
    int kv_layout,
    int token_major,
    int flags,
    void* gpu_staging_buf,
    size_t gpu_staging_bytes,
    int device_id,
    void* cuda_stream
);

#ifdef __cplusplus
}
#endif

#endif /* PPU_KVCACHEIO_H_ */
