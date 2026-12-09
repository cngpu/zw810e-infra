#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Activation / output / scale data type
typedef enum {
    PPU_W4A16_DTYPE_FP16 = 0,
    PPU_W4A16_DTYPE_BF16 = 1,
} ppu_w4a16_dtype_t;

// Kernel execution mode
typedef enum {
    PPU_W4A16_MODE_AUTO = 0,
    PPU_W4A16_MODE_DECODE = 1,
    PPU_W4A16_MODE_MARLIN_MMA = 2,
} ppu_w4a16_mode_t;

// Status codes returned by C ABI entry points
typedef enum {
    PPU_W4A16_OK = 0,
    PPU_W4A16_ERR_INVALID_ARG = 1,
    PPU_W4A16_ERR_CUDA = 2,
    PPU_W4A16_ERR_UNSUPPORTED = 3,
} ppu_w4a16_status_t;

/**
 * Fused W4A16 (INT4 weights, FP16/BF16 activations) linear projection on PPU-ZW810E (ppu_10):
 *   Y[M, N] = X[M, K] @ dequant(QWeight, Scales, Zeros)^T + Bias[N]
 *
 * 810E 512B-Coalesced Warp-Tiled Packed Layout (`qweight`):
 *   Shape: [N_tiles, K_tiles_128, 32, 4] of uint32 (contiguous uint4[N_tiles * K_tiles_128 * 32]),
 *   where N_tiles = ceil(N / 8) and K_tiles_128 = ceil(K / 128).
 *   `zeros` is uint8[N, K / group_size] holding effective zero-points in [0..16]
 *   (supports both GPTQ v1 z+1 in [1..16] without 4-bit wraparound and AWQ/GPTQ v2 in [0..15]),
 *   or NULL for symmetric INT4 (zp = 8).
 *   `bias` (when non-NULL) is contiguous matching `dtype`:
 *     - `bias_row_stride == 0`: 1D [N] (or [1, N]) broadcast across all rows
 *     - `bias_row_stride == N`: 2D [M, N] per-row bias added in FP32 before rounding to FP16/BF16.
 *   All device pointers must be 16-byte aligned.
 */
int ppu_w4a16_gemm(
    int device_id,
    void* stream,
    const void* x,
    const uint32_t* qweight,
    const void* scales,
    const uint8_t* zeros,
    const void* bias,
    void* y,
    int M,
    int N,
    int K,
    int group_size,
    int dtype,
    int mode,
    int bias_row_stride
);

/**
 * High-bandwidth W4A16 weight dequantization into [N, K] FP16/BF16 matrix:
 *   W[n, k] = (q[n, k] - zp[n, k/G]) * scales[n, k/G]
 */
int ppu_w4a16_dequantize(
    int device_id,
    void* stream,
    const uint32_t* qweight,
    const void* scales,
    const uint8_t* zeros,
    void* out_w,
    int N,
    int K,
    int group_size,
    int dtype
);

/**
 * Retrieve last error message string (thread-local static buffer).
 */
const char* ppu_w4a16_last_error(void);

#ifdef __cplusplus
}
#endif
