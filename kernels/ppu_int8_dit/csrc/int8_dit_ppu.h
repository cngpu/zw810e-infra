#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Tensor element data types supported by ppu_int8_dit
typedef enum {
    PPU_INT8_DIT_DTYPE_FP16 = 0,
    PPU_INT8_DIT_DTYPE_BF16 = 1,
    PPU_INT8_DIT_DTYPE_FP32 = 2,
} ppu_int8_dit_dtype_t;

// Status codes returned by C ABI entry points
typedef enum {
    PPU_INT8_DIT_OK = 0,
    PPU_INT8_DIT_ERR_INVALID_ARG = 1,
    PPU_INT8_DIT_ERR_CUDA = 2,
    PPU_INT8_DIT_ERR_UNSUPPORTED = 3,
} ppu_int8_dit_status_t;

/**
 * Kernel 1: Single-pass per-row (per-token) symmetric dynamic INT8 quantization.
 *
 *   For each row m in [0, M):
 *     val[k] = float(x[m, k]) * (inv_smooth_scale ? inv_smooth_scale[k] : 1.0f)
 *     absmax = max_{k in [0, K)} |val[k]|
 *     scale  = max(absmax / 127.0f, 1e-8f)
 *     row_scale_out[m] = scale
 *     q_out[m, k]      = int8(clamp(rintf(val[k] / scale), -127, 127))
 *
 * Layouts:
 *   x                : [M, K] (row stride x_stride_m), dtype in {FP16, BF16}
 *   inv_smooth_scale : optional [K] contiguous FP32 (or NULL)
 *   q_out            : [M, K] (row stride q_stride_m), int8
 *   row_scale_out    : [M] contiguous FP32
 */
int ppu_int8_dit_dynamic_quant(
    int device_id,
    void* stream,
    const void* x,
    int64_t x_stride_m,
    const float* inv_smooth_scale,
    int8_t* q_out,
    int64_t q_stride_m,
    float* row_scale_out,
    int64_t M,
    int64_t K,
    int x_dtype
);

/**
 * Kernel 2: Fused LayerNorm/RMSNorm + AdaLN Modulation + Per-Token Dynamic INT8 Quantization.
 *
 *   For each token row = b * S + s (b in [0, B), s in [0, S)):
 *     norm(x) = (x - mean) * rstd   (use_rms == 0, centered two-pass variance)
 *               or x * rstd         (use_rms == 1)
 *     y[k]    = (norm(x)[k] * (weight ? weight[k] : 1)) * (1 + scale[cond_row, k]) + shift[cond_row, k]
 *     if inv_smooth_scale != NULL: y[k] *= inv_smooth_scale[k]
 *     absmax  = max_{k in [0, H)} |y[k]|
 *     r_scale = max(absmax / 127.0f, 1e-8f)
 *     row_scale_out[row] = r_scale
 *     q_out[row, k]      = int8(clamp(rintf(y[k] / r_scale), -127, 127))
 *
 *   Zero intermediate BF16/FP16 [B, S, H] HBM round-trip!
 *
 * Layouts:
 *   x                : [B * S, H] (row stride x_stride_m), dtype in {FP16, BF16}
 *   scale, shift     : [B, H] (per_token_cond == 0) or [B * S, H] (per_token_cond == 1),
 *                      contiguous, dtype in {FP16, BF16, FP32}
 *   weight           : optional [H] contiguous, dtype matching cond_dtype (or NULL)
 *   inv_smooth_scale : optional [H] contiguous FP32 (or NULL)
 *   q_out            : [B * S, H] (row stride q_stride_m), int8
 *   row_scale_out    : [B * S] contiguous FP32
 */
int ppu_int8_dit_adaln_dynamic_quant(
    int device_id,
    void* stream,
    const void* x,
    int64_t x_stride_m,
    const void* scale,
    const void* shift,
    const void* weight,
    const float* inv_smooth_scale,
    int8_t* q_out,
    int64_t q_stride_m,
    float* row_scale_out,
    int64_t B,
    int64_t S,
    int64_t H,
    int per_token_cond,
    int use_rms,
    float eps,
    int x_dtype,
    int cond_dtype
);

/**
 * Kernel 3: Fused INT32 GEMM Output Dequantization + Bias + Optional DiT Gated Residual Epilogue.
 *
 *   For each (m, n) in [0, M) x [0, N):
 *     val = float(c_int32[m, n]) * row_scale[m] * col_scale[n]
 *     if bias != NULL:     val += float(bias[n])
 *     if gate != NULL:     val *= float(gate[gate_per_token ? m : (m / S), n])
 *     if residual != NULL: val += float(residual[m, n])
 *     out[m, n] = cast<out_dtype>(val)
 *
 * Layouts:
 *   c_int32   : [M, N] (row stride c_stride_m), int32
 *   row_scale : [M] contiguous FP32
 *   col_scale : [N] contiguous FP32
 *   bias      : optional [N] contiguous, dtype in {FP16, BF16, FP32} (or NULL)
 *   gate      : optional [B, N] (gate_per_token == 0) or [M, N] (gate_per_token == 1),
 *               contiguous, dtype in {FP16, BF16, FP32} (or NULL)
 *   residual  : optional [M, N] (row stride res_stride_m), dtype == out_dtype (or NULL)
 *   out       : [M, N] (row stride out_stride_m), dtype in {FP16, BF16}
 */
int ppu_int8_dit_dequant_epilogue(
    int device_id,
    void* stream,
    const int32_t* c_int32,
    int64_t c_stride_m,
    const float* row_scale,
    const float* col_scale,
    const void* bias,
    int bias_dtype,
    const void* gate,
    int gate_dtype,
    int gate_per_token,
    int64_t S,
    const void* residual,
    int64_t res_stride_m,
    void* out,
    int64_t out_stride_m,
    int64_t M,
    int64_t N,
    int out_dtype
);

/**
 * Retrieve last error message string (thread-local static buffer).
 */
const char* ppu_int8_dit_last_error(void);

#ifdef __cplusplus
}
#endif
