#include "int8_dit_ppu.h"

#if (defined(__HGGC__) || defined(__HGGC_ARCH__)) && !defined(__NVCC__)
#include <hggc_bf16.h>
#include <hggc_fp16.h>
#include <hggc_runtime.h>
using __nv_bfloat16 = __ppu_bfloat16;
using __nv_bfloat162 = __ppu_bfloat162;
using cudaStream_t = hggcStream_t;
using cudaError_t = hggcError_t;
static constexpr hggcError_t cudaSuccess = hggcSuccess;
static constexpr hggcError_t cudaErrorInvalidValue = hggcErrorInvalidValue;
#define cudaGetDevice hggcGetDevice
#define cudaSetDevice hggcSetDevice
#define cudaGetLastError hggcGetLastError
#define cudaGetErrorString hggcGetErrorString
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>

namespace {

constexpr int64_t kMaxGridDimX = 2147483647LL;  // INT32_MAX

thread_local char g_last_err[512] = "";

inline void set_last_error(const char* msg) {
    if (msg) {
        std::snprintf(g_last_err, sizeof(g_last_err), "%s", msg);
    } else {
        g_last_err[0] = '\0';
    }
}

inline void set_cuda_error(const char* ctx, cudaError_t err) {
    std::snprintf(g_last_err, sizeof(g_last_err), "%s: %s (code %d)",
                  ctx, cudaGetErrorString(err), static_cast<int>(err));
}

inline bool mul_overflow_i64(int64_t a, int64_t b, int64_t* out) {
    if (a < 0 || b < 0) return true;
    if (a == 0 || b == 0) {
        *out = 0;
        return false;
    }
    if (a > std::numeric_limits<int64_t>::max() / b) return true;
    *out = a * b;
    return false;
}

// RAII device guard ensuring caller's active CUDA/PPU device is always restored.
struct DeviceGuard {
    int prev_device = -1;
    bool switched = false;
    cudaError_t err = cudaSuccess;

    explicit DeviceGuard(int target_device) {
        if (target_device < 0) return;
        err = cudaGetDevice(&prev_device);
        if (err != cudaSuccess) return;
        if (prev_device != target_device) {
            err = cudaSetDevice(target_device);
            if (err == cudaSuccess) switched = true;
        }
    }

    ~DeviceGuard() {
        if (switched && prev_device >= 0) {
            (void)cudaSetDevice(prev_device);
        }
    }

    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
};

inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

// ============================================================================
// Type Conversions & Vectorized Memory Helpers (PPU-ZW810E / sm_80)
// ============================================================================
template <typename T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_float<float>(float v) {
    return v;
}

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
    return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

template <>
__device__ __forceinline__ float from_float<float>(float v) {
    return v;
}

__device__ __forceinline__ uint4 ld_u4(const void* ptr) {
    return *reinterpret_cast<const uint4*>(ptr);
}

__device__ __forceinline__ void st_u4(void* ptr, uint4 val) {
    *reinterpret_cast<uint4*>(ptr) = val;
}

__device__ __forceinline__ int4 ld_i4(const void* ptr) {
    return *reinterpret_cast<const int4*>(ptr);
}

__device__ __forceinline__ float4 ld_f4(const void* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

template <typename T>
__device__ __forceinline__ void unpack8_to_float(uint4 raw, float out[8]);

template <>
__device__ __forceinline__ void unpack8_to_float<__nv_bfloat16>(uint4 raw, float out[8]) {
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(pairs[i]);
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}

template <>
__device__ __forceinline__ void unpack8_to_float<__half>(uint4 raw, float out[8]) {
    const __half2* pairs = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(pairs[i]);
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}

template <typename T>
__device__ __forceinline__ uint4 pack8_from_float(const float in[8]);

template <>
__device__ __forceinline__ uint4 pack8_from_float<__nv_bfloat16>(const float in[8]) {
    uint4 raw;
    __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        pairs[i] = __float22bfloat162_rn(make_float2(in[2 * i], in[2 * i + 1]));
    }
    return raw;
}

template <>
__device__ __forceinline__ uint4 pack8_from_float<__half>(const float in[8]) {
    uint4 raw;
    __half2* pairs = reinterpret_cast<__half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        pairs[i] = __float22half2_rn(make_float2(in[2 * i], in[2 * i + 1]));
    }
    return raw;
}

template <typename C>
__device__ __forceinline__ void load8_cond(const C* ptr, float out[8]) {
    if constexpr (sizeof(C) == 2) {
        unpack8_to_float<C>(ld_u4(ptr), out);
    } else {
        float4 a = ld_f4(ptr);
        float4 b = ld_f4(ptr + 4);
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    }
}

template <typename C>
__device__ __forceinline__ void load16_cond(const C* ptr, float out[16]) {
    load8_cond<C>(ptr, out);
    load8_cond<C>(ptr + 8, out + 8);
}

__device__ __forceinline__ void load16_fp32(const float* ptr, float out[16]) {
    float4 f0 = ld_f4(ptr);
    float4 f1 = ld_f4(ptr + 4);
    float4 f2 = ld_f4(ptr + 8);
    float4 f3 = ld_f4(ptr + 12);
    out[0] = f0.x; out[1] = f0.y; out[2] = f0.z; out[3] = f0.w;
    out[4] = f1.x; out[5] = f1.y; out[6] = f1.z; out[7] = f1.w;
    out[8] = f2.x; out[9] = f2.y; out[10] = f2.z; out[11] = f2.w;
    out[12] = f3.x; out[13] = f3.y; out[14] = f3.z; out[15] = f3.w;
}

// Exact IEEE-754 division + round-to-nearest-even symmetric INT8 quantization clamped to [-127, 127].
// Avoids reciprocal rounding error (1.0f / scale) so exact half-integer ties match PyTorch torch.round(v / scale).
__device__ __forceinline__ int8_t quantize_scalar(float v, float scale) {
    float scaled = v / scale;
    float qf = fminf(fmaxf(rintf(scaled), -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(qf));
}

__device__ __forceinline__ int8_t quantize_scalar_f64(double v, double scale) {
    float qf = fminf(fmaxf(rintf(static_cast<float>(v / scale)), -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(qf));
}

__device__ __forceinline__ uint32_t pack4_int8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ uint4 quantize16_to_u4(const float vals[16], float scale) {
    int8_t q[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        q[i] = quantize_scalar(vals[i], scale);
    }
    return make_uint4(
        pack4_int8(q[0], q[1], q[2], q[3]),
        pack4_int8(q[4], q[5], q[6], q[7]),
        pack4_int8(q[8], q[9], q[10], q[11]),
        pack4_int8(q[12], q[13], q[14], q[15])
    );
}

// ============================================================================
// Warp & Block Reductions (PPU-ZW810E / sm_80 warpSize == 32)
// ============================================================================
template <typename Acc>
__device__ __forceinline__ Acc warp_reduce_sum(Acc val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <typename Acc>
__device__ __forceinline__ Acc warp_reduce_max(Acc val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        Acc other = __shfl_down_sync(0xffffffffu, val, offset);
        if constexpr (std::is_same_v<Acc, double>) {
            val = fmax(val, other);
        } else {
            val = fmaxf(val, other);
        }
    }
    return val;
}

__device__ __forceinline__ int warp_reduce_or(int val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val |= __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <typename Acc>
__device__ __forceinline__ Acc block_reduce_sum(Acc val, Acc* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        Acc t = (lane < num_warps) ? smem[lane] : static_cast<Acc>(0);
        t = warp_reduce_sum(t);
        if (lane == 0) smem[0] = t;
    }
    __syncthreads();
    const Acc res = smem[0];
    __syncthreads();
    return res;
}

template <typename Acc>
__device__ __forceinline__ Acc block_reduce_max(Acc val, Acc* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_max<Acc>(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        Acc t = (lane < num_warps) ? smem[lane] : static_cast<Acc>(0);
        t = warp_reduce_max<Acc>(t);
        if (lane == 0) smem[0] = t;
    }
    __syncthreads();
    const Acc res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ int block_reduce_or(int val, int* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_or(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        int t = (lane < num_warps) ? smem[lane] : 0;
        t = warp_reduce_or(t);
        if (lane == 0) smem[0] = t;
    }
    __syncthreads();
    const int res = smem[0];
    __syncthreads();
    return res;
}

// ============================================================================
// Kernel 1: Single-Pass Register-Cached Dynamic INT8 Quantization
//   Fast path: 512B-coalesced uint4 (16 int8 written per thread -> 512B/warp!)
//   Generic path: arbitrary K, arbitrary alignment, arbitrary row stride.
// ============================================================================
template <typename T, int MAX_ITERS>
__global__ void dynamic_quant_vec16_cached_kernel(
    const T* __restrict__ x,
    int64_t x_stride_m,
    const float* __restrict__ inv_smooth_scale,
    int8_t* __restrict__ q_out,
    int64_t q_stride_m,
    float* __restrict__ row_scale_out,
    int64_t M,
    int64_t K
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= M) return;

    const T* x_row = x + row * x_stride_m;
    int8_t* q_row = q_out + row * q_stride_m;
    const int num_vec16 = static_cast<int>(K >> 4);

    float reg[MAX_ITERS][16];
    float local_max = 0.0f;
    int local_flags = 0;  // bit 0: invalid inv_smooth_scale, bit 1: f32 product overflow

    int iter = 0;
    for (int v = threadIdx.x; v < num_vec16; v += blockDim.x) {
        const int col = v << 4;
        unpack8_to_float<T>(ld_u4(x_row + col), reg[iter]);
        unpack8_to_float<T>(ld_u4(x_row + col + 8), reg[iter] + 8);
        if (inv_smooth_scale != nullptr) {
            float sm[16];
            load16_fp32(inv_smooth_scale + col, sm);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float s = sm[i];
                if (!(isfinite(s) && s > 0.0f)) {
                    local_flags |= 1;
                } else {
                    const float p = reg[iter][i] * s;
                    if (isfinite(reg[iter][i]) && !isfinite(p)) {
                        local_flags |= 2;
                    }
                    local_max = fmaxf(local_max, fabsf(p));
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                local_max = fmaxf(local_max, fabsf(reg[iter][i]));
            }
        }
        ++iter;
    }

    __shared__ float smem[32];
    __shared__ double smem_d[32];
    __shared__ int smem_i[32];

    if (inv_smooth_scale != nullptr) {
        const int row_flags = block_reduce_or(local_flags, smem_i);
        if (row_flags & 1) {
            if (threadIdx.x == 0) row_scale_out[row] = nanf("");
            for (int v = threadIdx.x; v < num_vec16; v += blockDim.x) {
                st_u4(q_row + (v << 4), make_uint4(0u, 0u, 0u, 0u));
            }
            return;
        }
        if (row_flags & 2) {
            double local_dmax = 0.0;
            iter = 0;
            for (int v = threadIdx.x; v < num_vec16; v += blockDim.x) {
                const int col = v << 4;
                float sm[16];
                load16_fp32(inv_smooth_scale + col, sm);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const double p = static_cast<double>(reg[iter][i]) * static_cast<double>(sm[i]);
                    local_dmax = fmax(local_dmax, fabs(p));
                }
                ++iter;
            }
            const double d_absmax = block_reduce_max<double>(local_dmax, smem_d);
            const double d_scale = fmax(d_absmax / 127.0, 1e-8);
            if (threadIdx.x == 0) row_scale_out[row] = static_cast<float>(d_scale);
            iter = 0;
            for (int v = threadIdx.x; v < num_vec16; v += blockDim.x) {
                const int col = v << 4;
                float sm[16];
                load16_fp32(inv_smooth_scale + col, sm);
                int8_t q[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const double p = static_cast<double>(reg[iter][i]) * static_cast<double>(sm[i]);
                    q[i] = quantize_scalar_f64(p, d_scale);
                }
                st_u4(q_row + col, make_uint4(
                    pack4_int8(q[0], q[1], q[2], q[3]),
                    pack4_int8(q[4], q[5], q[6], q[7]),
                    pack4_int8(q[8], q[9], q[10], q[11]),
                    pack4_int8(q[12], q[13], q[14], q[15])
                ));
                ++iter;
            }
            return;
        }
    }

    const float absmax = block_reduce_max<float>(local_max, smem);
    const float scale = fmaxf(absmax / 127.0f, 1e-8f);

    if (threadIdx.x == 0) {
        row_scale_out[row] = scale;
    }

    iter = 0;
    for (int v = threadIdx.x; v < num_vec16; v += blockDim.x) {
        const int col = v << 4;
        if (inv_smooth_scale != nullptr) {
            float sm[16], prod[16];
            load16_fp32(inv_smooth_scale + col, sm);
#pragma unroll
            for (int i = 0; i < 16; ++i) prod[i] = reg[iter][i] * sm[i];
            st_u4(q_row + col, quantize16_to_u4(prod, scale));
        } else {
            st_u4(q_row + col, quantize16_to_u4(reg[iter], scale));
        }
        ++iter;
    }
}

template <typename T>
__global__ void dynamic_quant_generic_kernel(
    const T* __restrict__ x,
    int64_t x_stride_m,
    const float* __restrict__ inv_smooth_scale,
    int8_t* __restrict__ q_out,
    int64_t q_stride_m,
    float* __restrict__ row_scale_out,
    int64_t M,
    int64_t K
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= M) return;

    const T* x_row = x + row * x_stride_m;
    int8_t* q_row = q_out + row * q_stride_m;

    float local_max = 0.0f;
    int local_flags = 0;
    for (int64_t col = threadIdx.x; col < K; col += blockDim.x) {
        float v = to_float<T>(x_row[col]);
        if (inv_smooth_scale != nullptr) {
            const float s = inv_smooth_scale[col];
            if (!(isfinite(s) && s > 0.0f)) {
                local_flags |= 1;
                continue;
            }
            const float p = v * s;
            if (isfinite(v) && !isfinite(p)) local_flags |= 2;
            v = p;
        }
        local_max = fmaxf(local_max, fabsf(v));
    }

    __shared__ float smem[32];
    __shared__ double smem_d[32];
    __shared__ int smem_i[32];

    if (inv_smooth_scale != nullptr) {
        const int row_flags = block_reduce_or(local_flags, smem_i);
        if (row_flags & 1) {
            if (threadIdx.x == 0) row_scale_out[row] = nanf("");
            for (int64_t col = threadIdx.x; col < K; col += blockDim.x) q_row[col] = 0;
            return;
        }
        if (row_flags & 2) {
            double local_dmax = 0.0;
            for (int64_t col = threadIdx.x; col < K; col += blockDim.x) {
                const double p = static_cast<double>(to_float<T>(x_row[col])) *
                                 static_cast<double>(inv_smooth_scale[col]);
                local_dmax = fmax(local_dmax, fabs(p));
            }
            const double d_absmax = block_reduce_max<double>(local_dmax, smem_d);
            const double d_scale = fmax(d_absmax / 127.0, 1e-8);
            if (threadIdx.x == 0) row_scale_out[row] = static_cast<float>(d_scale);
            for (int64_t col = threadIdx.x; col < K; col += blockDim.x) {
                const double p = static_cast<double>(to_float<T>(x_row[col])) *
                                 static_cast<double>(inv_smooth_scale[col]);
                q_row[col] = quantize_scalar_f64(p, d_scale);
            }
            return;
        }
    }

    const float absmax = block_reduce_max<float>(local_max, smem);
    const float scale = fmaxf(absmax / 127.0f, 1e-8f);

    if (threadIdx.x == 0) {
        row_scale_out[row] = scale;
    }

    for (int64_t col = threadIdx.x; col < K; col += blockDim.x) {
        float v = to_float<T>(x_row[col]);
        if (inv_smooth_scale != nullptr) v *= inv_smooth_scale[col];
        q_row[col] = quantize_scalar(v, scale);
    }
}

template <typename T>
cudaError_t launch_dynamic_quant(
    const void* x_p,
    int64_t x_stride_m,
    const float* inv_smooth_scale,
    int8_t* q_out,
    int64_t q_stride_m,
    float* row_scale_out,
    int64_t M,
    int64_t K,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return cudaSuccess;
    const auto* x = reinterpret_cast<const T*>(x_p);

    const bool aligned =
        (K % 16 == 0) &&
        (x_stride_m % 8 == 0) &&
        (q_stride_m % 16 == 0) &&
        is_aligned_16(x_p) &&
        is_aligned_16(q_out) &&
        (inv_smooth_scale == nullptr || is_aligned_16(inv_smooth_scale));

    if (aligned && K <= 16384) {
        const int num_vec16 = static_cast<int>(K >> 4);
        const int threads = (num_vec16 <= 128) ? 128 : ((num_vec16 <= 256) ? 256 : 512);
        const int iters = (num_vec16 + threads - 1) / threads;
        if (iters == 1) {
            dynamic_quant_vec16_cached_kernel<T, 1><<<static_cast<unsigned int>(M), threads, 0, stream>>>(
                x, x_stride_m, inv_smooth_scale, q_out, q_stride_m, row_scale_out, M, K
            );
            return cudaGetLastError();
        } else if (iters <= 2) {
            dynamic_quant_vec16_cached_kernel<T, 2><<<static_cast<unsigned int>(M), threads, 0, stream>>>(
                x, x_stride_m, inv_smooth_scale, q_out, q_stride_m, row_scale_out, M, K
            );
            return cudaGetLastError();
        }
    }

    const int threads = (K <= 256) ? 128 : ((K <= 1024) ? 256 : 512);
    dynamic_quant_generic_kernel<T><<<static_cast<unsigned int>(M), threads, 0, stream>>>(
        x, x_stride_m, inv_smooth_scale, q_out, q_stride_m, row_scale_out, M, K
    );
    return cudaGetLastError();
}

// ============================================================================
// Kernel 2: Fused LayerNorm/RMSNorm + AdaLN Modulation + Dynamic INT8 Quant
//   Zero intermediate BF16/FP16 [B, S, H] HBM round-trip!
//   Includes automatic FP64 fallback in registers if FP32 sum/var overflows on
//   extreme finite magnitudes (e.g., alternating +-1e20..+-3e38 in BF16).
// ============================================================================
template <typename T, typename C, int MAX_ITERS, bool UseRMS>
__global__ void adaln_dynamic_quant_vec16_cached_kernel(
    const T* __restrict__ x,
    int64_t x_stride_m,
    const C* __restrict__ scale,
    const C* __restrict__ shift,
    const C* __restrict__ weight,
    const float* __restrict__ inv_smooth_scale,
    int8_t* __restrict__ q_out,
    int64_t q_stride_m,
    float* __restrict__ row_scale_out,
    int64_t total_rows,
    int64_t S,
    int64_t H,
    int per_token_cond,
    float eps
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= total_rows) return;

    const int64_t cond_row = per_token_cond ? row : (row / S);
    const T* x_row = x + row * x_stride_m;
    const C* s_row = scale + cond_row * H;
    const C* b_row = shift + cond_row * H;
    int8_t* q_row = q_out + row * q_stride_m;

    const int num_vec16 = static_cast<int>(H >> 4);
    float reg[MAX_ITERS][16];
    float sum = 0.0f;
    float sum_sq = 0.0f;

    int iter = 0;
    for (int v = threadIdx.x; v < num_vec16; v += blockDim.x) {
        const int col = v << 4;
        unpack8_to_float<T>(ld_u4(x_row + col), reg[iter]);
        unpack8_to_float<T>(ld_u4(x_row + col + 8), reg[iter] + 8);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if constexpr (UseRMS) {
                sum_sq += reg[iter][i] * reg[iter][i];
            } else {
                sum += reg[iter][i];
            }
        }
        ++iter;
    }

    __shared__ float smem[32];
    __shared__ double smem_d[32];
    const float inv_H = 1.0f / static_cast<float>(H);
    float mean = 0.0f;
    float rstd = 0.0f;
    bool use_f64_norm = false;
    double d_mean = 0.0;
    double d_rstd = 0.0;

    if constexpr (UseRMS) {
        const float total_sq = block_reduce_sum<float>(sum_sq, smem);
        if (!isfinite(total_sq)) {
            use_f64_norm = true;
            double d_sq = 0.0;
            iter = 0;
            for (int v = threadIdx.x; v < num_vec16; v += blockDim.x) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const double dv = static_cast<double>(reg[iter][i]);
                    d_sq += dv * dv;
                }
                ++iter;
            }
            const double tot_d_sq = block_reduce_sum<double>(d_sq, smem_d);
            d_rstd = rsqrt(tot_d_sq / static_cast<double>(H) + static_cast<double>(eps));
        } else {
            rstd = rsqrtf(total_sq * inv_H + eps);
        }
    } else {
        const float total_sum = block_reduce_sum<float>(sum, smem);
        if (!isfinite(total_sum)) {
            use_f64_norm = true;
        } else {
            mean = total_sum * inv_H;
            float var_acc = 0.0f;
            iter = 0;
            for (int v = threadIdx.x; v < num_vec16; v += blockDim.x) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float d = reg[iter][i] - mean;
                    var_acc += d * d;
                }
                ++iter;
            }
            const float total_var = block_reduce_sum<float>(var_acc, smem);
            if (!isfinite(total_var)) {
                use_f64_norm = true;
            } else {
                rstd = rsqrtf(total_var * inv_H + eps);
            }
        }

        if (use_f64_norm) {
            double d_sum = 0.0;
            iter = 0;
            for (int v = threadIdx.x; v < num_vec16; v += blockDim.x) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    d_sum += static_cast<double>(reg[iter][i]);
                }
                ++iter;
            }
            d_mean = block_reduce_sum<double>(d_sum, smem_d) / static_cast<double>(H);
            double d_var = 0.0;
            iter = 0;
            for (int v = threadIdx.x; v < num_vec16; v += blockDim.x) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const double d = static_cast<double>(reg[iter][i]) - d_mean;
                    d_var += d * d;
                }
                ++iter;
            }
            const double tot_d_var = block_reduce_sum<double>(d_var, smem_d);
            d_rstd = rsqrt(tot_d_var / static_cast<double>(H) + static_cast<double>(eps));
        }
    }

    // Apply AdaLN modulation (+ optional weight & SmoothQuant) in registers and track absmax.
    float local_max = 0.0f;
    int local_flags = 0;  // bit 0: invalid inv_smooth_scale, bit 1: finite-input f32 overflow
    iter = 0;
    for (int v = threadIdx.x; v < num_vec16; v += blockDim.x) {
        const int col = v << 4;
        float sv[16], bv[16];
        load16_cond<C>(s_row + col, sv);
        load16_cond<C>(b_row + col, bv);

        if (weight != nullptr) {
            float wv[16];
            load16_cond<C>(weight + col, wv);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float xh = use_f64_norm
                    ? static_cast<float>(UseRMS ? (static_cast<double>(reg[iter][i]) * d_rstd)
                                                : ((static_cast<double>(reg[iter][i]) - d_mean) * d_rstd))
                    : (UseRMS ? (reg[iter][i] * rstd) : ((reg[iter][i] - mean) * rstd));
                const float mod_v = (xh * wv[i]) * (1.0f + sv[i]) + bv[i];
                if (isfinite(xh) && isfinite(wv[i]) && isfinite(sv[i]) && isfinite(bv[i]) && !isfinite(mod_v)) {
                    local_flags |= 2;
                }
                reg[iter][i] = mod_v;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float xh = use_f64_norm
                    ? static_cast<float>(UseRMS ? (static_cast<double>(reg[iter][i]) * d_rstd)
                                                : ((static_cast<double>(reg[iter][i]) - d_mean) * d_rstd))
                    : (UseRMS ? (reg[iter][i] * rstd) : ((reg[iter][i] - mean) * rstd));
                const float mod_v = xh * (1.0f + sv[i]) + bv[i];
                if (isfinite(xh) && isfinite(sv[i]) && isfinite(bv[i]) && !isfinite(mod_v)) {
                    local_flags |= 2;
                }
                reg[iter][i] = mod_v;
            }
        }

        if (inv_smooth_scale != nullptr) {
            float sm[16];
            load16_fp32(inv_smooth_scale + col, sm);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float s = sm[i];
                if (!(isfinite(s) && s > 0.0f)) {
                    local_flags |= 1;
                } else {
                    const float p = reg[iter][i] * s;
                    if (isfinite(reg[iter][i]) && !isfinite(p)) local_flags |= 2;
                    local_max = fmaxf(local_max, fabsf(p));
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                local_max = fmaxf(local_max, fabsf(reg[iter][i]));
            }
        }
        ++iter;
    }

    __shared__ int smem_i[32];
    const float absmax = block_reduce_max<float>(local_max, smem);
    // Always reduce local_flags across the block so Inf * 0 -> NaN (dropped by fmaxf) is never hidden.
    const int row_flags = block_reduce_or(local_flags, smem_i);
    if (row_flags & 1) {
        if (threadIdx.x == 0) row_scale_out[row] = nanf("");
        for (int v = threadIdx.x; v < num_vec16; v += blockDim.x) {
            st_u4(q_row + (v << 4), make_uint4(0u, 0u, 0u, 0u));
        }
        return;
    }
    const bool run_f64_mod = (row_flags & 2) != 0;

    if (run_f64_mod) {
        const double nm_mean = use_f64_norm ? d_mean : static_cast<double>(mean);
        const double nm_rstd = use_f64_norm ? d_rstd : static_cast<double>(rstd);
        double local_dmax = 0.0;
        for (int v = threadIdx.x; v < num_vec16; v += blockDim.x) {
            const int col = v << 4;
            float xv[16], sv[16], bv[16];
            unpack8_to_float<T>(ld_u4(x_row + col), xv);
            unpack8_to_float<T>(ld_u4(x_row + col + 8), xv + 8);
            load16_cond<C>(s_row + col, sv);
            load16_cond<C>(b_row + col, bv);
            float wv[16], sm[16];
            if (weight != nullptr) load16_cond<C>(weight + col, wv);
            if (inv_smooth_scale != nullptr) load16_fp32(inv_smooth_scale + col, sm);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const double xh = UseRMS
                    ? (static_cast<double>(xv[i]) * nm_rstd)
                    : ((static_cast<double>(xv[i]) - nm_mean) * nm_rstd);
                const double w_d = (weight != nullptr) ? static_cast<double>(wv[i]) : 1.0;
                double p = (xh * w_d) * (1.0 + static_cast<double>(sv[i])) + static_cast<double>(bv[i]);
                if (inv_smooth_scale != nullptr) p *= static_cast<double>(sm[i]);
                local_dmax = fmax(local_dmax, fabs(p));
            }
        }
        const double d_absmax = block_reduce_max<double>(local_dmax, smem_d);
        const double d_scale = fmax(d_absmax / 127.0, 1e-8);
        if (threadIdx.x == 0) row_scale_out[row] = static_cast<float>(d_scale);
        for (int v = threadIdx.x; v < num_vec16; v += blockDim.x) {
            const int col = v << 4;
            float xv[16], sv[16], bv[16];
            unpack8_to_float<T>(ld_u4(x_row + col), xv);
            unpack8_to_float<T>(ld_u4(x_row + col + 8), xv + 8);
            load16_cond<C>(s_row + col, sv);
            load16_cond<C>(b_row + col, bv);
            float wv[16], sm[16];
            if (weight != nullptr) load16_cond<C>(weight + col, wv);
            if (inv_smooth_scale != nullptr) load16_fp32(inv_smooth_scale + col, sm);
            int8_t q[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const double xh = UseRMS
                    ? (static_cast<double>(xv[i]) * nm_rstd)
                    : ((static_cast<double>(xv[i]) - nm_mean) * nm_rstd);
                const double w_d = (weight != nullptr) ? static_cast<double>(wv[i]) : 1.0;
                double p = (xh * w_d) * (1.0 + static_cast<double>(sv[i])) + static_cast<double>(bv[i]);
                if (inv_smooth_scale != nullptr) p *= static_cast<double>(sm[i]);
                q[i] = quantize_scalar_f64(p, d_scale);
            }
            st_u4(q_row + col, make_uint4(
                pack4_int8(q[0], q[1], q[2], q[3]),
                pack4_int8(q[4], q[5], q[6], q[7]),
                pack4_int8(q[8], q[9], q[10], q[11]),
                pack4_int8(q[12], q[13], q[14], q[15])
            ));
        }
        return;
    }

    const float q_scale = fmaxf(absmax / 127.0f, 1e-8f);

    if (threadIdx.x == 0) {
        row_scale_out[row] = q_scale;
    }

    iter = 0;
    for (int v = threadIdx.x; v < num_vec16; v += blockDim.x) {
        const int col = v << 4;
        if (inv_smooth_scale != nullptr) {
            float sm[16], prod[16];
            load16_fp32(inv_smooth_scale + col, sm);
#pragma unroll
            for (int i = 0; i < 16; ++i) prod[i] = reg[iter][i] * sm[i];
            st_u4(q_row + col, quantize16_to_u4(prod, q_scale));
        } else {
            st_u4(q_row + col, quantize16_to_u4(reg[iter], q_scale));
        }
        ++iter;
    }
}

template <typename T, typename C, bool UseRMS>
__global__ void adaln_dynamic_quant_generic_kernel(
    const T* __restrict__ x,
    int64_t x_stride_m,
    const C* __restrict__ scale,
    const C* __restrict__ shift,
    const C* __restrict__ weight,
    const float* __restrict__ inv_smooth_scale,
    int8_t* __restrict__ q_out,
    int64_t q_stride_m,
    float* __restrict__ row_scale_out,
    int64_t total_rows,
    int64_t S,
    int64_t H,
    int per_token_cond,
    float eps
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= total_rows) return;

    const int64_t cond_row = per_token_cond ? row : (row / S);
    const T* x_row = x + row * x_stride_m;
    const C* s_row = scale + cond_row * H;
    const C* b_row = shift + cond_row * H;
    int8_t* q_row = q_out + row * q_stride_m;

    __shared__ float smem[32];
    __shared__ double smem_d[32];
    const double inv_H = 1.0 / static_cast<double>(H);
    double d_mean = 0.0;
    double d_rstd = 0.0;

    // Generic path always accumulates in FP64 so extreme finite magnitudes never overflow.
    if constexpr (UseRMS) {
        double sum_sq = 0.0;
        for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
            const double xv = static_cast<double>(to_float<T>(x_row[col]));
            sum_sq += xv * xv;
        }
        d_rstd = rsqrt(block_reduce_sum<double>(sum_sq, smem_d) * inv_H + static_cast<double>(eps));
    } else {
        double sum = 0.0;
        for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
            sum += static_cast<double>(to_float<T>(x_row[col]));
        }
        d_mean = block_reduce_sum<double>(sum, smem_d) * inv_H;
        double var_acc = 0.0;
        for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
            const double d = static_cast<double>(to_float<T>(x_row[col])) - d_mean;
            var_acc += d * d;
        }
        d_rstd = rsqrt(block_reduce_sum<double>(var_acc, smem_d) * inv_H + static_cast<double>(eps));
    }

    float local_max = 0.0f;
    int local_flags = 0;
    for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
        const double xv = static_cast<double>(to_float<T>(x_row[col]));
        const float xh = static_cast<float>(UseRMS ? (xv * d_rstd) : ((xv - d_mean) * d_rstd));
        const float wv = (weight != nullptr) ? to_float<C>(weight[col]) : 1.0f;
        const float sv = to_float<C>(s_row[col]);
        const float bv = to_float<C>(b_row[col]);
        float yv = (xh * wv) * (1.0f + sv) + bv;
        if (isfinite(xh) && isfinite(wv) && isfinite(sv) && isfinite(bv) && !isfinite(yv)) {
            local_flags |= 2;
        }
        if (inv_smooth_scale != nullptr) {
            const float s = inv_smooth_scale[col];
            if (!(isfinite(s) && s > 0.0f)) {
                local_flags |= 1;
                continue;
            }
            const float p = yv * s;
            if (isfinite(yv) && !isfinite(p)) local_flags |= 2;
            yv = p;
        }
        local_max = fmaxf(local_max, fabsf(yv));
    }

    __shared__ int smem_i[32];
    const float absmax = block_reduce_max<float>(local_max, smem);
    // Always reduce local_flags across the block so Inf * 0 -> NaN (dropped by fmaxf) is never hidden.
    const int row_flags = block_reduce_or(local_flags, smem_i);
    if (row_flags & 1) {
        if (threadIdx.x == 0) row_scale_out[row] = nanf("");
        for (int64_t col = threadIdx.x; col < H; col += blockDim.x) q_row[col] = 0;
        return;
    }
    const bool run_f64_mod = (row_flags & 2) != 0;

    if (run_f64_mod) {
        double local_dmax = 0.0;
        for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
            const double xv = static_cast<double>(to_float<T>(x_row[col]));
            const double xh = UseRMS ? (xv * d_rstd) : ((xv - d_mean) * d_rstd);
            const double wv = (weight != nullptr) ? static_cast<double>(to_float<C>(weight[col])) : 1.0;
            double p = (xh * wv) * (1.0 + static_cast<double>(to_float<C>(s_row[col])))
                       + static_cast<double>(to_float<C>(b_row[col]));
            if (inv_smooth_scale != nullptr) p *= static_cast<double>(inv_smooth_scale[col]);
            local_dmax = fmax(local_dmax, fabs(p));
        }
        const double d_absmax = block_reduce_max<double>(local_dmax, smem_d);
        const double d_scale = fmax(d_absmax / 127.0, 1e-8);
        if (threadIdx.x == 0) row_scale_out[row] = static_cast<float>(d_scale);
        for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
            const double xv = static_cast<double>(to_float<T>(x_row[col]));
            const double xh = UseRMS ? (xv * d_rstd) : ((xv - d_mean) * d_rstd);
            const double wv = (weight != nullptr) ? static_cast<double>(to_float<C>(weight[col])) : 1.0;
            double p = (xh * wv) * (1.0 + static_cast<double>(to_float<C>(s_row[col])))
                       + static_cast<double>(to_float<C>(b_row[col]));
            if (inv_smooth_scale != nullptr) p *= static_cast<double>(inv_smooth_scale[col]);
            q_row[col] = quantize_scalar_f64(p, d_scale);
        }
        return;
    }

    const float q_scale = fmaxf(absmax / 127.0f, 1e-8f);

    if (threadIdx.x == 0) {
        row_scale_out[row] = q_scale;
    }

    for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
        const double xv = static_cast<double>(to_float<T>(x_row[col]));
        const float xh = static_cast<float>(UseRMS ? (xv * d_rstd) : ((xv - d_mean) * d_rstd));
        const float wv = (weight != nullptr) ? to_float<C>(weight[col]) : 1.0f;
        float yv = (xh * wv) * (1.0f + to_float<C>(s_row[col])) + to_float<C>(b_row[col]);
        if (inv_smooth_scale != nullptr) yv *= inv_smooth_scale[col];
        q_row[col] = quantize_scalar(yv, q_scale);
    }
}

template <typename T, typename C, bool UseRMS>
cudaError_t launch_adaln_dynamic_quant_typed(
    const void* x_p,
    int64_t x_stride_m,
    const void* scale_p,
    const void* shift_p,
    const void* weight_p,
    const float* inv_smooth_scale,
    int8_t* q_out,
    int64_t q_stride_m,
    float* row_scale_out,
    int64_t B,
    int64_t S,
    int64_t H,
    int per_token_cond,
    float eps,
    cudaStream_t stream
) {
    const int64_t total_rows = B * S;
    if (total_rows <= 0 || H <= 0) return cudaSuccess;

    const auto* x = reinterpret_cast<const T*>(x_p);
    const auto* sc = reinterpret_cast<const C*>(scale_p);
    const auto* sh = reinterpret_cast<const C*>(shift_p);
    const auto* wt = reinterpret_cast<const C*>(weight_p);

    const bool aligned =
        (H % 16 == 0) &&
        (x_stride_m % 8 == 0) &&
        (q_stride_m % 16 == 0) &&
        is_aligned_16(x_p) &&
        is_aligned_16(scale_p) &&
        is_aligned_16(shift_p) &&
        is_aligned_16(q_out) &&
        (weight_p == nullptr || is_aligned_16(weight_p)) &&
        (inv_smooth_scale == nullptr || is_aligned_16(inv_smooth_scale));

    if (aligned && H <= 16384) {
        const int num_vec16 = static_cast<int>(H >> 4);
        const int threads = (num_vec16 <= 128) ? 128 : ((num_vec16 <= 256) ? 256 : 512);
        const int iters = (num_vec16 + threads - 1) / threads;
        if (iters == 1) {
            adaln_dynamic_quant_vec16_cached_kernel<T, C, 1, UseRMS>
                <<<static_cast<unsigned int>(total_rows), threads, 0, stream>>>(
                    x, x_stride_m, sc, sh, wt, inv_smooth_scale,
                    q_out, q_stride_m, row_scale_out,
                    total_rows, S, H, per_token_cond, eps
                );
            return cudaGetLastError();
        } else if (iters <= 2) {
            adaln_dynamic_quant_vec16_cached_kernel<T, C, 2, UseRMS>
                <<<static_cast<unsigned int>(total_rows), threads, 0, stream>>>(
                    x, x_stride_m, sc, sh, wt, inv_smooth_scale,
                    q_out, q_stride_m, row_scale_out,
                    total_rows, S, H, per_token_cond, eps
                );
            return cudaGetLastError();
        }
    }

    const int threads = (H <= 256) ? 128 : ((H <= 1024) ? 256 : 512);
    adaln_dynamic_quant_generic_kernel<T, C, UseRMS>
        <<<static_cast<unsigned int>(total_rows), threads, 0, stream>>>(
            x, x_stride_m, sc, sh, wt, inv_smooth_scale,
            q_out, q_stride_m, row_scale_out,
            total_rows, S, H, per_token_cond, eps
        );
    return cudaGetLastError();
}

template <typename T>
cudaError_t launch_adaln_dynamic_quant(
    const void* x_p,
    int64_t x_stride_m,
    const void* scale_p,
    const void* shift_p,
    const void* weight_p,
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
    int cond_dtype,
    cudaStream_t stream
) {
    if (cond_dtype == PPU_INT8_DIT_DTYPE_FP32) {
        return use_rms
            ? launch_adaln_dynamic_quant_typed<T, float, true>(
                  x_p, x_stride_m, scale_p, shift_p, weight_p, inv_smooth_scale,
                  q_out, q_stride_m, row_scale_out, B, S, H, per_token_cond, eps, stream)
            : launch_adaln_dynamic_quant_typed<T, float, false>(
                  x_p, x_stride_m, scale_p, shift_p, weight_p, inv_smooth_scale,
                  q_out, q_stride_m, row_scale_out, B, S, H, per_token_cond, eps, stream);
    } else if (cond_dtype == PPU_INT8_DIT_DTYPE_BF16) {
        return use_rms
            ? launch_adaln_dynamic_quant_typed<T, __nv_bfloat16, true>(
                  x_p, x_stride_m, scale_p, shift_p, weight_p, inv_smooth_scale,
                  q_out, q_stride_m, row_scale_out, B, S, H, per_token_cond, eps, stream)
            : launch_adaln_dynamic_quant_typed<T, __nv_bfloat16, false>(
                  x_p, x_stride_m, scale_p, shift_p, weight_p, inv_smooth_scale,
                  q_out, q_stride_m, row_scale_out, B, S, H, per_token_cond, eps, stream);
    } else {
        return use_rms
            ? launch_adaln_dynamic_quant_typed<T, __half, true>(
                  x_p, x_stride_m, scale_p, shift_p, weight_p, inv_smooth_scale,
                  q_out, q_stride_m, row_scale_out, B, S, H, per_token_cond, eps, stream)
            : launch_adaln_dynamic_quant_typed<T, __half, false>(
                  x_p, x_stride_m, scale_p, shift_p, weight_p, inv_smooth_scale,
                  q_out, q_stride_m, row_scale_out, B, S, H, per_token_cond, eps, stream);
    }
}

// ============================================================================
// Kernel 3: Fused INT32 Dequantization + Bias + Optional DiT Gated Residual
//   val = float(double(c_int32[m, n]) * (double(row_scale[m]) * double(col_scale[n]))) + bias[n]
//   out = (residual ? residual[m, n] : 0) + (gate ? gate[g_row, n] : 1) * val
//   Note: residual and out omit __restrict__ because exact in-place out == residual is supported.
// ============================================================================
__device__ __forceinline__ void load8_any_dtype(const void* base, int64_t elem_offset, int dtype, float out[8]) {
    if (dtype == PPU_INT8_DIT_DTYPE_FP32) {
        const float* p = reinterpret_cast<const float*>(base) + elem_offset;
        float4 a = ld_f4(p);
        float4 b = ld_f4(p + 4);
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else if (dtype == PPU_INT8_DIT_DTYPE_BF16) {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(base) + elem_offset;
        unpack8_to_float<__nv_bfloat16>(ld_u4(p), out);
    } else {
        const __half* p = reinterpret_cast<const __half*>(base) + elem_offset;
        unpack8_to_float<__half>(ld_u4(p), out);
    }
}

__device__ __forceinline__ float load1_any_dtype(const void* base, int64_t elem_offset, int dtype) {
    if (dtype == PPU_INT8_DIT_DTYPE_FP32) {
        return reinterpret_cast<const float*>(base)[elem_offset];
    } else if (dtype == PPU_INT8_DIT_DTYPE_BF16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(base)[elem_offset]);
    } else {
        return __half2float(reinterpret_cast<const __half*>(base)[elem_offset]);
    }
}

template <typename OutT>
__global__ void dequant_epilogue_vec8_kernel(
    const int32_t* __restrict__ c_int32,
    int64_t c_stride_m,
    const float* __restrict__ row_scale,
    const float* __restrict__ col_scale,
    const void* __restrict__ bias,
    int bias_dtype,
    const void* __restrict__ gate,
    int gate_dtype,
    int gate_per_token,
    int64_t S,
    const OutT* residual,
    int64_t res_stride_m,
    OutT* out,
    int64_t out_stride_m,
    int64_t M,
    int64_t N
) {
    const int64_t vec_per_row = N >> 3;
    const int64_t total_vecs = M * vec_per_row;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    const int64_t m = idx / vec_per_row;
    const int64_t v = idx - m * vec_per_row;
    const int64_t n = v << 3;

    const int32_t* c_ptr = c_int32 + m * c_stride_m + n;
    const int4 c0 = ld_i4(c_ptr);
    const int4 c1 = ld_i4(c_ptr + 4);
    const float4 cs0 = ld_f4(col_scale + n);
    const float4 cs1 = ld_f4(col_scale + n + 4);
    const double rs = static_cast<double>(row_scale[m]);

    float vals[8];
    vals[0] = static_cast<float>(static_cast<double>(c0.x) * (rs * static_cast<double>(cs0.x)));
    vals[1] = static_cast<float>(static_cast<double>(c0.y) * (rs * static_cast<double>(cs0.y)));
    vals[2] = static_cast<float>(static_cast<double>(c0.z) * (rs * static_cast<double>(cs0.z)));
    vals[3] = static_cast<float>(static_cast<double>(c0.w) * (rs * static_cast<double>(cs0.w)));
    vals[4] = static_cast<float>(static_cast<double>(c1.x) * (rs * static_cast<double>(cs1.x)));
    vals[5] = static_cast<float>(static_cast<double>(c1.y) * (rs * static_cast<double>(cs1.y)));
    vals[6] = static_cast<float>(static_cast<double>(c1.z) * (rs * static_cast<double>(cs1.z)));
    vals[7] = static_cast<float>(static_cast<double>(c1.w) * (rs * static_cast<double>(cs1.w)));

    if (bias != nullptr) {
        float bv[8];
        load8_any_dtype(bias, n, bias_dtype, bv);
#pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] += bv[i];
    }

    if (gate != nullptr) {
        const int64_t g_row = gate_per_token ? m : (m / S);
        float gv[8];
        load8_any_dtype(gate, g_row * N + n, gate_dtype, gv);
#pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] *= gv[i];
    }

    if (residual != nullptr) {
        float rv[8];
        unpack8_to_float<OutT>(ld_u4(residual + m * res_stride_m + n), rv);
#pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] += rv[i];
    }

    st_u4(out + m * out_stride_m + n, pack8_from_float<OutT>(vals));
}

template <typename OutT>
__global__ void dequant_epilogue_generic_kernel(
    const int32_t* __restrict__ c_int32,
    int64_t c_stride_m,
    const float* __restrict__ row_scale,
    const float* __restrict__ col_scale,
    const void* __restrict__ bias,
    int bias_dtype,
    const void* __restrict__ gate,
    int gate_dtype,
    int gate_per_token,
    int64_t S,
    const OutT* residual,
    int64_t res_stride_m,
    OutT* out,
    int64_t out_stride_m,
    int64_t M,
    int64_t N
) {
    const int64_t total = M * N;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t m = idx / N;
    const int64_t n = idx - m * N;

    const double combined_scale =
        static_cast<double>(row_scale[m]) * static_cast<double>(col_scale[n]);
    float val = static_cast<float>(static_cast<double>(c_int32[m * c_stride_m + n]) * combined_scale);
    if (bias != nullptr) {
        val += load1_any_dtype(bias, n, bias_dtype);
    }
    if (gate != nullptr) {
        const int64_t g_row = gate_per_token ? m : (m / S);
        val *= load1_any_dtype(gate, g_row * N + n, gate_dtype);
    }
    if (residual != nullptr) {
        val += to_float<OutT>(residual[m * res_stride_m + n]);
    }
    out[m * out_stride_m + n] = from_float<OutT>(val);
}

template <typename OutT>
cudaError_t launch_dequant_epilogue(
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
    const void* residual_p,
    int64_t res_stride_m,
    void* out_p,
    int64_t out_stride_m,
    int64_t M,
    int64_t N,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return cudaSuccess;

    const auto* residual = reinterpret_cast<const OutT*>(residual_p);
    auto* out = reinterpret_cast<OutT*>(out_p);

    const bool aligned =
        (N % 8 == 0) &&
        (c_stride_m % 4 == 0) &&
        (out_stride_m % 8 == 0) &&
        is_aligned_16(c_int32) &&
        is_aligned_16(col_scale) &&
        is_aligned_16(out_p) &&
        (bias == nullptr || is_aligned_16(bias)) &&
        (gate == nullptr || is_aligned_16(gate)) &&
        (residual_p == nullptr || (res_stride_m % 8 == 0 && is_aligned_16(residual_p)));

    constexpr int threads = 256;
    if (aligned) {
        const int64_t total_vecs = M * (N >> 3);
        const int64_t blocks_64 = (total_vecs + threads - 1) / threads;
        if (blocks_64 > kMaxGridDimX) return cudaErrorInvalidValue;
        const unsigned int blocks = static_cast<unsigned int>(blocks_64);
        dequant_epilogue_vec8_kernel<OutT><<<blocks, threads, 0, stream>>>(
            c_int32, c_stride_m, row_scale, col_scale,
            bias, bias_dtype, gate, gate_dtype, gate_per_token, S,
            residual, res_stride_m, out, out_stride_m, M, N
        );
        return cudaGetLastError();
    }

    const int64_t total = M * N;
    const int64_t blocks_64 = (total + threads - 1) / threads;
    if (blocks_64 > kMaxGridDimX) return cudaErrorInvalidValue;
    const unsigned int blocks = static_cast<unsigned int>(blocks_64);
    dequant_epilogue_generic_kernel<OutT><<<blocks, threads, 0, stream>>>(
        c_int32, c_stride_m, row_scale, col_scale,
        bias, bias_dtype, gate, gate_dtype, gate_per_token, S,
        residual, res_stride_m, out, out_stride_m, M, N
    );
    return cudaGetLastError();
}

}  // namespace

extern "C" {

const char* ppu_int8_dit_last_error(void) {
    return g_last_err;
}

int ppu_int8_dit_dynamic_quant(
    int device_id,
    void* stream_ptr,
    const void* x,
    int64_t x_stride_m,
    const float* inv_smooth_scale,
    int8_t* q_out,
    int64_t q_stride_m,
    float* row_scale_out,
    int64_t M,
    int64_t K,
    int x_dtype
) {
    set_last_error(nullptr);
    if (M < 0 || K <= 0) {
        set_last_error("M must be >= 0 and K must be > 0");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    if (M > kMaxGridDimX) {
        set_last_error("M exceeds max CUDA gridDim.x (INT32_MAX)");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    if (M == 0) return PPU_INT8_DIT_OK;
    if (!x || !q_out || !row_scale_out) {
        set_last_error("x, q_out, and row_scale_out must be non-null");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    if (x_stride_m < K || q_stride_m < K) {
        set_last_error("x_stride_m and q_stride_m must be >= K");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    int64_t tmp = 0;
    if (mul_overflow_i64(M, K, &tmp) ||
        mul_overflow_i64(M, x_stride_m, &tmp) ||
        mul_overflow_i64(M, q_stride_m, &tmp)) {
        set_last_error("Dimension/stride product overflows int64_t");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    if (x_dtype != PPU_INT8_DIT_DTYPE_FP16 && x_dtype != PPU_INT8_DIT_DTYPE_BF16) {
        set_last_error("dynamic_quant supports FP16 and BF16 inputs");
        return PPU_INT8_DIT_ERR_UNSUPPORTED;
    }

    DeviceGuard guard(device_id);
    if (guard.err != cudaSuccess) {
        set_cuda_error("cudaSetDevice failed", guard.err);
        return PPU_INT8_DIT_ERR_CUDA;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaError_t err = (x_dtype == PPU_INT8_DIT_DTYPE_BF16)
        ? launch_dynamic_quant<__nv_bfloat16>(
              x, x_stride_m, inv_smooth_scale, q_out, q_stride_m, row_scale_out, M, K, stream)
        : launch_dynamic_quant<__half>(
              x, x_stride_m, inv_smooth_scale, q_out, q_stride_m, row_scale_out, M, K, stream);
    if (err != cudaSuccess) {
        set_cuda_error("ppu_int8_dit_dynamic_quant launch failed", err);
        return PPU_INT8_DIT_ERR_CUDA;
    }
    return PPU_INT8_DIT_OK;
}

int ppu_int8_dit_adaln_dynamic_quant(
    int device_id,
    void* stream_ptr,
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
) {
    set_last_error(nullptr);
    if (B < 0 || S < 0 || H <= 0) {
        set_last_error("B, S must be >= 0 and H must be > 0");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    if (!std::isfinite(eps) || eps < 0.0f) {
        set_last_error("eps must be finite and non-negative");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    int64_t total_rows = 0;
    if (mul_overflow_i64(B, S, &total_rows) || total_rows > kMaxGridDimX) {
        set_last_error("B * S overflows or exceeds max CUDA gridDim.x (INT32_MAX)");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    if (total_rows == 0) return PPU_INT8_DIT_OK;
    if (!x || !scale || !shift || !q_out || !row_scale_out) {
        set_last_error("x, scale, shift, q_out, and row_scale_out must be non-null");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    if (x_stride_m < H || q_stride_m < H) {
        set_last_error("x_stride_m and q_stride_m must be >= H");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    int64_t tmp = 0;
    if (mul_overflow_i64(total_rows, H, &tmp) ||
        mul_overflow_i64(total_rows, x_stride_m, &tmp) ||
        mul_overflow_i64(total_rows, q_stride_m, &tmp)) {
        set_last_error("Dimension/stride product overflows int64_t");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    if (x_dtype != PPU_INT8_DIT_DTYPE_FP16 && x_dtype != PPU_INT8_DIT_DTYPE_BF16) {
        set_last_error("adaln_dynamic_quant supports FP16 and BF16 x");
        return PPU_INT8_DIT_ERR_UNSUPPORTED;
    }
    if (cond_dtype != PPU_INT8_DIT_DTYPE_FP16 &&
        cond_dtype != PPU_INT8_DIT_DTYPE_BF16 &&
        cond_dtype != PPU_INT8_DIT_DTYPE_FP32) {
        set_last_error("adaln_dynamic_quant supports FP16, BF16, and FP32 scale/shift/weight");
        return PPU_INT8_DIT_ERR_UNSUPPORTED;
    }

    DeviceGuard guard(device_id);
    if (guard.err != cudaSuccess) {
        set_cuda_error("cudaSetDevice failed", guard.err);
        return PPU_INT8_DIT_ERR_CUDA;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaError_t err = (x_dtype == PPU_INT8_DIT_DTYPE_BF16)
        ? launch_adaln_dynamic_quant<__nv_bfloat16>(
              x, x_stride_m, scale, shift, weight, inv_smooth_scale,
              q_out, q_stride_m, row_scale_out, B, S, H,
              per_token_cond, use_rms, eps, cond_dtype, stream)
        : launch_adaln_dynamic_quant<__half>(
              x, x_stride_m, scale, shift, weight, inv_smooth_scale,
              q_out, q_stride_m, row_scale_out, B, S, H,
              per_token_cond, use_rms, eps, cond_dtype, stream);
    if (err != cudaSuccess) {
        set_cuda_error("ppu_int8_dit_adaln_dynamic_quant launch failed", err);
        return PPU_INT8_DIT_ERR_CUDA;
    }
    return PPU_INT8_DIT_OK;
}

int ppu_int8_dit_dequant_epilogue(
    int device_id,
    void* stream_ptr,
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
) {
    set_last_error(nullptr);
    if (M < 0 || N < 0) {
        set_last_error("M and N must be non-negative");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    if (M == 0 || N == 0) return PPU_INT8_DIT_OK;
    if (!c_int32 || !row_scale || !col_scale || !out) {
        set_last_error("c_int32, row_scale, col_scale, and out must be non-null");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    if (c_stride_m < N || out_stride_m < N) {
        set_last_error("c_stride_m and out_stride_m must be >= N");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    if (residual != nullptr && res_stride_m < N) {
        set_last_error("res_stride_m must be >= N");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    int64_t total = 0;
    int64_t tmp = 0;
    if (mul_overflow_i64(M, N, &total) ||
        mul_overflow_i64(M, c_stride_m, &tmp) ||
        mul_overflow_i64(M, out_stride_m, &tmp) ||
        (residual != nullptr && mul_overflow_i64(M, res_stride_m, &tmp))) {
        set_last_error("Dimension/stride product overflows int64_t");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    if ((total + 255) / 256 > kMaxGridDimX) {
        set_last_error("Launch grid exceeds max CUDA gridDim.x (INT32_MAX)");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    if (gate != nullptr && !gate_per_token && S <= 0) {
        set_last_error("S must be positive when gate is per-batch");
        return PPU_INT8_DIT_ERR_INVALID_ARG;
    }
    if (out_dtype != PPU_INT8_DIT_DTYPE_FP16 && out_dtype != PPU_INT8_DIT_DTYPE_BF16) {
        set_last_error("dequant_epilogue supports FP16 and BF16 outputs");
        return PPU_INT8_DIT_ERR_UNSUPPORTED;
    }
    if (bias != nullptr &&
        bias_dtype != PPU_INT8_DIT_DTYPE_FP16 &&
        bias_dtype != PPU_INT8_DIT_DTYPE_BF16 &&
        bias_dtype != PPU_INT8_DIT_DTYPE_FP32) {
        set_last_error("bias supports FP16, BF16, and FP32");
        return PPU_INT8_DIT_ERR_UNSUPPORTED;
    }
    if (gate != nullptr &&
        gate_dtype != PPU_INT8_DIT_DTYPE_FP16 &&
        gate_dtype != PPU_INT8_DIT_DTYPE_BF16 &&
        gate_dtype != PPU_INT8_DIT_DTYPE_FP32) {
        set_last_error("gate supports FP16, BF16, and FP32");
        return PPU_INT8_DIT_ERR_UNSUPPORTED;
    }

    DeviceGuard guard(device_id);
    if (guard.err != cudaSuccess) {
        set_cuda_error("cudaSetDevice failed", guard.err);
        return PPU_INT8_DIT_ERR_CUDA;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaError_t err = (out_dtype == PPU_INT8_DIT_DTYPE_BF16)
        ? launch_dequant_epilogue<__nv_bfloat16>(
              c_int32, c_stride_m, row_scale, col_scale,
              bias, bias_dtype, gate, gate_dtype, gate_per_token, S,
              residual, res_stride_m, out, out_stride_m, M, N, stream)
        : launch_dequant_epilogue<__half>(
              c_int32, c_stride_m, row_scale, col_scale,
              bias, bias_dtype, gate, gate_dtype, gate_per_token, S,
              residual, res_stride_m, out, out_stride_m, M, N, stream);
    if (err != cudaSuccess) {
        set_cuda_error("ppu_int8_dit_dequant_epilogue launch failed", err);
        return PPU_INT8_DIT_ERR_CUDA;
    }
    return PPU_INT8_DIT_OK;
}

}  // extern "C"
