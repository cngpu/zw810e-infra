#include "w4a16_gemm.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

namespace {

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

// RAII device guard ensuring caller's active CUDA/PPU device is always restored.
struct DeviceGuard {
    int prev_device = -1;
    bool switched = false;
    cudaError_t err = cudaSuccess;

    explicit DeviceGuard(int target_device) {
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

// Fast 1-instruction LOP3 ((a & b) | c) on sm_80 / PPU-ZW810E (ppu_10)
__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t res;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

// ============================================================================
// Type Traits & PTX mma.sync.aligned.m16n8k16 Dispatch for FP16 and BF16
// ============================================================================
template <typename T>
struct TypeTraits;

template <>
struct TypeTraits<__half> {
    using Vec2 = __half2;
    // IEEE FP16 1024.0f = 0x6400 (mantissa LSB = 1.0): 1024 + q (q in 0..15) and
    // 1024 + zp (zp in 0..16, including GPTQ v1 z=15 -> 16) are ALL exact!
    static constexpr uint32_t kMagicPacked = 0x64006400u;
    static constexpr float kMagicBias = 1024.0f;

    __device__ __forceinline__ static float to_float(__half v) { return __half2float(v); }
    __device__ __forceinline__ static __half from_float(float v) { return __float2half_rn(v); }
    __device__ __forceinline__ static float2 to_float2(Vec2 v) { return __half22float2(v); }
    __device__ __forceinline__ static Vec2 make_vec2(float v) { return __float2half2_rn(v); }
    __device__ __forceinline__ static Vec2 bitcast_vec2(uint32_t u) {
        return *reinterpret_cast<Vec2*>(&u);
    }
    __device__ __forceinline__ static uint32_t vec2_to_u32(Vec2 v) {
        return *reinterpret_cast<uint32_t*>(&v);
    }
    __device__ __forceinline__ static Vec2 sub2(Vec2 a, Vec2 b) { return __hsub2(a, b); }
    __device__ __forceinline__ static Vec2 mul2(Vec2 a, Vec2 b) { return __hmul2(a, b); }

    __device__ __forceinline__ static void mma_m16n8k16(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1
    ) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
};

template <>
struct TypeTraits<__nv_bfloat16> {
    using Vec2 = __nv_bfloat162;
    // BF16 128.0f = 0x4300 (mantissa LSB = 1.0): 128 + q (q in 0..15) and
    // 128 + zp (zp in 0..16, including GPTQ v1 z=15 -> 16) are ALL exact!
    static constexpr uint32_t kMagicPacked = 0x43004300u;
    static constexpr float kMagicBias = 128.0f;

    __device__ __forceinline__ static float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
    __device__ __forceinline__ static __nv_bfloat16 from_float(float v) { return __float2bfloat16_rn(v); }
    __device__ __forceinline__ static float2 to_float2(Vec2 v) { return __bfloat1622float2(v); }
    __device__ __forceinline__ static Vec2 make_vec2(float v) { return __float2bfloat162_rn(v); }
    __device__ __forceinline__ static Vec2 bitcast_vec2(uint32_t u) {
        return *reinterpret_cast<Vec2*>(&u);
    }
    __device__ __forceinline__ static uint32_t vec2_to_u32(Vec2 v) {
        return *reinterpret_cast<uint32_t*>(&v);
    }
    __device__ __forceinline__ static Vec2 sub2(Vec2 a, Vec2 b) { return __hsub2(a, b); }
    __device__ __forceinline__ static Vec2 mul2(Vec2 a, Vec2 b) { return __hmul2(a, b); }

    __device__ __forceinline__ static void mma_m16n8k16(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1
    ) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
};

// Overflow-safe FP32 dot product of 4 weight pairs (q - zp) with 4 activation pairs.
// Promoting to FP32 BEFORE multiplication guarantees FP16 decode NEVER overflows to inf
// even when |x| is near FP16_MAX (65504) and scale is tiny!
template <typename T>
__device__ __forceinline__ float dot8_fp32_overflow_safe(
    const T* xm,
    const float2& w0, const float2& w1, const float2& w2, const float2& w3
) {
    using TT = TypeTraits<T>;
    const uint32_t x0 = __ldg(reinterpret_cast<const uint32_t*>(xm));
    const uint32_t x1 = __ldg(reinterpret_cast<const uint32_t*>(xm + 8));
    const uint32_t x2 = __ldg(reinterpret_cast<const uint32_t*>(xm + 16));
    const uint32_t x3 = __ldg(reinterpret_cast<const uint32_t*>(xm + 24));

    const float2 fx0 = TT::to_float2(TT::bitcast_vec2(x0));
    const float2 fx1 = TT::to_float2(TT::bitcast_vec2(x1));
    const float2 fx2 = TT::to_float2(TT::bitcast_vec2(x2));
    const float2 fx3 = TT::to_float2(TT::bitcast_vec2(x3));

    float d = fx0.x * w0.x;
    d = __fmaf_rn(fx0.y, w0.y, d);
    d = __fmaf_rn(fx1.x, w1.x, d);
    d = __fmaf_rn(fx1.y, w1.y, d);
    d = __fmaf_rn(fx2.x, w2.x, d);
    d = __fmaf_rn(fx2.y, w2.y, d);
    d = __fmaf_rn(fx3.x, w3.x, d);
    d = __fmaf_rn(fx3.y, w3.y, d);
    return d;
}

// ============================================================================
// Kernel 1: 512B-Coalesced High-Bandwidth Decode GEMV/GEMM (M = 1..2)
// Compile-time GROUP_SHIFT + overflow-safe FP32 FMA accumulation.
// ============================================================================
template <typename T, int M_TILE, int GROUP_SHIFT, bool HAS_ZP, int WARPS_PER_BLOCK>
__global__ void ppu_marlin_decode_kernel(
    const T* __restrict__ x,
    const uint4* __restrict__ qw_u4,
    const T* __restrict__ scales,
    const uint8_t* __restrict__ zeros,
    const T* __restrict__ bias,
    T* __restrict__ y,
    int M,
    int N,
    int K,
    int bias_row_stride
) {
    using TT = TypeTraits<T>;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int group_id = lane_id >> 2;  // 0..7
    const int tid_g = lane_id & 3;      // 0..3

    const int n_tile = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int gn = (n_tile << 3) + group_id;
    const int m_base = blockIdx.y * M_TILE;
    if (gn >= N) return;

    const int m_valid = min(M_TILE, M - m_base);
    const int k_full_tiles = K >> 7;
    const int k_tiles_total = (K + 127) >> 7;
    const int num_groups = (K >> 5) >> GROUP_SHIFT;

    const T* sc_row = scales + static_cast<size_t>(gn) * num_groups;
    const uint8_t* zp_row = HAS_ZP ? (zeros + static_cast<size_t>(gn) * num_groups) : nullptr;

    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    const typename TT::Vec2 sym_bias_vec = TT::make_vec2(TT::kMagicBias + 8.0f);
    constexpr uint32_t kMask = 0x000f000fu;
    constexpr uint32_t kMagic = TT::kMagicPacked;

    // Main branch-free loop over all full K=128 tiles
    for (int kt = 0; kt < k_full_tiles; ++kt) {
        const uint4 w4 = __ldg(qw_u4 + (static_cast<size_t>(n_tile) * k_tiles_total + kt) * 32 + lane_id);
        const int k_tile_start = (kt << 7) + (tid_g << 1);
        const uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};

        if constexpr (GROUP_SHIFT == 2) {
            const float s_val = TT::to_float(__ldg(sc_row + kt));
            const typename TT::Vec2 bias_vec = HAS_ZP
                ? TT::make_vec2(TT::kMagicBias + static_cast<float>(__ldg(zp_row + kt)))
                : sym_bias_vec;

            float g_acc[M_TILE];
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) g_acc[m] = 0.0f;

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t p = words[ks];
                const int kb = k_tile_start + (ks << 5);
                const float2 w0 = TT::to_float2(TT::sub2(TT::bitcast_vec2(lop3_and_or(p,       kMask, kMagic)), bias_vec));
                const float2 w1 = TT::to_float2(TT::sub2(TT::bitcast_vec2(lop3_and_or(p >> 4,  kMask, kMagic)), bias_vec));
                const float2 w2 = TT::to_float2(TT::sub2(TT::bitcast_vec2(lop3_and_or(p >> 8,  kMask, kMagic)), bias_vec));
                const float2 w3 = TT::to_float2(TT::sub2(TT::bitcast_vec2(lop3_and_or(p >> 12, kMask, kMagic)), bias_vec));

                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m < m_valid) {
                        const T* xm = x + static_cast<size_t>(m_base + m) * K + kb;
                        g_acc[m] += dot8_fp32_overflow_safe<T>(xm, w0, w1, w2, w3);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                acc[m] = __fmaf_rn(g_acc[m], s_val, acc[m]);
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int g = ((kt << 2) + ks) >> GROUP_SHIFT;
                const float s_val = TT::to_float(__ldg(sc_row + g));
                const typename TT::Vec2 bias_vec = HAS_ZP
                    ? TT::make_vec2(TT::kMagicBias + static_cast<float>(__ldg(zp_row + g)))
                    : sym_bias_vec;

                const uint32_t p = words[ks];
                const int kb = k_tile_start + (ks << 5);
                const float2 w0 = TT::to_float2(TT::sub2(TT::bitcast_vec2(lop3_and_or(p,       kMask, kMagic)), bias_vec));
                const float2 w1 = TT::to_float2(TT::sub2(TT::bitcast_vec2(lop3_and_or(p >> 4,  kMask, kMagic)), bias_vec));
                const float2 w2 = TT::to_float2(TT::sub2(TT::bitcast_vec2(lop3_and_or(p >> 8,  kMask, kMagic)), bias_vec));
                const float2 w3 = TT::to_float2(TT::sub2(TT::bitcast_vec2(lop3_and_or(p >> 12, kMask, kMagic)), bias_vec));

                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m < m_valid) {
                        const T* xm = x + static_cast<size_t>(m_base + m) * K + kb;
                        acc[m] = __fmaf_rn(dot8_fp32_overflow_safe<T>(xm, w0, w1, w2, w3), s_val, acc[m]);
                    }
                }
            }
        }
    }

    // Optional tail tile when K % 128 != 0 (only possible for G=32 or G=64)
    if (k_tiles_total > k_full_tiles) {
        const int kt = k_full_tiles;
        const uint4 w4 = __ldg(qw_u4 + (static_cast<size_t>(n_tile) * k_tiles_total + kt) * 32 + lane_id);
        const uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
        for (int ks = 0; ks < 4; ++ks) {
            const int kb = (kt << 7) + (ks << 5) + (tid_g << 1);
            if (kb >= K) break;
            const int g = ((kt << 2) + ks) >> GROUP_SHIFT;
            const float s_val = TT::to_float(__ldg(sc_row + g));
            const typename TT::Vec2 bias_vec = HAS_ZP
                ? TT::make_vec2(TT::kMagicBias + static_cast<float>(__ldg(zp_row + g)))
                : sym_bias_vec;
            const uint32_t p = words[ks];
            const float2 w0 = TT::to_float2(TT::sub2(TT::bitcast_vec2(lop3_and_or(p,       kMask, kMagic)), bias_vec));
            const float2 w1 = TT::to_float2(TT::sub2(TT::bitcast_vec2(lop3_and_or(p >> 4,  kMask, kMagic)), bias_vec));
            const float2 w2 = TT::to_float2(TT::sub2(TT::bitcast_vec2(lop3_and_or(p >> 8,  kMask, kMagic)), bias_vec));
            const float2 w3 = TT::to_float2(TT::sub2(TT::bitcast_vec2(lop3_and_or(p >> 12, kMask, kMagic)), bias_vec));
            for (int m = 0; m < M_TILE; ++m) {
                if (m < m_valid) {
                    const T* xm = x + static_cast<size_t>(m_base + m) * K + kb;
                    acc[m] = __fmaf_rn(dot8_fp32_overflow_safe<T>(xm, w0, w1, w2, w3), s_val, acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        acc[m] += __shfl_down_sync(0xffffffffu, acc[m], 2);
        acc[m] += __shfl_down_sync(0xffffffffu, acc[m], 1);
        if (tid_g == 0 && m < m_valid) {
            const int gm = m_base + m;
            const float b_val = bias
                ? TT::to_float(__ldg(bias + static_cast<size_t>(gm) * bias_row_stride + gn))
                : 0.0f;
            y[static_cast<size_t>(gm) * N + gn] = TT::from_float(acc[m] + b_val);
        }
    }
}

// ============================================================================
// Kernel 2: Zero-Shuffle 512B-Coalesced PTX mma.sync.aligned.m16n8k16 Kernel
// Uses XOR-swizzled sA[16][128] for 100% bank-conflict-free shared memory loads!
// ============================================================================
template <typename T, int WN_TILES, int WARPS_N, int GROUP_SHIFT, bool HAS_ZP>
__global__ void ppu_marlin_mma_m16_kernel(
    const T* __restrict__ x,
    const uint4* __restrict__ qw_u4,
    const T* __restrict__ scales,
    const uint8_t* __restrict__ zeros,
    const T* __restrict__ bias,
    T* __restrict__ y,
    int M,
    int N,
    int K,
    int bias_row_stride
) {
    using TT = TypeTraits<T>;
    constexpr int BM = 16;
    constexpr int BK = 128;
    constexpr int NUM_THREADS = WARPS_N * 32;
    constexpr uint32_t kMask = 0x000f000fu;
    constexpr uint32_t kMagic = TT::kMagicPacked;

    // XOR-swizzled sA[16][128]: chunk v (8 elems = 16B) in row r is stored at (v ^ (r & 7)) * 8.
    // Guarantees 16B alignment for uint4 writes AND zero shared-memory bank conflicts for reads!
    __shared__ T sA[BM * BK];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_g = lane_id & 3;
    const int r0_swiz = group_id;          // group_id & 7 == group_id
    const int r8_swiz = group_id;          // (group_id + 8) & 7 == group_id

    const int block_m = blockIdx.y * BM;
    const int warp_n_tile_base = (blockIdx.x * WARPS_N + warp_id) * WN_TILES;
    const int k_full_tiles = K >> 7;
    const int k_tiles_total = (K + 127) >> 7;
    const int num_groups = (K >> 5) >> GROUP_SHIFT;

    float acc[WN_TILES][4];
    #pragma unroll
    for (int j = 0; j < WN_TILES; ++j) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    }

    const typename TT::Vec2 sym_bias_vec = TT::make_vec2(TT::kMagicBias + 8.0f);

    // Helper lambda for reading swizzled pair at (row, chunk_v, pair_offset)
    auto load_sA_u32 = [&](int row, int chunk_v) __attribute__((always_inline)) -> uint32_t {
        const int sv = chunk_v ^ (row & 7);
        return *reinterpret_cast<const uint32_t*>(sA + row * BK + (sv << 3) + (tid_g << 1));
    };

    // Main branch-free loop over all full K=128 tiles
    for (int kt = 0; kt < k_full_tiles; ++kt) {
        const int k_tile_start = kt << 7;

        constexpr int TOTAL_U4 = BM * (BK / 8);
        #pragma unroll
        for (int idx = tid; idx < TOTAL_U4; idx += NUM_THREADS) {
            const int r = idx >> 4;
            const int v = idx & 15;
            const int sv = v ^ (r & 7);
            const int gm = block_m + r;
            uint4* dst = reinterpret_cast<uint4*>(sA + r * BK + (sv << 3));
            if (gm < M) {
                *dst = __ldg(reinterpret_cast<const uint4*>(
                    x + static_cast<size_t>(gm) * K + k_tile_start + (v << 3)));
            } else {
                *dst = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < WN_TILES; ++j) {
            const int n_tile = warp_n_tile_base + j;
            const int gn = (n_tile << 3) + group_id;
            const bool valid_n = (gn < N);
            const uint4 w4 = valid_n
                ? __ldg(qw_u4 + (static_cast<size_t>(n_tile) * k_tiles_total + kt) * 32 + lane_id)
                : make_uint4(0, 0, 0, 0);
            const uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};

            if constexpr (GROUP_SHIFT == 2) {
                const typename TT::Vec2 sc_vec = valid_n
                    ? TT::make_vec2(TT::to_float(__ldg(scales + static_cast<size_t>(gn) * num_groups + kt)))
                    : TT::make_vec2(0.0f);
                const typename TT::Vec2 bias_vec = (HAS_ZP && valid_n)
                    ? TT::make_vec2(TT::kMagicBias + static_cast<float>(__ldg(zeros + static_cast<size_t>(gn) * num_groups + kt)))
                    : sym_bias_vec;

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint32_t p = words[ks];
                    const int cv = ks << 2; // chunk index for ks*32

                    uint32_t u0 = lop3_and_or(p,      kMask, kMagic);
                    uint32_t u1 = lop3_and_or(p >> 4, kMask, kMagic);
                    uint32_t b0 = TT::vec2_to_u32(TT::mul2(TT::sub2(TT::bitcast_vec2(u0), bias_vec), sc_vec));
                    uint32_t b1 = TT::vec2_to_u32(TT::mul2(TT::sub2(TT::bitcast_vec2(u1), bias_vec), sc_vec));

                    uint32_t a0 = load_sA_u32(group_id,     cv + 0);
                    uint32_t a1 = load_sA_u32(group_id + 8, cv + 0);
                    uint32_t a2 = load_sA_u32(group_id,     cv + 1);
                    uint32_t a3 = load_sA_u32(group_id + 8, cv + 1);
                    TT::mma_m16n8k16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], a0, a1, a2, a3, b0, b1);

                    uint32_t u2 = lop3_and_or(p >> 8,  kMask, kMagic);
                    uint32_t u3 = lop3_and_or(p >> 12, kMask, kMagic);
                    uint32_t b2 = TT::vec2_to_u32(TT::mul2(TT::sub2(TT::bitcast_vec2(u2), bias_vec), sc_vec));
                    uint32_t b3 = TT::vec2_to_u32(TT::mul2(TT::sub2(TT::bitcast_vec2(u3), bias_vec), sc_vec));

                    uint32_t a4 = load_sA_u32(group_id,     cv + 2);
                    uint32_t a5 = load_sA_u32(group_id + 8, cv + 2);
                    uint32_t a6 = load_sA_u32(group_id,     cv + 3);
                    uint32_t a7 = load_sA_u32(group_id + 8, cv + 3);
                    TT::mma_m16n8k16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], a4, a5, a6, a7, b2, b3);
                }
            } else {
                const T* sc_row = valid_n ? (scales + static_cast<size_t>(gn) * num_groups) : nullptr;
                const uint8_t* zp_row = (HAS_ZP && valid_n) ? (zeros + static_cast<size_t>(gn) * num_groups) : nullptr;

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int g = ((kt << 2) + ks) >> GROUP_SHIFT;
                    const typename TT::Vec2 sc_vec = valid_n
                        ? TT::make_vec2(TT::to_float(__ldg(sc_row + g)))
                        : TT::make_vec2(0.0f);
                    const typename TT::Vec2 bias_vec = (HAS_ZP && valid_n)
                        ? TT::make_vec2(TT::kMagicBias + static_cast<float>(__ldg(zp_row + g)))
                        : sym_bias_vec;

                    const uint32_t p = words[ks];
                    const int cv = ks << 2;

                    uint32_t u0 = lop3_and_or(p,      kMask, kMagic);
                    uint32_t u1 = lop3_and_or(p >> 4, kMask, kMagic);
                    uint32_t b0 = TT::vec2_to_u32(TT::mul2(TT::sub2(TT::bitcast_vec2(u0), bias_vec), sc_vec));
                    uint32_t b1 = TT::vec2_to_u32(TT::mul2(TT::sub2(TT::bitcast_vec2(u1), bias_vec), sc_vec));

                    uint32_t a0 = load_sA_u32(group_id,     cv + 0);
                    uint32_t a1 = load_sA_u32(group_id + 8, cv + 0);
                    uint32_t a2 = load_sA_u32(group_id,     cv + 1);
                    uint32_t a3 = load_sA_u32(group_id + 8, cv + 1);
                    TT::mma_m16n8k16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], a0, a1, a2, a3, b0, b1);

                    uint32_t u2 = lop3_and_or(p >> 8,  kMask, kMagic);
                    uint32_t u3 = lop3_and_or(p >> 12, kMask, kMagic);
                    uint32_t b2 = TT::vec2_to_u32(TT::mul2(TT::sub2(TT::bitcast_vec2(u2), bias_vec), sc_vec));
                    uint32_t b3 = TT::vec2_to_u32(TT::mul2(TT::sub2(TT::bitcast_vec2(u3), bias_vec), sc_vec));

                    uint32_t a4 = load_sA_u32(group_id,     cv + 2);
                    uint32_t a5 = load_sA_u32(group_id + 8, cv + 2);
                    uint32_t a6 = load_sA_u32(group_id,     cv + 3);
                    uint32_t a7 = load_sA_u32(group_id + 8, cv + 3);
                    TT::mma_m16n8k16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], a4, a5, a6, a7, b2, b3);
                }
            }
        }
        __syncthreads();
    }

    // Optional tail tile when K % 128 != 0
    if (k_tiles_total > k_full_tiles) {
        const int kt = k_full_tiles;
        const int k_tile_start = kt << 7;
        constexpr int TOTAL_U4 = BM * (BK / 8);
        for (int idx = tid; idx < TOTAL_U4; idx += NUM_THREADS) {
            const int r = idx >> 4;
            const int v = idx & 15;
            const int sv = v ^ (r & 7);
            const int gm = block_m + r;
            const int gk = k_tile_start + (v << 3);
            uint4* dst = reinterpret_cast<uint4*>(sA + r * BK + (sv << 3));
            if (gm < M && gk < K) {
                *dst = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(gm) * K + gk));
            } else {
                *dst = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        for (int j = 0; j < WN_TILES; ++j) {
            const int n_tile = warp_n_tile_base + j;
            const int gn = (n_tile << 3) + group_id;
            const bool valid_n = (gn < N);
            const uint4 w4 = valid_n
                ? __ldg(qw_u4 + (static_cast<size_t>(n_tile) * k_tiles_total + kt) * 32 + lane_id)
                : make_uint4(0, 0, 0, 0);
            const uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
            const T* sc_row = valid_n ? (scales + static_cast<size_t>(gn) * num_groups) : nullptr;
            const uint8_t* zp_row = (HAS_ZP && valid_n) ? (zeros + static_cast<size_t>(gn) * num_groups) : nullptr;

            for (int ks = 0; ks < 4; ++ks) {
                const int k0 = ks << 5;
                if (k_tile_start + k0 >= K) break;
                const int g = ((kt << 2) + ks) >> GROUP_SHIFT;
                const typename TT::Vec2 sc_vec = valid_n
                    ? TT::make_vec2(TT::to_float(__ldg(sc_row + g)))
                    : TT::make_vec2(0.0f);
                const typename TT::Vec2 bias_vec = (HAS_ZP && valid_n)
                    ? TT::make_vec2(TT::kMagicBias + static_cast<float>(__ldg(zp_row + g)))
                    : sym_bias_vec;

                const uint32_t p = words[ks];
                const int cv = ks << 2;

                uint32_t u0 = lop3_and_or(p,      kMask, kMagic);
                uint32_t u1 = lop3_and_or(p >> 4, kMask, kMagic);
                uint32_t b0 = TT::vec2_to_u32(TT::mul2(TT::sub2(TT::bitcast_vec2(u0), bias_vec), sc_vec));
                uint32_t b1 = TT::vec2_to_u32(TT::mul2(TT::sub2(TT::bitcast_vec2(u1), bias_vec), sc_vec));
                uint32_t a0 = load_sA_u32(group_id,     cv + 0);
                uint32_t a1 = load_sA_u32(group_id + 8, cv + 0);
                uint32_t a2 = load_sA_u32(group_id,     cv + 1);
                uint32_t a3 = load_sA_u32(group_id + 8, cv + 1);
                TT::mma_m16n8k16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], a0, a1, a2, a3, b0, b1);

                uint32_t u2 = lop3_and_or(p >> 8,  kMask, kMagic);
                uint32_t u3 = lop3_and_or(p >> 12, kMask, kMagic);
                uint32_t b2 = TT::vec2_to_u32(TT::mul2(TT::sub2(TT::bitcast_vec2(u2), bias_vec), sc_vec));
                uint32_t b3 = TT::vec2_to_u32(TT::mul2(TT::sub2(TT::bitcast_vec2(u3), bias_vec), sc_vec));
                uint32_t a4 = load_sA_u32(group_id,     cv + 2);
                uint32_t a5 = load_sA_u32(group_id + 8, cv + 2);
                uint32_t a6 = load_sA_u32(group_id,     cv + 3);
                uint32_t a7 = load_sA_u32(group_id + 8, cv + 3);
                TT::mma_m16n8k16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], a4, a5, a6, a7, b2, b3);
            }
        }
        __syncthreads();
    }

    (void)r0_swiz;
    (void)r8_swiz;

    const int r0 = block_m + group_id;
    const int r8 = r0 + 8;
    #pragma unroll
    for (int j = 0; j < WN_TILES; ++j) {
        const int c0 = (warp_n_tile_base + j) * 8 + (tid_g << 1);
        if (r0 < M && c0 < N) {
            const size_t row_off0 = static_cast<size_t>(r0) * bias_row_stride;
            const float b0_val = bias ? TT::to_float(__ldg(bias + row_off0 + c0)) : 0.0f;
            y[static_cast<size_t>(r0) * N + c0] = TT::from_float(acc[j][0] + b0_val);
            if (c0 + 1 < N) {
                const float b1_val = bias ? TT::to_float(__ldg(bias + row_off0 + c0 + 1)) : 0.0f;
                y[static_cast<size_t>(r0) * N + c0 + 1] = TT::from_float(acc[j][1] + b1_val);
            }
        }
        if (r8 < M && c0 < N) {
            const size_t row_off8 = static_cast<size_t>(r8) * bias_row_stride;
            const float b0_val = bias ? TT::to_float(__ldg(bias + row_off8 + c0)) : 0.0f;
            y[static_cast<size_t>(r8) * N + c0] = TT::from_float(acc[j][2] + b0_val);
            if (c0 + 1 < N) {
                const float b1_val = bias ? TT::to_float(__ldg(bias + row_off8 + c0 + 1)) : 0.0f;
                y[static_cast<size_t>(r8) * N + c0 + 1] = TT::from_float(acc[j][3] + b1_val);
            }
        }
    }
}

// ============================================================================
// Kernel 3: High-Bandwidth 512B-Coalesced Dequantize Kernel
// ============================================================================
template <typename T, bool HAS_ZP>
__global__ void ppu_marlin_dequantize_kernel(
    const uint4* __restrict__ qw_u4,
    const T* __restrict__ scales,
    const uint8_t* __restrict__ zeros,
    T* __restrict__ out_w,
    int N,
    int K,
    int group_shift
) {
    using TT = TypeTraits<T>;
    const int n_tiles = (N + 7) >> 3;
    const int k_tiles_128 = (K + 127) >> 7;
    const int num_groups = (K >> 5) >> group_shift;

    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane_id = threadIdx.x & 31;
    const int total_tiles = n_tiles * k_tiles_128;
    if (global_warp >= total_tiles) return;

    const int n_tile = global_warp / k_tiles_128;
    const int kt = global_warp - n_tile * k_tiles_128;
    const int group_id = lane_id >> 2;
    const int tid_g = lane_id & 3;
    const int gn = (n_tile << 3) + group_id;
    if (gn >= N) return;

    const uint4 w4 = __ldg(qw_u4 + static_cast<size_t>(global_warp) * 32 + lane_id);
    const T* sc_row = scales + static_cast<size_t>(gn) * num_groups;
    const uint8_t* zp_row = HAS_ZP ? (zeros + static_cast<size_t>(gn) * num_groups) : nullptr;
    T* dst_row = out_w + static_cast<size_t>(gn) * K;

    const uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
    const int k_tile_start = kt << 7;
    const typename TT::Vec2 sym_bias_vec = TT::make_vec2(TT::kMagicBias + 8.0f);

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int kb = k_tile_start + (ks << 5) + (tid_g << 1);
        if (kb >= K) break;

        const int g = ((kt << 2) + ks) >> group_shift;
        const typename TT::Vec2 sc_vec = TT::make_vec2(TT::to_float(__ldg(sc_row + g)));
        const typename TT::Vec2 bias_vec = HAS_ZP
            ? TT::make_vec2(TT::kMagicBias + static_cast<float>(__ldg(zp_row + g)))
            : sym_bias_vec;

        const uint32_t p = words[ks];
        constexpr uint32_t kMask = 0x000f000fu;
        constexpr uint32_t kMagic = TT::kMagicPacked;

        const typename TT::Vec2 v0 = TT::mul2(TT::sub2(TT::bitcast_vec2(lop3_and_or(p,       kMask, kMagic)), bias_vec), sc_vec);
        const typename TT::Vec2 v1 = TT::mul2(TT::sub2(TT::bitcast_vec2(lop3_and_or(p >> 4,  kMask, kMagic)), bias_vec), sc_vec);
        const typename TT::Vec2 v2 = TT::mul2(TT::sub2(TT::bitcast_vec2(lop3_and_or(p >> 8,  kMask, kMagic)), bias_vec), sc_vec);
        const typename TT::Vec2 v3 = TT::mul2(TT::sub2(TT::bitcast_vec2(lop3_and_or(p >> 12, kMask, kMagic)), bias_vec), sc_vec);

        *reinterpret_cast<typename TT::Vec2*>(dst_row + kb)      = v0;
        *reinterpret_cast<typename TT::Vec2*>(dst_row + kb + 8)  = v1;
        *reinterpret_cast<typename TT::Vec2*>(dst_row + kb + 16) = v2;
        *reinterpret_cast<typename TT::Vec2*>(dst_row + kb + 24) = v3;
    }
}

template <typename T, int GROUP_SHIFT, bool HAS_ZP>
cudaError_t launch_decode_gs(
    cudaStream_t stream,
    const T* x, const uint4* qw_u4, const T* scales, const uint8_t* zeros, const T* bias, T* y,
    int M, int N, int K, int bias_row_stride
) {
    constexpr int WARPS_PER_BLOCK = 8;
    const int threads = WARPS_PER_BLOCK * 32;
    const int n_tiles = (N + 7) >> 3;
    const int grid_x = (n_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;

    if (M == 1) {
        dim3 grid(grid_x, 1);
        ppu_marlin_decode_kernel<T, 1, GROUP_SHIFT, HAS_ZP, WARPS_PER_BLOCK><<<grid, threads, 0, stream>>>(
            x, qw_u4, scales, zeros, bias, y, M, N, K, bias_row_stride);
    } else if (M == 2) {
        dim3 grid(grid_x, 1);
        ppu_marlin_decode_kernel<T, 2, GROUP_SHIFT, HAS_ZP, WARPS_PER_BLOCK><<<grid, threads, 0, stream>>>(
            x, qw_u4, scales, zeros, bias, y, M, N, K, bias_row_stride);
    } else {
        dim3 grid(grid_x, (M + 3) / 4);
        ppu_marlin_decode_kernel<T, 4, GROUP_SHIFT, HAS_ZP, WARPS_PER_BLOCK><<<grid, threads, 0, stream>>>(
            x, qw_u4, scales, zeros, bias, y, M, N, K, bias_row_stride);
    }
    return cudaGetLastError();
}

template <typename T, int GROUP_SHIFT, bool HAS_ZP>
cudaError_t launch_mma_gs(
    cudaStream_t stream,
    const T* x, const uint4* qw_u4, const T* scales, const uint8_t* zeros, const T* bias, T* y,
    int M, int N, int K, int bias_row_stride
) {
    constexpr int WN_TILES = 2;
    constexpr int WARPS_N = 4;
    dim3 grid((N + 63) / 64, (M + 15) / 16);
    ppu_marlin_mma_m16_kernel<T, WN_TILES, WARPS_N, GROUP_SHIFT, HAS_ZP><<<grid, WARPS_N * 32, 0, stream>>>(
        x, qw_u4, scales, zeros, bias, y, M, N, K, bias_row_stride);
    return cudaGetLastError();
}

template <typename T, bool HAS_ZP>
cudaError_t dispatch_group_shift(
    cudaStream_t stream, bool use_mma, int group_shift,
    const T* x, const uint4* qw_u4, const T* scales, const uint8_t* zeros, const T* bias, T* y,
    int M, int N, int K, int bias_row_stride
) {
    if (use_mma) {
        if (group_shift == 2) return launch_mma_gs<T, 2, HAS_ZP>(stream, x, qw_u4, scales, zeros, bias, y, M, N, K, bias_row_stride);
        if (group_shift == 1) return launch_mma_gs<T, 1, HAS_ZP>(stream, x, qw_u4, scales, zeros, bias, y, M, N, K, bias_row_stride);
        return launch_mma_gs<T, 0, HAS_ZP>(stream, x, qw_u4, scales, zeros, bias, y, M, N, K, bias_row_stride);
    } else {
        if (group_shift == 2) return launch_decode_gs<T, 2, HAS_ZP>(stream, x, qw_u4, scales, zeros, bias, y, M, N, K, bias_row_stride);
        if (group_shift == 1) return launch_decode_gs<T, 1, HAS_ZP>(stream, x, qw_u4, scales, zeros, bias, y, M, N, K, bias_row_stride);
        return launch_decode_gs<T, 0, HAS_ZP>(stream, x, qw_u4, scales, zeros, bias, y, M, N, K, bias_row_stride);
    }
}

inline int group_size_to_shift(int group_size) {
    if (group_size == 32) return 0;
    if (group_size == 64) return 1;
    if (group_size == 128) return 2;
    return -1;
}

inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

} // namespace

extern "C" {

const char* ppu_w4a16_last_error(void) {
    return g_last_err;
}

int ppu_w4a16_gemm(
    int device_id,
    void* stream_ptr,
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
) {
    set_last_error("");
    if (!x || !qweight || !scales || !y) {
        set_last_error("Null pointer passed to ppu_w4a16_gemm");
        return PPU_W4A16_ERR_INVALID_ARG;
    }
    if (!is_aligned_16(x) || !is_aligned_16(qweight)) {
        set_last_error("x and qweight pointers must be 16-byte aligned");
        return PPU_W4A16_ERR_INVALID_ARG;
    }
    if (bias && bias_row_stride != 0 && bias_row_stride != N) {
        set_last_error("bias_row_stride must be 0 (1D [N]) or N (2D [M, N])");
        return PPU_W4A16_ERR_INVALID_ARG;
    }
    if (M <= 0 || N <= 0 || K <= 0) {
        set_last_error("M, N, K must be strictly positive");
        return PPU_W4A16_ERR_INVALID_ARG;
    }
    int group_shift = group_size_to_shift(group_size);
    if (group_shift < 0) {
        set_last_error("group_size must be one of {32, 64, 128}");
        return PPU_W4A16_ERR_UNSUPPORTED;
    }
    if ((K % group_size) != 0 || (K % 32) != 0) {
        set_last_error("K must be a multiple of group_size and 32");
        return PPU_W4A16_ERR_INVALID_ARG;
    }
    if (dtype != PPU_W4A16_DTYPE_FP16 && dtype != PPU_W4A16_DTYPE_BF16) {
        set_last_error("dtype must be FP16 (0) or BF16 (1)");
        return PPU_W4A16_ERR_UNSUPPORTED;
    }

    DeviceGuard guard(device_id);
    if (guard.err != cudaSuccess) {
        set_cuda_error("DeviceGuard failed", guard.err);
        return PPU_W4A16_ERR_CUDA;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const uint4* qw_u4 = reinterpret_cast<const uint4*>(qweight);
    const bool use_mma = (mode == PPU_W4A16_MODE_MARLIN_MMA) ||
                         (mode == PPU_W4A16_MODE_AUTO && M > 2);
    const bool has_zp = (zeros != nullptr);

    cudaError_t err = cudaSuccess;
    if (dtype == PPU_W4A16_DTYPE_FP16) {
        const __half* hx = reinterpret_cast<const __half*>(x);
        const __half* hs = reinterpret_cast<const __half*>(scales);
        const __half* hb = reinterpret_cast<const __half*>(bias);
        __half* hy = reinterpret_cast<__half*>(y);
        err = has_zp
            ? dispatch_group_shift<__half, true>(stream, use_mma, group_shift, hx, qw_u4, hs, zeros, hb, hy, M, N, K, bias_row_stride)
            : dispatch_group_shift<__half, false>(stream, use_mma, group_shift, hx, qw_u4, hs, zeros, hb, hy, M, N, K, bias_row_stride);
    } else {
        const __nv_bfloat16* bx = reinterpret_cast<const __nv_bfloat16*>(x);
        const __nv_bfloat16* bs = reinterpret_cast<const __nv_bfloat16*>(scales);
        const __nv_bfloat16* bb = reinterpret_cast<const __nv_bfloat16*>(bias);
        __nv_bfloat16* by = reinterpret_cast<__nv_bfloat16*>(y);
        err = has_zp
            ? dispatch_group_shift<__nv_bfloat16, true>(stream, use_mma, group_shift, bx, qw_u4, bs, zeros, bb, by, M, N, K, bias_row_stride)
            : dispatch_group_shift<__nv_bfloat16, false>(stream, use_mma, group_shift, bx, qw_u4, bs, zeros, bb, by, M, N, K, bias_row_stride);
    }

    if (err != cudaSuccess) {
        set_cuda_error("Kernel launch failed", err);
        return PPU_W4A16_ERR_CUDA;
    }
    return PPU_W4A16_OK;
}

int ppu_w4a16_dequantize(
    int device_id,
    void* stream_ptr,
    const uint32_t* qweight,
    const void* scales,
    const uint8_t* zeros,
    void* out_w,
    int N,
    int K,
    int group_size,
    int dtype
) {
    set_last_error("");
    if (!qweight || !scales || !out_w) {
        set_last_error("Null pointer passed to ppu_w4a16_dequantize");
        return PPU_W4A16_ERR_INVALID_ARG;
    }
    if (!is_aligned_16(qweight)) {
        set_last_error("qweight pointer must be 16-byte aligned");
        return PPU_W4A16_ERR_INVALID_ARG;
    }
    if (N <= 0 || K <= 0) {
        set_last_error("N and K must be strictly positive");
        return PPU_W4A16_ERR_INVALID_ARG;
    }
    int group_shift = group_size_to_shift(group_size);
    if (group_shift < 0) {
        set_last_error("group_size must be one of {32, 64, 128}");
        return PPU_W4A16_ERR_UNSUPPORTED;
    }
    if ((K % group_size) != 0 || (K % 32) != 0) {
        set_last_error("K must be a multiple of group_size and 32");
        return PPU_W4A16_ERR_INVALID_ARG;
    }

    DeviceGuard guard(device_id);
    if (guard.err != cudaSuccess) {
        set_cuda_error("DeviceGuard failed", guard.err);
        return PPU_W4A16_ERR_CUDA;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const uint4* qw_u4 = reinterpret_cast<const uint4*>(qweight);
    const int n_tiles = (N + 7) >> 3;
    const int k_tiles_128 = (K + 127) >> 7;
    const int total_warps = n_tiles * k_tiles_128;
    const int warps_per_block = 8;
    const int blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    const bool has_zp = (zeros != nullptr);

    if (dtype == PPU_W4A16_DTYPE_FP16) {
        if (has_zp) {
            ppu_marlin_dequantize_kernel<__half, true><<<blocks, warps_per_block * 32, 0, stream>>>(
                qw_u4, reinterpret_cast<const __half*>(scales), zeros,
                reinterpret_cast<__half*>(out_w), N, K, group_shift);
        } else {
            ppu_marlin_dequantize_kernel<__half, false><<<blocks, warps_per_block * 32, 0, stream>>>(
                qw_u4, reinterpret_cast<const __half*>(scales), nullptr,
                reinterpret_cast<__half*>(out_w), N, K, group_shift);
        }
    } else if (dtype == PPU_W4A16_DTYPE_BF16) {
        if (has_zp) {
            ppu_marlin_dequantize_kernel<__nv_bfloat16, true><<<blocks, warps_per_block * 32, 0, stream>>>(
                qw_u4, reinterpret_cast<const __nv_bfloat16*>(scales), zeros,
                reinterpret_cast<__nv_bfloat16*>(out_w), N, K, group_shift);
        } else {
            ppu_marlin_dequantize_kernel<__nv_bfloat16, false><<<blocks, warps_per_block * 32, 0, stream>>>(
                qw_u4, reinterpret_cast<const __nv_bfloat16*>(scales), nullptr,
                reinterpret_cast<__nv_bfloat16*>(out_w), N, K, group_shift);
        }
    } else {
        set_last_error("dtype must be FP16 (0) or BF16 (1)");
        return PPU_W4A16_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        set_cuda_error("w4a16_dequantize kernel launch failed", err);
        return PPU_W4A16_ERR_CUDA;
    }
    return PPU_W4A16_OK;
}

} // extern "C"
