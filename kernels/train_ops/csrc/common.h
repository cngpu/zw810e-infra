#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

namespace ppu_train_ops {

enum DtypeCode : int {
    DTYPE_BF16 = 0,
    DTYPE_FP16 = 1,
    DTYPE_FP32 = 2,
    DTYPE_FP64 = 3,
};

// RAII CUDA/PPU device guard: switches to target device and restores on exit.
struct DeviceGuard {
    int prev_device = -1;
    bool switched = false;
    cudaError_t init_err = cudaSuccess;

    explicit DeviceGuard(int device) {
        if (device < 0) return;
        init_err = cudaGetDevice(&prev_device);
        if (init_err == cudaSuccess && prev_device != device) {
            init_err = cudaSetDevice(device);
            if (init_err == cudaSuccess) {
                switched = true;
            }
        }
    }

    ~DeviceGuard() {
        if (switched && prev_device >= 0) {
            cudaSetDevice(prev_device);
        }
    }

    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
};

// Scalar conversion helpers (FP32 compute for bf16/fp16/fp32, FP64 for fp64).
template <typename T>
struct AccType {
    using type = float;
};

template <>
struct AccType<double> {
    using type = double;
};

template <typename T>
using acc_t = typename AccType<T>::type;

template <typename T>
__device__ __forceinline__ acc_t<T> to_acc(T v);

template <>
__device__ __forceinline__ float to_acc<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_acc<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_acc<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ double to_acc<double>(double v) {
    return v;
}

template <typename T>
__device__ __forceinline__ T from_acc(acc_t<T> v);

template <>
__device__ __forceinline__ __nv_bfloat16 from_acc<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

template <>
__device__ __forceinline__ __half from_acc<__half>(float v) {
    return __float2half_rn(v);
}

template <>
__device__ __forceinline__ float from_acc<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ double from_acc<double>(double v) {
    return v;
}

template <typename T>
__device__ __forceinline__ float to_float(T v) {
    return static_cast<float>(to_acc<T>(v));
}

template <typename T>
__device__ __forceinline__ T from_float(float v) {
    return from_acc<T>(static_cast<acc_t<T>>(v));
}

// 128-bit vectorized pack for 16-bit types (8 elements per uint4).
// Trivially copyable struct so C++17 NVCC/HGCC never deletes copy constructors.
template <typename T>
struct alignas(16) Pack8 {
    uint4 v;
};

__device__ __forceinline__ uint4 ld_b128(const void* ptr) {
    return *reinterpret_cast<const uint4*>(ptr);
}

__device__ __forceinline__ void st_b128(void* ptr, uint4 val) {
    *reinterpret_cast<uint4*>(ptr) = val;
}

__device__ __forceinline__ float4 ld_f4(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

__device__ __forceinline__ void st_f4(float* ptr, float4 val) {
    *reinterpret_cast<float4*>(ptr) = val;
}

template <typename T>
__device__ __forceinline__ void unpack8_to_float(const Pack8<T>& p, float out[8]);

template <>
__device__ __forceinline__ void unpack8_to_float<__nv_bfloat16>(const Pack8<__nv_bfloat16>& p, float out[8]) {
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&p.v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(pairs[i]);
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}

template <>
__device__ __forceinline__ void unpack8_to_float<__half>(const Pack8<__half>& p, float out[8]) {
    const __half2* pairs = reinterpret_cast<const __half2*>(&p.v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(pairs[i]);
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}

template <typename T>
__device__ __forceinline__ Pack8<T> pack8_from_float(const float in[8]);

template <>
__device__ __forceinline__ Pack8<__nv_bfloat16> pack8_from_float<__nv_bfloat16>(const float in[8]) {
    Pack8<__nv_bfloat16> p;
    __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&p.v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        pairs[i] = __float22bfloat162_rn(make_float2(in[2 * i], in[2 * i + 1]));
    }
    return p;
}

template <>
__device__ __forceinline__ Pack8<__half> pack8_from_float<__half>(const float in[8]) {
    Pack8<__half> p;
    __half2* pairs = reinterpret_cast<__half2*>(&p.v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        pairs[i] = __float22half2_rn(make_float2(in[2 * i], in[2 * i + 1]));
    }
    return p;
}

// Warp and block reductions (PPU-ZW810E / sm_80 warpSize == 32).
template <typename Acc>
__device__ __forceinline__ Acc warp_reduce_sum(Acc val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <typename Acc>
__device__ __forceinline__ Acc block_reduce_sum(Acc val, Acc* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    Acc total = static_cast<Acc>(0);
    if (warp == 0) {
        total = (lane < num_warps) ? smem[lane] : static_cast<Acc>(0);
        total = warp_reduce_sum(total);
        if (lane == 0) {
            smem[0] = total;
        }
    }
    __syncthreads();
    const Acc result = smem[0];
    __syncthreads();
    return result;
}

template <typename Acc>
__device__ __forceinline__ void block_reduce_sum2(Acc v0, Acc v1, Acc& out0, Acc& out1, Acc* smem0, Acc* smem1) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    v0 = warp_reduce_sum(v0);
    v1 = warp_reduce_sum(v1);
    if (lane == 0) {
        smem0[warp] = v0;
        smem1[warp] = v1;
    }
    __syncthreads();
    if (warp == 0) {
        Acc t0 = (lane < num_warps) ? smem0[lane] : static_cast<Acc>(0);
        Acc t1 = (lane < num_warps) ? smem1[lane] : static_cast<Acc>(0);
        t0 = warp_reduce_sum(t0);
        t1 = warp_reduce_sum(t1);
        if (lane == 0) {
            smem0[0] = t0;
            smem1[0] = t1;
        }
    }
    __syncthreads();
    const Acc r0 = smem0[0];
    const Acc r1 = smem1[0];
    __syncthreads();
    out0 = r0;
    out1 = r1;
}

inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

}  // namespace ppu_train_ops
