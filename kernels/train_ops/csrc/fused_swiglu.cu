#include "common.h"

namespace {
using namespace ppu_train_ops;

enum SwiGLUOutputs : int {
    OUT_ACT = 0,
    OUT_GATE = 1,
    OUT_UP = 2,
};

// Exponent-scaled 3-factor products eliminate BOTH intermediate overflow (e.g. dy=DBL_MAX,
// u=0.5, g=2) AND intermediate underflow (e.g. g=-700, u=1e-24, dy=1e308 or g=-1000,
// u=1e308, dy=1e308, or FP32 g=-80, u=1e-16, dy=1e16).
__device__ __forceinline__ double mul3_scaled_exp(double a, double b, double c, int extra_exp) {
    if (!isfinite(a) || !isfinite(b) || !isfinite(c)) {
        return (a * b) * c;
    }
    if (a == 0.0 || b == 0.0 || c == 0.0) {
        return 0.0;
    }
    int ea = 0, eb = 0, ec = 0;
    const double ma = frexp(a, &ea);
    const double mb = frexp(b, &eb);
    const double mc = frexp(c, &ec);
    const int64_t total_exp =
        static_cast<int64_t>(ea) + static_cast<int64_t>(eb) +
        static_cast<int64_t>(ec) + static_cast<int64_t>(extra_exp);
    if (total_exp > 2048) return copysign(INFINITY, (ma * mb) * mc);
    if (total_exp < -2048) return copysign(0.0, (ma * mb) * mc);
    return ldexp((ma * mb) * mc, static_cast<int>(total_exp));
}

__device__ __forceinline__ double mul2_scaled_exp(double a, double b, int extra_exp) {
    if (!isfinite(a) || !isfinite(b)) {
        return a * b;
    }
    if (a == 0.0 || b == 0.0) {
        return 0.0;
    }
    int ea = 0, eb = 0;
    const double ma = frexp(a, &ea);
    const double mb = frexp(b, &eb);
    const int64_t total_exp =
        static_cast<int64_t>(ea) + static_cast<int64_t>(eb) + static_cast<int64_t>(extra_exp);
    if (total_exp > 2048) return copysign(INFINITY, ma * mb);
    if (total_exp < -2048) return copysign(0.0, ma * mb);
    return ldexp(ma * mb, static_cast<int>(total_exp));
}

__device__ __noinline__ float mul3_scaled_f(float a, float b, float c) {
    if (!isfinite(a) || !isfinite(b) || !isfinite(c)) {
        return (a * b) * c;
    }
    if (a == 0.0f || b == 0.0f || c == 0.0f) {
        return 0.0f;
    }
    int ea = 0, eb = 0, ec = 0;
    const float ma = frexpf(a, &ea);
    const float mb = frexpf(b, &eb);
    const float mc = frexpf(c, &ec);
    return ldexpf((ma * mb) * mc, ea + eb + ec);
}

__device__ __forceinline__ bool need_scaled_f32(float a, float b, float c) {
    const float aa = fabsf(a), ab = fabsf(b), ac = fabsf(c);
    // When all nonzero magnitudes lie in [1e-10, 1e10], every partial product lies in
    // [1e-20, 1e20] and final product in [1e-30, 1e30] — guaranteed normal FP32 with zero
    // intermediate overflow or underflow. Otherwise use exact frexpf/ldexpf scaling.
    return (aa > 1e10f || (aa > 0.0f && aa < 1e-10f) ||
            ab > 1e10f || (ab > 0.0f && ab < 1e-10f) ||
            ac > 1e10f || (ac > 0.0f && ac < 1e-10f));
}

// Overflow/underflow-safe binary64 helper for FP64 and extreme FP32/BF16 regimes.
template <int Outputs>
__device__ __noinline__ void wide_swiglu(double g, double u, double dy, double& first, double& second) {
    // For g < -700.0, exp(g) underflows FP64 before frexp() can see it, which would turn
    // (0 * inf) into NaN on extreme inputs like g=-1000, u=1e308, dy=1e308.
    // Use Cody-Waite log2-domain range reduction: exp(g) = exp(rem) * 2^k, exact to <0.5 ULP,
    // and combine with frexp(u) / frexp(dy) before reconstructing via ldexp.
    if (g < -700.0 && isfinite(g)) {
        if (g < -1.0e9) {
            // exp(g) < 2^(-1.44e9): product with any finite binary64 (<= 2^1024) underflows to 0.
            if constexpr (Outputs == OUT_ACT) first = isfinite(u) ? 0.0 : (0.0 * u);
            if constexpr (Outputs & OUT_GATE) first = (isfinite(dy) && isfinite(u)) ? 0.0 : ((dy * u) * 0.0);
            if constexpr (Outputs & OUT_UP) second = isfinite(dy) ? 0.0 : (dy * 0.0);
            return;
        }
        constexpr double LOG2E = 1.442695040888963407359924681001892137;
        constexpr double LN2_HI = 0x1.62e42fefa39efp-1;   // high 53 bits of ln(2)
        constexpr double LN2_LO = 0x1.abc9e3b39803fp-56;  // remainder of ln(2)
        const double kf = rint(g * LOG2E);
        const int exp_k = static_cast<int>(kf);
        const double rem = (g - kf * LN2_HI) - kf * LN2_LO;
        const double exp_mant = exp(rem);  // strictly in [0.707, 1.414]
        if constexpr (Outputs == OUT_ACT) {
            first = mul2_scaled_exp(g * exp_mant, u, exp_k);
        }
        if constexpr (Outputs & OUT_GATE) {
            first = mul3_scaled_exp(dy, u, (1.0 + g) * exp_mant, exp_k);
        }
        if constexpr (Outputs & OUT_UP) {
            second = mul2_scaled_exp(dy, g * exp_mant, exp_k);
        }
        return;
    }

    const double e = exp(-fabs(g));
    const double inv = 1.0 / (1.0 + e);
    const double sig = (g < 0.0) ? (e * inv) : inv;
    const double silu = g * sig;
    if constexpr (Outputs == OUT_ACT) {
        first = silu * u;
    }
    if constexpr (Outputs & OUT_GATE) {
        const double one_minus_sig = (g < 0.0) ? inv : (e * inv);
        const double dsilu = sig * (1.0 + g * one_minus_sig);
        first = mul3_scaled_exp(dy, u, dsilu, 0);
    }
    if constexpr (Outputs & OUT_UP) {
        second = dy * silu;
    }
}

template <typename T, int Outputs>
__device__ __forceinline__ void swiglu_eval(
    acc_t<T> gate, acc_t<T> up, acc_t<T> grad, acc_t<T>& first, acc_t<T>& second) {
    if constexpr (std::is_same_v<T, double>) {
        wide_swiglu<Outputs>(gate, up, grad, first, second);
        return;
    } else {
        if constexpr (!std::is_same_v<T, __half>) {
            if ((gate < -80.0f || ((Outputs & OUT_GATE) && (fabsf(grad) > 1e18f || fabsf(up) > 1e18f))) &&
                isfinite(gate) && isfinite(up) && isfinite(grad)) {
                double f64 = 0.0, s64 = 0.0;
                wide_swiglu<Outputs>(static_cast<double>(gate), static_cast<double>(up),
                                     static_cast<double>(grad), f64, s64);
                first = static_cast<float>(f64);
                second = static_cast<float>(s64);
                return;
            }
        }
        // Always evaluate expf(-|g|) in (0, 1] -> never overflows for any finite g!
        const float e = expf(-fabsf(gate));
        const float inv = __frcp_rn(1.0f + e);
        const float sig = (gate < 0.0f) ? (e * inv) : inv;
        const float silu = gate * sig;
        if constexpr (Outputs == OUT_ACT) {
            first = silu * up;
        }
        if constexpr (Outputs & OUT_GATE) {
            const float one_minus_sig = (gate < 0.0f) ? inv : (e * inv);
            const float dsilu = sig * (1.0f + gate * one_minus_sig);
            first = need_scaled_f32(grad, up, dsilu)
                        ? mul3_scaled_f(grad, up, dsilu)
                        : (grad * dsilu) * up;
        }
        if constexpr (Outputs & OUT_UP) {
            second = grad * silu;
        }
    }
}

template <int Outputs, typename T>
__device__ __forceinline__ void swiglu_scalar_at(
    const T* g, const T* u, const T* dy, T* a, T* b, int64_t idx_in, int64_t idx_out) {
    using Acc = acc_t<T>;
    Acc first = 0, second = 0;
    swiglu_eval<T, Outputs>(
        to_acc<T>(g[idx_in]),
        (Outputs != OUT_UP) ? to_acc<T>(u[idx_in]) : static_cast<Acc>(0),
        (Outputs != OUT_ACT) ? to_acc<T>(dy[idx_out]) : static_cast<Acc>(0),
        first, second);
    if constexpr (Outputs == OUT_ACT) {
        a[idx_out] = from_acc<T>(first);
    } else {
        if constexpr (Outputs & OUT_GATE) a[idx_in] = from_acc<T>(first);
        if constexpr (Outputs & OUT_UP) b[idx_in] = from_acc<T>(second);
    }
}

// ============================================================================
// Split contiguous SwiGLU kernel (128-bit vectorized + tail + scalar fallback)
// ============================================================================
template <typename T, int Outputs, bool Vectorized>
__global__ void swiglu_split_kernel(
    const T* __restrict__ g,
    const T* __restrict__ u,
    const T* __restrict__ dy,
    T* __restrict__ a,
    T* __restrict__ b,
    int64_t n) {
    constexpr int width = (Vectorized && sizeof(T) <= 4) ? (16 / sizeof(T)) : 1;
    const int64_t offset = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * width;
    if (offset >= n) return;

    if constexpr (Vectorized && sizeof(T) <= 4) {
        if (offset + width <= n) {
            float gates[width], ups[width], grads[width], first[width], second[width];
            if constexpr (sizeof(T) == 2) {
                Pack8<T> p;
                p.v = ld_b128(g + offset);
                unpack8_to_float<T>(p, gates);
                if constexpr (Outputs != OUT_UP) {
                    p.v = ld_b128(u + offset);
                    unpack8_to_float<T>(p, ups);
                }
                if constexpr (Outputs != OUT_ACT) {
                    p.v = ld_b128(dy + offset);
                    unpack8_to_float<T>(p, grads);
                }
            } else {
                float4 gv = ld_f4(g + offset);
                gates[0] = gv.x; gates[1] = gv.y; gates[2] = gv.z; gates[3] = gv.w;
                if constexpr (Outputs != OUT_UP) {
                    float4 uv = ld_f4(u + offset);
                    ups[0] = uv.x; ups[1] = uv.y; ups[2] = uv.z; ups[3] = uv.w;
                }
                if constexpr (Outputs != OUT_ACT) {
                    float4 dv = ld_f4(dy + offset);
                    grads[0] = dv.x; grads[1] = dv.y; grads[2] = dv.z; grads[3] = dv.w;
                }
            }
#pragma unroll
            for (int i = 0; i < width; ++i) {
                swiglu_eval<T, Outputs>(
                    gates[i],
                    (Outputs != OUT_UP) ? ups[i] : 0.0f,
                    (Outputs != OUT_ACT) ? grads[i] : 0.0f,
                    first[i], second[i]);
            }
            if constexpr (sizeof(T) == 2) {
                if constexpr (Outputs != OUT_UP) st_b128(a + offset, pack8_from_float<T>(first).v);
                if constexpr (Outputs & OUT_UP) st_b128(b + offset, pack8_from_float<T>(second).v);
            } else {
                if constexpr (Outputs != OUT_UP) st_f4(a + offset, make_float4(first[0], first[1], first[2], first[3]));
                if constexpr (Outputs & OUT_UP) st_f4(b + offset, make_float4(second[0], second[1], second[2], second[3]));
            }
            return;
        }
        for (int64_t i = offset; i < n; ++i) {
            swiglu_scalar_at<Outputs>(g, u, dy, a, b, i, i);
        }
    } else {
        swiglu_scalar_at<Outputs>(g, u, dy, a, b, offset, offset);
    }
}

// ============================================================================
// Packed / row-strided SwiGLU kernel:
//   gate_up has shape [M, 2 * D] (row stride = 2*D, gate = row[:D], up = row[D:])
//   out / dy has shape [M, D]
//   Avoids .contiguous() copy on gate_up.chunk(2, dim=-1)!
// ============================================================================
template <typename T, int Outputs, bool Vectorized>
__global__ void swiglu_packed_kernel(
    const T* __restrict__ gate_up,
    const T* __restrict__ dy,
    T* __restrict__ out,
    T* __restrict__ d_gate_up,
    int64_t rows,
    int64_t D) {
    constexpr int width = (Vectorized && sizeof(T) <= 4) ? (16 / sizeof(T)) : 1;
    const int64_t total_elems = rows * D;
    const int64_t flat_idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * width;
    if (flat_idx >= total_elems) return;

    const int64_t row = flat_idx / D;
    const int64_t col = flat_idx - row * D;
    const int64_t in_g_off = row * (2 * D) + col;
    const int64_t in_u_off = in_g_off + D;

    if constexpr (Vectorized && sizeof(T) <= 4) {
        // Guaranteed col + width <= D when Vectorized is selected (D % width == 0).
        float gates[width], ups[width], grads[width], first[width], second[width];
        if constexpr (sizeof(T) == 2) {
            Pack8<T> p;
            p.v = ld_b128(gate_up + in_g_off);
            unpack8_to_float<T>(p, gates);
            p.v = ld_b128(gate_up + in_u_off);
            unpack8_to_float<T>(p, ups);
            if constexpr (Outputs != OUT_ACT) {
                p.v = ld_b128(dy + flat_idx);
                unpack8_to_float<T>(p, grads);
            }
        } else {
            float4 gv = ld_f4(gate_up + in_g_off);
            gates[0] = gv.x; gates[1] = gv.y; gates[2] = gv.z; gates[3] = gv.w;
            float4 uv = ld_f4(gate_up + in_u_off);
            ups[0] = uv.x; ups[1] = uv.y; ups[2] = uv.z; ups[3] = uv.w;
            if constexpr (Outputs != OUT_ACT) {
                float4 dv = ld_f4(dy + flat_idx);
                grads[0] = dv.x; grads[1] = dv.y; grads[2] = dv.z; grads[3] = dv.w;
            }
        }
#pragma unroll
        for (int i = 0; i < width; ++i) {
            swiglu_eval<T, Outputs>(
                gates[i], ups[i],
                (Outputs != OUT_ACT) ? grads[i] : 0.0f,
                first[i], second[i]);
        }
        if constexpr (Outputs == OUT_ACT) {
            if constexpr (sizeof(T) == 2) {
                st_b128(out + flat_idx, pack8_from_float<T>(first).v);
            } else {
                st_f4(out + flat_idx, make_float4(first[0], first[1], first[2], first[3]));
            }
        } else {
            if constexpr (sizeof(T) == 2) {
                st_b128(d_gate_up + in_g_off, pack8_from_float<T>(first).v);
                st_b128(d_gate_up + in_u_off, pack8_from_float<T>(second).v);
            } else {
                st_f4(d_gate_up + in_g_off, make_float4(first[0], first[1], first[2], first[3]));
                st_f4(d_gate_up + in_u_off, make_float4(second[0], second[1], second[2], second[3]));
            }
        }
    } else {
        using Acc = acc_t<T>;
        Acc first = 0, second = 0;
        swiglu_eval<T, Outputs>(
            to_acc<T>(gate_up[in_g_off]),
            to_acc<T>(gate_up[in_u_off]),
            (Outputs != OUT_ACT) ? to_acc<T>(dy[flat_idx]) : static_cast<Acc>(0),
            first, second);
        if constexpr (Outputs == OUT_ACT) {
            out[flat_idx] = from_acc<T>(first);
        } else {
            d_gate_up[in_g_off] = from_acc<T>(first);
            d_gate_up[in_u_off] = from_acc<T>(second);
        }
    }
}

template <typename T, int Outputs>
void launch_split(const void* g_p, const void* u_p, const void* dy_p, void* a_p, void* b_p,
                  int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    constexpr int threads = 256;
    const auto* g = reinterpret_cast<const T*>(g_p);
    const auto* u = reinterpret_cast<const T*>(u_p);
    const auto* dy = reinterpret_cast<const T*>(dy_p);
    auto* a = reinterpret_cast<T*>(a_p);
    auto* b = reinterpret_cast<T*>(b_p);

    if constexpr (sizeof(T) <= 4) {
        constexpr int width = 16 / sizeof(T);
        const uintptr_t addr_mask =
            reinterpret_cast<uintptr_t>(g_p) |
            reinterpret_cast<uintptr_t>(u_p) |
            reinterpret_cast<uintptr_t>(dy_p) |
            reinterpret_cast<uintptr_t>(a_p) |
            reinterpret_cast<uintptr_t>(b_p);
        if (n >= width && (addr_mask & 15u) == 0u) {
            const int64_t blocks = (n + static_cast<int64_t>(width) * threads - 1) / (static_cast<int64_t>(width) * threads);
            swiglu_split_kernel<T, Outputs, true><<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
                g, u, dy, a, b, n);
            return;
        }
    }
    const int64_t blocks = (n + threads - 1) / threads;
    swiglu_split_kernel<T, Outputs, false><<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
        g, u, dy, a, b, n);
}

template <typename T, int Outputs>
void launch_packed(const void* gu_p, const void* dy_p, void* out_p, void* dgu_p,
                   int64_t rows, int64_t D, cudaStream_t stream) {
    const int64_t total = rows * D;
    if (total <= 0) return;
    constexpr int threads = 256;
    const auto* gu = reinterpret_cast<const T*>(gu_p);
    const auto* dy = reinterpret_cast<const T*>(dy_p);
    auto* out = reinterpret_cast<T*>(out_p);
    auto* dgu = reinterpret_cast<T*>(dgu_p);

    if constexpr (sizeof(T) <= 4) {
        constexpr int width = 16 / sizeof(T);
        const uintptr_t addr_mask =
            reinterpret_cast<uintptr_t>(gu_p) |
            reinterpret_cast<uintptr_t>(dy_p) |
            reinterpret_cast<uintptr_t>(out_p) |
            reinterpret_cast<uintptr_t>(dgu_p);
        if ((D % width == 0) && (addr_mask & 15u) == 0u) {
            const int64_t blocks = (total + static_cast<int64_t>(width) * threads - 1) / (static_cast<int64_t>(width) * threads);
            swiglu_packed_kernel<T, Outputs, true><<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
                gu, dy, out, dgu, rows, D);
            return;
        }
    }
    const int64_t blocks = (total + threads - 1) / threads;
    swiglu_packed_kernel<T, Outputs, false><<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
        gu, dy, out, dgu, rows, D);
}

template <int Outputs>
int dispatch_split(const void* g, const void* u, const void* dy, void* a, void* b,
                   int64_t n, int dtype, cudaStream_t stream) {
    switch (dtype) {
        case DTYPE_BF16: launch_split<__nv_bfloat16, Outputs>(g, u, dy, a, b, n, stream); return 0;
        case DTYPE_FP16: launch_split<__half, Outputs>(g, u, dy, a, b, n, stream); return 0;
        case DTYPE_FP32: launch_split<float, Outputs>(g, u, dy, a, b, n, stream); return 0;
        case DTYPE_FP64: launch_split<double, Outputs>(g, u, dy, a, b, n, stream); return 0;
        default: return static_cast<int>(cudaErrorInvalidValue);
    }
}

template <int Outputs>
int dispatch_packed(const void* gu, const void* dy, void* out, void* dgu,
                    int64_t rows, int64_t D, int dtype, cudaStream_t stream) {
    switch (dtype) {
        case DTYPE_BF16: launch_packed<__nv_bfloat16, Outputs>(gu, dy, out, dgu, rows, D, stream); return 0;
        case DTYPE_FP16: launch_packed<__half, Outputs>(gu, dy, out, dgu, rows, D, stream); return 0;
        case DTYPE_FP32: launch_packed<float, Outputs>(gu, dy, out, dgu, rows, D, stream); return 0;
        case DTYPE_FP64: launch_packed<double, Outputs>(gu, dy, out, dgu, rows, D, stream); return 0;
        default: return static_cast<int>(cudaErrorInvalidValue);
    }
}

}  // namespace

extern "C" int ppu_swiglu_fwd(
    const void* g, const void* u, void* y, int64_t n, int dtype, int device, void* stream_handle) {
    if (n <= 0) return 0;
    DeviceGuard guard(device);
    if (guard.init_err != cudaSuccess) return static_cast<int>(guard.init_err);
    int rc = dispatch_split<OUT_ACT>(g, u, nullptr, y, nullptr, n, dtype, reinterpret_cast<cudaStream_t>(stream_handle));
    if (rc != 0) return rc;
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ppu_swiglu_bwd(
    const void* g, const void* u, const void* dy, void* dg, void* du,
    int64_t n, int dtype, int device, void* stream_handle) {
    if (n <= 0 || (!dg && !du)) return 0;
    DeviceGuard guard(device);
    if (guard.init_err != cudaSuccess) return static_cast<int>(guard.init_err);
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    int rc = 0;
    if (!du) {
        rc = dispatch_split<OUT_GATE>(g, u, dy, dg, nullptr, n, dtype, stream);
    } else if (!dg) {
        rc = dispatch_split<OUT_UP>(g, u, dy, nullptr, du, n, dtype, stream);
    } else {
        rc = dispatch_split<OUT_GATE | OUT_UP>(g, u, dy, dg, du, n, dtype, stream);
    }
    if (rc != 0) return rc;
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ppu_swiglu_packed_fwd(
    const void* gate_up, void* y, int64_t rows, int64_t D, int dtype, int device, void* stream_handle) {
    if (rows <= 0 || D <= 0) return 0;
    DeviceGuard guard(device);
    if (guard.init_err != cudaSuccess) return static_cast<int>(guard.init_err);
    int rc = dispatch_packed<OUT_ACT>(gate_up, nullptr, y, nullptr, rows, D, dtype,
                                      reinterpret_cast<cudaStream_t>(stream_handle));
    if (rc != 0) return rc;
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ppu_swiglu_packed_bwd(
    const void* gate_up, const void* dy, void* d_gate_up, int64_t rows, int64_t D,
    int dtype, int device, void* stream_handle) {
    if (rows <= 0 || D <= 0) return 0;
    DeviceGuard guard(device);
    if (guard.init_err != cudaSuccess) return static_cast<int>(guard.init_err);
    int rc = dispatch_packed<OUT_GATE | OUT_UP>(gate_up, dy, nullptr, d_gate_up, rows, D, dtype,
                                                reinterpret_cast<cudaStream_t>(stream_handle));
    if (rc != 0) return rc;
    return static_cast<int>(cudaGetLastError());
}
