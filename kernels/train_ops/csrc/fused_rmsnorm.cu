#include "common.h"

#include <algorithm>

namespace {
using namespace ppu_train_ops;

// ============================================================================
// RMSNorm Forward:
//   Single-pass register-cached vectorized kernel for H <= 8192 (reads x ONCE!)
//   covering H in {1024, 1536, 2048, 3072, 3584, 4096, 5120, 7168, 8192}.
//   Generic 2-pass scalar kernel for arbitrary H (unaligned, H > 8192, or FP64).
// ============================================================================
template <typename T, typename W, int MAX_VEC_ITERS>
__global__ void rmsnorm_fwd_vec_cached_kernel(
    const T* __restrict__ x,
    const W* __restrict__ w,
    T* __restrict__ y,
    float* __restrict__ rstd,
    int64_t rows,
    int64_t H,
    float eps) {
    constexpr int width = 16 / sizeof(T);
    const int64_t row = blockIdx.x;
    if (row >= rows) return;

    const T* x_row = x + row * H;
    T* y_row = y + row * H;

    const int num_vecs = static_cast<int>(H / width);
    float x_reg[MAX_VEC_ITERS][width];
    float sum_sq = 0.0f;

    int iter = 0;
    for (int v = threadIdx.x; v < num_vecs; v += blockDim.x) {
        const int col = v * width;
        if constexpr (sizeof(T) == 2) {
            Pack8<T> p;
            p.v = ld_b128(x_row + col);
            unpack8_to_float<T>(p, x_reg[iter]);
        } else {
            float4 f = ld_f4(x_row + col);
            x_reg[iter][0] = f.x;
            x_reg[iter][1] = f.y;
            x_reg[iter][2] = f.z;
            x_reg[iter][3] = f.w;
        }
#pragma unroll
        for (int i = 0; i < width; ++i) {
            sum_sq += x_reg[iter][i] * x_reg[iter][i];
        }
        ++iter;
    }

    __shared__ float smem[32];
    const float total_sq = block_reduce_sum(sum_sq, smem);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(H) + eps);
    if (threadIdx.x == 0 && rstd != nullptr) {
        rstd[row] = inv_rms;
    }

    iter = 0;
    for (int v = threadIdx.x; v < num_vecs; v += blockDim.x) {
        const int col = v * width;
        float out_f[width];
        if (w != nullptr) {
            float w_f[width];
            if constexpr (sizeof(W) == 2 && width == 8) {
                Pack8<W> pw;
                pw.v = ld_b128(w + col);
                unpack8_to_float<W>(pw, w_f);
            } else if constexpr (std::is_same_v<W, float> && width == 4) {
                float4 fw = ld_f4(w + col);
                w_f[0] = fw.x; w_f[1] = fw.y; w_f[2] = fw.z; w_f[3] = fw.w;
            } else {
#pragma unroll
                for (int i = 0; i < width; ++i) {
                    w_f[i] = to_float<W>(w[col + i]);
                }
            }
#pragma unroll
            for (int i = 0; i < width; ++i) {
                out_f[i] = x_reg[iter][i] * inv_rms * w_f[i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < width; ++i) {
                out_f[i] = x_reg[iter][i] * inv_rms;
            }
        }
        if constexpr (sizeof(T) == 2) {
            st_b128(y_row + col, pack8_from_float<T>(out_f).v);
        } else {
            st_f4(y_row + col, make_float4(out_f[0], out_f[1], out_f[2], out_f[3]));
        }
        ++iter;
    }
}

template <typename T, typename W>
__global__ void rmsnorm_fwd_generic_kernel(
    const T* __restrict__ x,
    const W* __restrict__ w,
    T* __restrict__ y,
    acc_t<T>* __restrict__ rstd,
    int64_t rows,
    int64_t H,
    double eps) {
    using Acc = acc_t<T>;
    const int64_t row = blockIdx.x;
    if (row >= rows) return;

    const T* x_row = x + row * H;
    T* y_row = y + row * H;

    Acc sum_sq = 0;
    for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
        const Acc v = to_acc<T>(x_row[col]);
        sum_sq += v * v;
    }
    __shared__ Acc smem[32];
    const Acc total_sq = block_reduce_sum(sum_sq, smem);
    Acc inv_rms;
    if constexpr (std::is_same_v<Acc, double>) {
        inv_rms = rsqrt(total_sq / static_cast<double>(H) + eps);
    } else {
        inv_rms = rsqrtf(total_sq / static_cast<float>(H) + static_cast<float>(eps));
    }
    if (threadIdx.x == 0 && rstd != nullptr) {
        rstd[row] = inv_rms;
    }

    for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
        const Acc v = to_acc<T>(x_row[col]);
        const Acc wv = (w != nullptr) ? static_cast<Acc>(to_acc<W>(w[col])) : static_cast<Acc>(1);
        y_row[col] = from_acc<T>(v * inv_rms * wv);
    }
}

// ============================================================================
// RMSNorm Backward Stage 1:
//   Each block loops over rows m = blockIdx.x, blockIdx.x + gridDim.x, ...
//   Computes dx[m, :] directly and accumulates partial_dw[blockIdx.x, :] in
//   registers (fast vectorized path for H <= 8192) or directly into global
//   partial_dw (atomic-free!).
// ============================================================================
template <typename T, typename W, int MAX_VEC_ITERS, bool NeedDX, bool NeedDW>
__global__ void rmsnorm_bwd_vec_cached_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ x,
    const W* __restrict__ w,
    const float* __restrict__ rstd,
    T* __restrict__ dx,
    float* __restrict__ partial_dw,
    int64_t rows,
    int64_t H) {
    constexpr int width = 16 / sizeof(T);
    const int num_vecs = static_cast<int>(H / width);

    // Cache weight and register-resident dw accumulators across ALL rows assigned to this block!
    float w_reg[MAX_VEC_ITERS][width];
    float dw_acc[MAX_VEC_ITERS][width];
    int iter = 0;
    for (int v = threadIdx.x; v < num_vecs; v += blockDim.x) {
        const int col = v * width;
        if (w != nullptr) {
            if constexpr (sizeof(W) == 2 && width == 8) {
                Pack8<W> pw;
                pw.v = ld_b128(w + col);
                unpack8_to_float<W>(pw, w_reg[iter]);
            } else if constexpr (std::is_same_v<W, float> && width == 4) {
                float4 fw = ld_f4(w + col);
                w_reg[iter][0] = fw.x; w_reg[iter][1] = fw.y; w_reg[iter][2] = fw.z; w_reg[iter][3] = fw.w;
            } else {
#pragma unroll
                for (int i = 0; i < width; ++i) w_reg[iter][i] = to_float<W>(w[col + i]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < width; ++i) w_reg[iter][i] = 1.0f;
        }
        if constexpr (NeedDW) {
#pragma unroll
            for (int i = 0; i < width; ++i) dw_acc[iter][i] = 0.0f;
        }
        ++iter;
    }

    __shared__ float smem[32];
    const float inv_H = 1.0f / static_cast<float>(H);

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const T* x_row = x + row * H;
        const T* dy_row = dy + row * H;
        const float r = rstd[row];

        float x_hat_reg[MAX_VEC_ITERS][width];
        float dy_reg[MAX_VEC_ITERS][width];
        float dot_hat = 0.0f;

        iter = 0;
        for (int v = threadIdx.x; v < num_vecs; v += blockDim.x) {
            const int col = v * width;
            float xv[width];
            if constexpr (sizeof(T) == 2) {
                Pack8<T> px, pdy;
                px.v = ld_b128(x_row + col);
                pdy.v = ld_b128(dy_row + col);
                unpack8_to_float<T>(px, xv);
                unpack8_to_float<T>(pdy, dy_reg[iter]);
            } else {
                float4 fx = ld_f4(x_row + col);
                float4 fdy = ld_f4(dy_row + col);
                xv[0] = fx.x; xv[1] = fx.y; xv[2] = fx.z; xv[3] = fx.w;
                dy_reg[iter][0] = fdy.x; dy_reg[iter][1] = fdy.y; dy_reg[iter][2] = fdy.z; dy_reg[iter][3] = fdy.w;
            }
#pragma unroll
            for (int i = 0; i < width; ++i) {
                const float xh = xv[i] * r;
                x_hat_reg[iter][i] = xh;
                if constexpr (NeedDX) {
                    dot_hat += (dy_reg[iter][i] * w_reg[iter][i]) * xh;
                }
                if constexpr (NeedDW) {
                    dw_acc[iter][i] += dy_reg[iter][i] * xh;
                }
            }
            ++iter;
        }

        if constexpr (NeedDX) {
            const float mean_dot = block_reduce_sum(dot_hat, smem) * inv_H;
            T* dx_row = dx + row * H;
            iter = 0;
            for (int v = threadIdx.x; v < num_vecs; v += blockDim.x) {
                const int col = v * width;
                float out_f[width];
#pragma unroll
                for (int i = 0; i < width; ++i) {
                    out_f[i] = r * (dy_reg[iter][i] * w_reg[iter][i] - x_hat_reg[iter][i] * mean_dot);
                }
                if constexpr (sizeof(T) == 2) {
                    st_b128(dx_row + col, pack8_from_float<T>(out_f).v);
                } else {
                    st_f4(dx_row + col, make_float4(out_f[0], out_f[1], out_f[2], out_f[3]));
                }
                ++iter;
            }
        }
    }

    if constexpr (NeedDW) {
        float* part_row = partial_dw + static_cast<int64_t>(blockIdx.x) * H;
        iter = 0;
        for (int v = threadIdx.x; v < num_vecs; v += blockDim.x) {
            const int col = v * width;
            if constexpr (width == 8) {
                st_f4(part_row + col, make_float4(dw_acc[iter][0], dw_acc[iter][1], dw_acc[iter][2], dw_acc[iter][3]));
                st_f4(part_row + col + 4, make_float4(dw_acc[iter][4], dw_acc[iter][5], dw_acc[iter][6], dw_acc[iter][7]));
            } else {
                st_f4(part_row + col, make_float4(dw_acc[iter][0], dw_acc[iter][1], dw_acc[iter][2], dw_acc[iter][3]));
            }
            ++iter;
        }
    }
}

template <typename T, typename W, bool NeedDX, bool NeedDW>
__global__ void rmsnorm_bwd_generic_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ x,
    const W* __restrict__ w,
    const acc_t<T>* __restrict__ rstd,
    T* __restrict__ dx,
    acc_t<T>* __restrict__ partial_dw,
    int64_t rows,
    int64_t H) {
    using Acc = acc_t<T>;
    Acc* part_row = NeedDW ? (partial_dw + static_cast<int64_t>(blockIdx.x) * H) : nullptr;
    if constexpr (NeedDW) {
        for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
            part_row[col] = static_cast<Acc>(0);
        }
        __syncthreads();
    }

    __shared__ Acc smem[32];
    const Acc inv_H = static_cast<Acc>(1.0) / static_cast<Acc>(H);

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const T* x_row = x + row * H;
        const T* dy_row = dy + row * H;
        const Acc r = rstd[row];

        Acc dot_hat = 0;
        for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
            const Acc xv = to_acc<T>(x_row[col]);
            const Acc dyv = to_acc<T>(dy_row[col]);
            const Acc xh = xv * r;
            if constexpr (NeedDX) {
                const Acc wv = (w != nullptr) ? static_cast<Acc>(to_acc<W>(w[col])) : static_cast<Acc>(1);
                dot_hat += (dyv * wv) * xh;
            }
            if constexpr (NeedDW) {
                part_row[col] += dyv * xh;
            }
        }
        if constexpr (NeedDX) {
            const Acc mean_dot = block_reduce_sum(dot_hat, smem) * inv_H;
            T* dx_row = dx + row * H;
            for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
                const Acc xv = to_acc<T>(x_row[col]);
                const Acc dyv = to_acc<T>(dy_row[col]);
                const Acc wv = (w != nullptr) ? static_cast<Acc>(to_acc<W>(w[col])) : static_cast<Acc>(1);
                const Acc xh = xv * r;
                dx_row[col] = from_acc<T>(r * (dyv * wv - xh * mean_dot));
            }
        }
    }
}

// Stage 2: reduce partial_dw [num_parts, H] -> dweight [H]
template <typename W, typename Acc>
__global__ void reduce_partial_dw_kernel(
    const Acc* __restrict__ partial_dw,
    W* __restrict__ dweight,
    int num_parts,
    int64_t H) {
    const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= H) return;
    Acc acc = 0;
    for (int p = 0; p < num_parts; ++p) {
        acc += partial_dw[static_cast<int64_t>(p) * H + col];
    }
    dweight[col] = from_acc<W>(static_cast<acc_t<W>>(acc));
}

template <typename T, typename W>
void launch_rmsnorm_fwd(const void* x_p, const void* w_p, void* y_p, void* rstd_p,
                        int64_t rows, int64_t H, double eps, cudaStream_t stream) {
    if (rows <= 0 || H <= 0) return;
    const auto* x = reinterpret_cast<const T*>(x_p);
    const auto* w = reinterpret_cast<const W*>(w_p);
    auto* y = reinterpret_cast<T*>(y_p);

    if constexpr (sizeof(T) <= 4 && sizeof(W) <= 4) {
        constexpr int width = 16 / sizeof(T);
        const bool aligned = (H % width == 0) && is_aligned_16(x_p) && is_aligned_16(y_p) &&
                             (w_p == nullptr || is_aligned_16(w_p));
        if (aligned && H <= 8192) {
            auto* rstd = reinterpret_cast<float*>(rstd_p);
            const int num_vecs = static_cast<int>(H / width);
            const int threads = (num_vecs <= 128) ? 128 : ((num_vecs <= 256) ? 256 : 512);
            const int iters = (num_vecs + threads - 1) / threads;
            if (iters == 1) {
                rmsnorm_fwd_vec_cached_kernel<T, W, 1><<<static_cast<unsigned int>(rows), threads, 0, stream>>>(
                    x, w, y, rstd, rows, H, static_cast<float>(eps));
                return;
            } else if (iters <= 2) {
                rmsnorm_fwd_vec_cached_kernel<T, W, 2><<<static_cast<unsigned int>(rows), threads, 0, stream>>>(
                    x, w, y, rstd, rows, H, static_cast<float>(eps));
                return;
            } else if (iters <= 4) {
                rmsnorm_fwd_vec_cached_kernel<T, W, 4><<<static_cast<unsigned int>(rows), threads, 0, stream>>>(
                    x, w, y, rstd, rows, H, static_cast<float>(eps));
                return;
            }
        }
    }
    const int threads = (H <= 256) ? 128 : ((H <= 1024) ? 256 : 512);
    rmsnorm_fwd_generic_kernel<T, W><<<static_cast<unsigned int>(rows), threads, 0, stream>>>(
        x, w, y, reinterpret_cast<acc_t<T>*>(rstd_p), rows, H, eps);
}

template <typename T, typename W, bool NeedDX, bool NeedDW>
cudaError_t launch_rmsnorm_bwd_impl(
    const void* dy_p, const void* x_p, const void* w_p, const void* rstd_p,
    void* dx_p, void* dw_p, void* partial_dw_p,
    int64_t rows, int64_t H, int num_parts, cudaStream_t stream) {
    const auto* dy = reinterpret_cast<const T*>(dy_p);
    const auto* x = reinterpret_cast<const T*>(x_p);
    const auto* w = reinterpret_cast<const W*>(w_p);
    auto* dx = reinterpret_cast<T*>(dx_p);
    auto* dw = reinterpret_cast<W*>(dw_p);
    const int grid = std::max(1, std::min<int>(num_parts, static_cast<int>(rows)));

    bool launched_vec = false;
    if constexpr (sizeof(T) <= 4 && sizeof(W) <= 4) {
        constexpr int width = 16 / sizeof(T);
        const bool aligned = (H % width == 0) && is_aligned_16(dy_p) && is_aligned_16(x_p) &&
                             (w_p == nullptr || is_aligned_16(w_p)) &&
                             (!NeedDX || is_aligned_16(dx_p)) &&
                             (!NeedDW || is_aligned_16(partial_dw_p));
        if (aligned && H <= 8192) {
            const int num_vecs = static_cast<int>(H / width);
            const int threads = (num_vecs <= 128) ? 128 : ((num_vecs <= 256) ? 256 : 512);
            const int iters = (num_vecs + threads - 1) / threads;
            if (iters == 1) {
                rmsnorm_bwd_vec_cached_kernel<T, W, 1, NeedDX, NeedDW><<<grid, threads, 0, stream>>>(
                    dy, x, w, reinterpret_cast<const float*>(rstd_p), dx,
                    reinterpret_cast<float*>(partial_dw_p), rows, H);
                launched_vec = true;
            } else if (iters <= 2) {
                rmsnorm_bwd_vec_cached_kernel<T, W, 2, NeedDX, NeedDW><<<grid, threads, 0, stream>>>(
                    dy, x, w, reinterpret_cast<const float*>(rstd_p), dx,
                    reinterpret_cast<float*>(partial_dw_p), rows, H);
                launched_vec = true;
            } else if (iters <= 4) {
                rmsnorm_bwd_vec_cached_kernel<T, W, 4, NeedDX, NeedDW><<<grid, threads, 0, stream>>>(
                    dy, x, w, reinterpret_cast<const float*>(rstd_p), dx,
                    reinterpret_cast<float*>(partial_dw_p), rows, H);
                launched_vec = true;
            }
        }
    }
    if (!launched_vec) {
        const int threads = (H <= 256) ? 128 : ((H <= 1024) ? 256 : 512);
        rmsnorm_bwd_generic_kernel<T, W, NeedDX, NeedDW><<<grid, threads, 0, stream>>>(
            dy, x, w, reinterpret_cast<const acc_t<T>*>(rstd_p), dx,
            reinterpret_cast<acc_t<T>*>(partial_dw_p), rows, H);
    }

    cudaError_t stage1_err = cudaGetLastError();
    if (stage1_err != cudaSuccess) {
        return stage1_err;
    }

    if constexpr (NeedDW) {
        constexpr int rthreads = 256;
        const int rblocks = static_cast<int>((H + rthreads - 1) / rthreads);
        reduce_partial_dw_kernel<W, acc_t<T>><<<rblocks, rthreads, 0, stream>>>(
            reinterpret_cast<const acc_t<T>*>(partial_dw_p), dw, grid, H);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

template <typename T, typename W>
cudaError_t launch_rmsnorm_bwd(
    const void* dy, const void* x, const void* w, const void* rstd,
    void* dx, void* dw, void* partial_dw,
    int64_t rows, int64_t H, int num_parts, bool need_dx, bool need_dw, cudaStream_t stream) {
    if (rows <= 0 || H <= 0) return cudaSuccess;
    if (need_dx && need_dw) {
        return launch_rmsnorm_bwd_impl<T, W, true, true>(dy, x, w, rstd, dx, dw, partial_dw, rows, H, num_parts, stream);
    } else if (need_dx) {
        return launch_rmsnorm_bwd_impl<T, W, true, false>(dy, x, w, rstd, dx, dw, partial_dw, rows, H, num_parts, stream);
    } else if (need_dw) {
        return launch_rmsnorm_bwd_impl<T, W, false, true>(dy, x, w, rstd, dx, dw, partial_dw, rows, H, num_parts, stream);
    }
    return cudaSuccess;
}

template <typename Fn>
int dispatch_rmsnorm_types(int x_dtype, int w_dtype, Fn&& fn) {
    // Supported: w_dtype == x_dtype, OR w_dtype == DTYPE_FP32 with bf16/fp16 x_dtype.
    if (x_dtype == DTYPE_BF16 && w_dtype == DTYPE_BF16) {
        fn(static_cast<__nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr));
        return 0;
    }
    if (x_dtype == DTYPE_BF16 && w_dtype == DTYPE_FP32) {
        fn(static_cast<__nv_bfloat16*>(nullptr), static_cast<float*>(nullptr));
        return 0;
    }
    if (x_dtype == DTYPE_FP16 && w_dtype == DTYPE_FP16) {
        fn(static_cast<__half*>(nullptr), static_cast<__half*>(nullptr));
        return 0;
    }
    if (x_dtype == DTYPE_FP16 && w_dtype == DTYPE_FP32) {
        fn(static_cast<__half*>(nullptr), static_cast<float*>(nullptr));
        return 0;
    }
    if (x_dtype == DTYPE_FP32 && w_dtype == DTYPE_FP32) {
        fn(static_cast<float*>(nullptr), static_cast<float*>(nullptr));
        return 0;
    }
    if (x_dtype == DTYPE_FP64 && w_dtype == DTYPE_FP64) {
        fn(static_cast<double*>(nullptr), static_cast<double*>(nullptr));
        return 0;
    }
    return static_cast<int>(cudaErrorInvalidValue);
}

}  // namespace

extern "C" int ppu_rmsnorm_fwd(
    const void* x, const void* w, void* y, void* rstd,
    int64_t rows, int64_t H, double eps,
    int x_dtype, int w_dtype, int device, void* stream_handle) {
    if (rows <= 0 || H <= 0) return 0;
    DeviceGuard guard(device);
    if (guard.init_err != cudaSuccess) return static_cast<int>(guard.init_err);
    const int eff_w_dtype = (w == nullptr) ? x_dtype : w_dtype;
    int rc = dispatch_rmsnorm_types(x_dtype, eff_w_dtype, [&](auto* xt, auto* wt) {
        using T = std::remove_pointer_t<decltype(xt)>;
        using W = std::remove_pointer_t<decltype(wt)>;
        launch_rmsnorm_fwd<T, W>(x, w, y, rstd, rows, H, eps, reinterpret_cast<cudaStream_t>(stream_handle));
    });
    if (rc != 0) return rc;
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ppu_rmsnorm_bwd(
    const void* dy, const void* x, const void* w, const void* rstd,
    void* dx, void* dw, void* partial_dw,
    int64_t rows, int64_t H, int num_parts,
    int x_dtype, int w_dtype, int need_dx, int need_dw,
    int device, void* stream_handle) {
    if (rows <= 0 || H <= 0 || (!need_dx && !need_dw)) return 0;
    DeviceGuard guard(device);
    if (guard.init_err != cudaSuccess) return static_cast<int>(guard.init_err);
    const int eff_w_dtype = (w == nullptr) ? x_dtype : w_dtype;
    const bool eff_need_dw = (need_dw != 0) && (w != nullptr) && (dw != nullptr);
    cudaError_t launch_err = cudaSuccess;
    int rc = dispatch_rmsnorm_types(x_dtype, eff_w_dtype, [&](auto* xt, auto* wt) {
        using T = std::remove_pointer_t<decltype(xt)>;
        using W = std::remove_pointer_t<decltype(wt)>;
        launch_err = launch_rmsnorm_bwd<T, W>(
            dy, x, w, rstd, dx, dw, partial_dw, rows, H, num_parts,
            need_dx != 0, eff_need_dw, reinterpret_cast<cudaStream_t>(stream_handle));
    });
    if (rc != 0) return rc;
    return static_cast<int>(launch_err);
}
