#include "common.h"

#include <algorithm>

namespace {
using namespace ppu_train_ops;

template <typename T>
struct RopeTensor {
    const T* x;
    T* out;
    int64_t s_batch;
    int64_t s_token;
    int64_t s_head;
    int64_t s_dim;
    int heads;
};

struct PhaseStrides {
    int64_t s_batch;
    int64_t s_token;
    int64_t s_dim;
    int cos_half_only;  // 1 if cos/sin last dim is D/2, 0 if D
};

template <typename U, typename Acc, int Width, bool Vectorized>
__device__ __forceinline__ void load_vec(const U* ptr, int64_t stride, Acc dst[Width]) {
    if constexpr (Vectorized && std::is_same_v<U, float> && std::is_same_v<Acc, float> && Width == 4) {
        if (stride == 1 && (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
            float4 v = ld_f4(ptr);
            dst[0] = v.x;
            dst[1] = v.y;
            dst[2] = v.z;
            dst[3] = v.w;
            return;
        }
    } else if constexpr (Vectorized && sizeof(U) == 2 && std::is_same_v<Acc, float> && Width == 8) {
        if (stride == 1 && (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
            Pack8<U> p;
            p.v = ld_b128(ptr);
            unpack8_to_float<U>(p, dst);
            return;
        }
    }
#pragma unroll
    for (int i = 0; i < Width; ++i) {
        dst[i] = static_cast<Acc>(to_acc<U>(ptr[i * stride]));
    }
}

template <typename T, typename Acc, int Width, bool Vectorized>
__device__ __forceinline__ void store_vec(T* dst, const Acc src[Width]) {
    if constexpr (Vectorized && sizeof(T) == 2 && std::is_same_v<Acc, float> && Width == 8) {
        st_b128(dst, pack8_from_float<T>(src).v);
    } else if constexpr (Vectorized && std::is_same_v<T, float> && std::is_same_v<Acc, float> && Width == 4) {
        st_f4(dst, make_float4(src[0], src[1], src[2], src[3]));
    } else {
#pragma unroll
        for (int i = 0; i < Width; ++i) {
            dst[i] = from_acc<T>(static_cast<acc_t<T>>(src[i]));
        }
    }
}

// ============================================================================
// Half-split (rotate_half) 3D Vision RoPE kernel:
//   y[i]        = x[i] * cos[i]        - x[i + half] * sin[i]
//   y[i + half] = x[i + half] * cos[j] + x[i] * sin[j]
//   where j = cos_half_only ? i : (i + half).
// Backward (exact adjoint):
//   dx[i]        = dy[i] * cos[i] + dy[i + half] * sin[j]
//   dx[i + half] = dy[i + half] * cos[j] - dy[i] * sin[i]
// ============================================================================
template <typename T, typename C, typename S, bool Vectorized, bool Backward>
__global__ void rope_half_split_kernel(
    RopeTensor<T> q, RopeTensor<T> k,
    const C* cos_ptr, const S* sin_ptr,
    PhaseStrides cl, PhaseStrides sl,
    int batches, int seq, int64_t positions, int half_dim,
    int feat_groups, int head_chunk, int chunks) {
    using Acc = acc_t<T>;
    constexpr int width = (Vectorized && sizeof(T) <= 4) ? (16 / sizeof(T)) : 1;
    const int64_t total_work = positions * feat_groups * chunks;
    const int64_t stride_work = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int total_heads = q.heads + k.heads;
    const int full_dim = 2 * half_dim;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_work; idx += stride_work) {
        const int fg = static_cast<int>(idx % feat_groups);
        const int64_t tmp = idx / feat_groups;
        const int64_t pos = tmp % positions;
        const int chunk = static_cast<int>(tmp / positions);

        const int feature = fg * width;
        const int64_t batch = (batches == 1) ? 0 : (pos / seq);
        const int64_t token = (batches == 1) ? pos : (pos - batch * seq);

        const int64_t ci = batch * cl.s_batch + token * cl.s_token + feature * cl.s_dim;
        const int64_t si = batch * sl.s_batch + token * sl.s_token + feature * sl.s_dim;
        Acc fc0[width], fc1[width], fs0[width], fs1[width];
        load_vec<C, Acc, width, Vectorized>(cos_ptr + ci, cl.s_dim, fc0);
        load_vec<S, Acc, width, Vectorized>(sin_ptr + si, sl.s_dim, fs0);
        if (cl.cos_half_only) {
#pragma unroll
            for (int i = 0; i < width; ++i) {
                fc1[i] = fc0[i];
                fs1[i] = fs0[i];
            }
        } else {
            load_vec<C, Acc, width, Vectorized>(cos_ptr + ci + half_dim * cl.s_dim, cl.s_dim, fc1);
            load_vec<S, Acc, width, Vectorized>(sin_ptr + si + half_dim * sl.s_dim, sl.s_dim, fs1);
        }

        const int h_begin = chunk * head_chunk;
        const int h_end = min(h_begin + head_chunk, total_heads);

        // Process Q heads in this chunk
        const int q_end = min(h_end, q.heads);
        if (h_begin < q_end) {
            const int64_t base_in = batch * q.s_batch + token * q.s_token + feature * q.s_dim;
            const int64_t right_off = half_dim * q.s_dim;
            T* base_out = q.out + pos * q.heads * full_dim + feature;
            for (int h = h_begin; h < q_end; ++h) {
                const int64_t off = base_in + h * q.s_head;
                Acc a[width], b[width], o0[width], o1[width];
                load_vec<T, Acc, width, Vectorized>(q.x + off, q.s_dim, a);
                load_vec<T, Acc, width, Vectorized>(q.x + off + right_off, q.s_dim, b);
#pragma unroll
                for (int i = 0; i < width; ++i) {
                    if constexpr (Backward) {
                        o0[i] = a[i] * fc0[i] + b[i] * fs1[i];
                        o1[i] = b[i] * fc1[i] - a[i] * fs0[i];
                    } else {
                        o0[i] = a[i] * fc0[i] - b[i] * fs0[i];
                        o1[i] = b[i] * fc1[i] + a[i] * fs1[i];
                    }
                }
                T* out = base_out + static_cast<int64_t>(h) * full_dim;
                store_vec<T, Acc, width, Vectorized>(out, o0);
                store_vec<T, Acc, width, Vectorized>(out + half_dim, o1);
            }
        }

        // Process K heads in this chunk
        const int k_begin = max(h_begin, q.heads);
        if (k_begin < h_end) {
            const int64_t base_in = batch * k.s_batch + token * k.s_token + feature * k.s_dim;
            const int64_t right_off = half_dim * k.s_dim;
            T* base_out = k.out + pos * k.heads * full_dim + feature;
            for (int h = k_begin; h < h_end; ++h) {
                const int kh = h - q.heads;
                const int64_t off = base_in + kh * k.s_head;
                Acc a[width], b[width], o0[width], o1[width];
                load_vec<T, Acc, width, Vectorized>(k.x + off, k.s_dim, a);
                load_vec<T, Acc, width, Vectorized>(k.x + off + right_off, k.s_dim, b);
#pragma unroll
                for (int i = 0; i < width; ++i) {
                    if constexpr (Backward) {
                        o0[i] = a[i] * fc0[i] + b[i] * fs1[i];
                        o1[i] = b[i] * fc1[i] - a[i] * fs0[i];
                    } else {
                        o0[i] = a[i] * fc0[i] - b[i] * fs0[i];
                        o1[i] = b[i] * fc1[i] + a[i] * fs1[i];
                    }
                }
                T* out = base_out + static_cast<int64_t>(kh) * full_dim;
                store_vec<T, Acc, width, Vectorized>(out, o0);
                store_vec<T, Acc, width, Vectorized>(out + half_dim, o1);
            }
        }
    }
}

// ============================================================================
// Interleaved (complex-pair: Wan2.2 / DiT / Flux / WAM) 3D Vision RoPE kernel:
//   For pair p in [0, half_dim):
//     y[2p]   = x[2p]   * c0 - x[2p+1] * s0
//     y[2p+1] = x[2p+1] * c1 + x[2p]   * s1
//   where:
//     if cos_half_only: c0 = c1 = cos[p], s0 = s1 = sin[p]
//     else:             c0 = cos[2p], c1 = cos[2p+1], s0 = sin[2p], s1 = sin[2p+1]
// Backward (exact adjoint):
//     dx[2p]   = dy[2p]   * c0 + dy[2p+1] * s1
//     dx[2p+1] = dy[2p+1] * c1 - dy[2p]   * s0
// ============================================================================
template <typename T, typename C, typename S, bool Vectorized, bool Backward>
__global__ void rope_interleaved_kernel(
    RopeTensor<T> q, RopeTensor<T> k,
    const C* cos_ptr, const S* sin_ptr,
    PhaseStrides cl, PhaseStrides sl,
    int batches, int seq, int64_t positions, int half_dim,
    int pair_groups, int head_chunk, int chunks) {
    using Acc = acc_t<T>;
    // Vectorized loads `width` consecutive elements = `pairs_per_thread = width / 2` complex pairs.
    constexpr int width = (Vectorized && sizeof(T) <= 4) ? (16 / sizeof(T)) : 2;
    constexpr int pairs_per_thread = width / 2;
    const int64_t total_work = positions * pair_groups * chunks;
    const int64_t stride_work = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int total_heads = q.heads + k.heads;
    const int full_dim = 2 * half_dim;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_work; idx += stride_work) {
        const int pg = static_cast<int>(idx % pair_groups);
        const int64_t tmp = idx / pair_groups;
        const int64_t pos = tmp % positions;
        const int chunk = static_cast<int>(tmp / positions);

        const int pair_base = pg * pairs_per_thread;
        const int elem_base = pair_base * 2;
        const int64_t batch = (batches == 1) ? 0 : (pos / seq);
        const int64_t token = (batches == 1) ? pos : (pos - batch * seq);

        Acc fc[width], fs[width];
        if (cl.cos_half_only) {
            const int64_t ci = batch * cl.s_batch + token * cl.s_token + pair_base * cl.s_dim;
            const int64_t si = batch * sl.s_batch + token * sl.s_token + pair_base * sl.s_dim;
#pragma unroll
            for (int p = 0; p < pairs_per_thread; ++p) {
                const Acc c_val = static_cast<Acc>(to_acc<C>(cos_ptr[ci + p * cl.s_dim]));
                const Acc s_val = static_cast<Acc>(to_acc<S>(sin_ptr[si + p * sl.s_dim]));
                fc[2 * p] = c_val;
                fc[2 * p + 1] = c_val;
                fs[2 * p] = s_val;
                fs[2 * p + 1] = s_val;
            }
        } else {
            const int64_t ci = batch * cl.s_batch + token * cl.s_token + elem_base * cl.s_dim;
            const int64_t si = batch * sl.s_batch + token * sl.s_token + elem_base * sl.s_dim;
            load_vec<C, Acc, width, Vectorized>(cos_ptr + ci, cl.s_dim, fc);
            load_vec<S, Acc, width, Vectorized>(sin_ptr + si, sl.s_dim, fs);
        }

        const int h_begin = chunk * head_chunk;
        const int h_end = min(h_begin + head_chunk, total_heads);

        // Q heads
        const int q_end = min(h_end, q.heads);
        if (h_begin < q_end) {
            const int64_t base_in = batch * q.s_batch + token * q.s_token + elem_base * q.s_dim;
            T* base_out = q.out + pos * q.heads * full_dim + elem_base;
            for (int h = h_begin; h < q_end; ++h) {
                const int64_t off = base_in + h * q.s_head;
                Acc v[width], o[width];
                load_vec<T, Acc, width, Vectorized>(q.x + off, q.s_dim, v);
#pragma unroll
                for (int p = 0; p < pairs_per_thread; ++p) {
                    const Acc a = v[2 * p];
                    const Acc b = v[2 * p + 1];
                    const Acc c0 = fc[2 * p];
                    const Acc c1 = fc[2 * p + 1];
                    const Acc s0 = fs[2 * p];
                    const Acc s1 = fs[2 * p + 1];
                    if constexpr (Backward) {
                        o[2 * p] = a * c0 + b * s1;
                        o[2 * p + 1] = b * c1 - a * s0;
                    } else {
                        o[2 * p] = a * c0 - b * s0;
                        o[2 * p + 1] = b * c1 + a * s1;
                    }
                }
                T* out = base_out + static_cast<int64_t>(h) * full_dim;
                store_vec<T, Acc, width, Vectorized>(out, o);
            }
        }

        // K heads
        const int k_begin = max(h_begin, q.heads);
        if (k_begin < h_end) {
            const int64_t base_in = batch * k.s_batch + token * k.s_token + elem_base * k.s_dim;
            T* base_out = k.out + pos * k.heads * full_dim + elem_base;
            for (int h = k_begin; h < h_end; ++h) {
                const int kh = h - q.heads;
                const int64_t off = base_in + kh * k.s_head;
                Acc v[width], o[width];
                load_vec<T, Acc, width, Vectorized>(k.x + off, k.s_dim, v);
#pragma unroll
                for (int p = 0; p < pairs_per_thread; ++p) {
                    const Acc a = v[2 * p];
                    const Acc b = v[2 * p + 1];
                    const Acc c0 = fc[2 * p];
                    const Acc c1 = fc[2 * p + 1];
                    const Acc s0 = fs[2 * p];
                    const Acc s1 = fs[2 * p + 1];
                    if constexpr (Backward) {
                        o[2 * p] = a * c0 + b * s1;
                        o[2 * p + 1] = b * c1 - a * s0;
                    } else {
                        o[2 * p] = a * c0 - b * s0;
                        o[2 * p + 1] = b * c1 + a * s1;
                    }
                }
                T* out = base_out + static_cast<int64_t>(kh) * full_dim;
                store_vec<T, Acc, width, Vectorized>(out, o);
            }
        }
    }
}

template <typename T>
bool is_packable_rope(const RopeTensor<T>& in) {
    if constexpr (sizeof(T) > 4) return false;
    constexpr int width = 16 / sizeof(T);
    return !in.heads || (
        in.s_dim == 1 &&
        (in.s_batch % width == 0) &&
        (in.s_token % width == 0) &&
        (in.s_head % width == 0) &&
        is_aligned_16(in.x) &&
        is_aligned_16(in.out));
}

template <typename T, typename C, typename S, bool Vectorized>
void launch_rope_half(
    RopeTensor<T> q, RopeTensor<T> k, const C* c, const S* s,
    PhaseStrides cl, PhaseStrides sl,
    int batches, int seq, int half_dim, cudaStream_t stream, bool backward) {
    const int total_heads = q.heads + k.heads;
    const int64_t positions = static_cast<int64_t>(batches) * seq;
    if (!total_heads || !positions) return;

    constexpr int width = (Vectorized && sizeof(T) <= 4) ? (16 / sizeof(T)) : 1;
    const int feat_groups = half_dim / width;
    const int64_t base_threads = positions * feat_groups;
    constexpr int64_t target_threads = 65536;
    const int desired_chunks = static_cast<int>((target_threads + base_threads - 1) / base_threads);
    const int chunks = std::max(1, std::min(total_heads, desired_chunks));
    const int head_chunk = (total_heads + chunks - 1) / chunks;
    const int actual_chunks = (total_heads + head_chunk - 1) / head_chunk;
    const int64_t total_work = base_threads * actual_chunks;

    constexpr int threads = 128;
    const int blocks = static_cast<int>(std::min<int64_t>((total_work + threads - 1) / threads, 65535));
    if (backward) {
        rope_half_split_kernel<T, C, S, Vectorized, true><<<blocks, threads, 0, stream>>>(
            q, k, c, s, cl, sl, batches, seq, positions, half_dim, feat_groups, head_chunk, actual_chunks);
    } else {
        rope_half_split_kernel<T, C, S, Vectorized, false><<<blocks, threads, 0, stream>>>(
            q, k, c, s, cl, sl, batches, seq, positions, half_dim, feat_groups, head_chunk, actual_chunks);
    }
}

template <typename T, typename C, typename S, bool Vectorized>
void launch_rope_interleaved(
    RopeTensor<T> q, RopeTensor<T> k, const C* c, const S* s,
    PhaseStrides cl, PhaseStrides sl,
    int batches, int seq, int half_dim, cudaStream_t stream, bool backward) {
    const int total_heads = q.heads + k.heads;
    const int64_t positions = static_cast<int64_t>(batches) * seq;
    if (!total_heads || !positions) return;

    constexpr int width = (Vectorized && sizeof(T) <= 4) ? (16 / sizeof(T)) : 2;
    constexpr int pairs_per_thread = width / 2;
    const int pair_groups = half_dim / pairs_per_thread;
    const int64_t base_threads = positions * pair_groups;
    constexpr int64_t target_threads = 65536;
    const int desired_chunks = static_cast<int>((target_threads + base_threads - 1) / base_threads);
    const int chunks = std::max(1, std::min(total_heads, desired_chunks));
    const int head_chunk = (total_heads + chunks - 1) / chunks;
    const int actual_chunks = (total_heads + head_chunk - 1) / head_chunk;
    const int64_t total_work = base_threads * actual_chunks;

    constexpr int threads = 128;
    const int blocks = static_cast<int>(std::min<int64_t>((total_work + threads - 1) / threads, 65535));
    if (backward) {
        rope_interleaved_kernel<T, C, S, Vectorized, true><<<blocks, threads, 0, stream>>>(
            q, k, c, s, cl, sl, batches, seq, positions, half_dim, pair_groups, head_chunk, actual_chunks);
    } else {
        rope_interleaved_kernel<T, C, S, Vectorized, false><<<blocks, threads, 0, stream>>>(
            q, k, c, s, cl, sl, batches, seq, positions, half_dim, pair_groups, head_chunk, actual_chunks);
    }
}

template <typename Fn>
int dispatch_dtype(int code, Fn&& fn) {
    switch (code) {
        case DTYPE_BF16: fn(static_cast<__nv_bfloat16*>(nullptr)); return 0;
        case DTYPE_FP16: fn(static_cast<__half*>(nullptr)); return 0;
        case DTYPE_FP32: fn(static_cast<float*>(nullptr)); return 0;
        case DTYPE_FP64: fn(static_cast<double*>(nullptr)); return 0;
        default: return static_cast<int>(cudaErrorInvalidValue);
    }
}

}  // namespace

extern "C" int ppu_vision_rope_3d(
    const void* q_ptr, void* y_ptr, int64_t qb, int64_t qt, int64_t qh, int64_t qd, int q_heads,
    const void* k_ptr, void* z_ptr, int64_t kb, int64_t kt, int64_t kh, int64_t kd, int k_heads,
    const void* c_ptr, int64_t cb, int64_t ct, int64_t cd,
    const void* s_ptr, int64_t sb, int64_t st, int64_t sd,
    int batches, int seq, int half_dim, int cos_half_only,
    int x_dtype, int phase_dtype,
    int interleaved, int backward, int device, void* stream_handle) {
    if (batches <= 0 || seq <= 0 || half_dim <= 0 || (q_heads <= 0 && k_heads <= 0)) {
        return 0;
    }
    DeviceGuard guard(device);
    if (guard.init_err != cudaSuccess) return static_cast<int>(guard.init_err);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const PhaseStrides cl{cb, ct, cd, cos_half_only};
    const PhaseStrides sl{sb, st, sd, cos_half_only};

    int inner_status = 0;
    int status = dispatch_dtype(x_dtype, [&](auto* xt) {
        using T = std::remove_pointer_t<decltype(xt)>;
        const RopeTensor<T> qi{reinterpret_cast<const T*>(q_ptr), reinterpret_cast<T*>(y_ptr),
                               qb, qt, qh, qd, q_heads};
        const RopeTensor<T> ki{reinterpret_cast<const T*>(k_ptr), reinterpret_cast<T*>(z_ptr),
                               kb, kt, kh, kd, k_heads};
        inner_status = dispatch_dtype(phase_dtype, [&](auto* pt_tag) {
            using P = std::remove_pointer_t<decltype(pt_tag)>;
            if constexpr (std::is_same_v<T, double> || std::is_same_v<P, double>) {
                if (interleaved) {
                    launch_rope_interleaved<T, P, P, false>(
                        qi, ki, reinterpret_cast<const P*>(c_ptr), reinterpret_cast<const P*>(s_ptr),
                        cl, sl, batches, seq, half_dim, stream, backward != 0);
                } else {
                    launch_rope_half<T, P, P, false>(
                        qi, ki, reinterpret_cast<const P*>(c_ptr), reinterpret_cast<const P*>(s_ptr),
                        cl, sl, batches, seq, half_dim, stream, backward != 0);
                }
            } else {
                constexpr int width = 16 / sizeof(T);
                const bool pack_ok = is_packable_rope(qi) && is_packable_rope(ki);
                if (interleaved) {
                    const bool vec_ok = pack_ok && ((2 * half_dim) % width == 0);
                    if (vec_ok) {
                        launch_rope_interleaved<T, P, P, true>(
                            qi, ki, reinterpret_cast<const P*>(c_ptr), reinterpret_cast<const P*>(s_ptr),
                            cl, sl, batches, seq, half_dim, stream, backward != 0);
                    } else {
                        launch_rope_interleaved<T, P, P, false>(
                            qi, ki, reinterpret_cast<const P*>(c_ptr), reinterpret_cast<const P*>(s_ptr),
                            cl, sl, batches, seq, half_dim, stream, backward != 0);
                    }
                } else {
                    const bool vec_ok = pack_ok && (half_dim % width == 0);
                    if (vec_ok) {
                        launch_rope_half<T, P, P, true>(
                            qi, ki, reinterpret_cast<const P*>(c_ptr), reinterpret_cast<const P*>(s_ptr),
                            cl, sl, batches, seq, half_dim, stream, backward != 0);
                    } else {
                        launch_rope_half<T, P, P, false>(
                            qi, ki, reinterpret_cast<const P*>(c_ptr), reinterpret_cast<const P*>(s_ptr),
                            cl, sl, batches, seq, half_dim, stream, backward != 0);
                    }
                }
            }
        });
    });
    if (status != 0) return status;
    if (inner_status != 0) return inner_status;
    return static_cast<int>(cudaGetLastError());
}

extern "C" const char* ppu_train_ops_error_string(int err) {
    return cudaGetErrorString(static_cast<cudaError_t>(err));
}
