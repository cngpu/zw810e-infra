#include "common.h"

#include <algorithm>

namespace {
using namespace ppu_train_ops;

// ============================================================================
// DiT / Wan2.2 / FastWAM / Zero-WAM Fused AdaLN + Modulate:
//   y = norm(x) * (1 + scale) + shift
// Supports:
//   - LayerNorm (use_rms = false, centered two-pass variance in registers!)
//   - RMSNorm   (use_rms = true)
//   - Per-batch conditioning: scale/shift shape [B, H] broadcast across S tokens
//   - Per-token conditioning: scale/shift shape [B, S, H] (per_token_cond = true)
//   - Optional affine weight [H]
// ============================================================================
template <typename T, typename C, int MAX_VEC_ITERS, bool UseRMS>
__global__ void adaln_fwd_vec_cached_kernel(
    const T* __restrict__ x,
    const C* __restrict__ scale,
    const C* __restrict__ shift,
    const C* __restrict__ weight,
    T* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int64_t B,
    int64_t S,
    int64_t H,
    int per_token_cond,
    float eps) {
    constexpr int width = 16 / sizeof(T);
    const int64_t row = blockIdx.x;
    const int64_t total_rows = B * S;
    if (row >= total_rows) return;

    const int64_t cond_row = per_token_cond ? row : (row / S);
    const T* x_row = x + row * H;
    T* y_row = y + row * H;
    const C* s_row = scale + cond_row * H;
    const C* b_row = shift + cond_row * H;

    const int num_vecs = static_cast<int>(H / width);
    float x_reg[MAX_VEC_ITERS][width];
    float sum = 0.0f;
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
            x_reg[iter][0] = f.x; x_reg[iter][1] = f.y; x_reg[iter][2] = f.z; x_reg[iter][3] = f.w;
        }
#pragma unroll
        for (int i = 0; i < width; ++i) {
            if constexpr (UseRMS) {
                sum_sq += x_reg[iter][i] * x_reg[iter][i];
            } else {
                sum += x_reg[iter][i];
            }
        }
        ++iter;
    }

    __shared__ float smem[32];
    const float inv_H = 1.0f / static_cast<float>(H);
    float mean = 0.0f;
    float rstd = 0.0f;

    if constexpr (UseRMS) {
        const float total_sq = block_reduce_sum(sum_sq, smem);
        rstd = rsqrtf(total_sq * inv_H + eps);
    } else {
        mean = block_reduce_sum(sum, smem) * inv_H;
        // Exact centered variance in registers (zero extra HBM read, no catastrophic cancellation!).
        float var_acc = 0.0f;
        iter = 0;
        for (int v = threadIdx.x; v < num_vecs; v += blockDim.x) {
#pragma unroll
            for (int i = 0; i < width; ++i) {
                const float d = x_reg[iter][i] - mean;
                var_acc += d * d;
            }
            ++iter;
        }
        const float total_var = block_reduce_sum(var_acc, smem);
        rstd = rsqrtf(total_var * inv_H + eps);
    }

    if (threadIdx.x == 0) {
        if (!UseRMS && mean_out != nullptr) mean_out[row] = mean;
        if (rstd_out != nullptr) rstd_out[row] = rstd;
    }

    iter = 0;
    for (int v = threadIdx.x; v < num_vecs; v += blockDim.x) {
        const int col = v * width;
        float sv[width], bv[width], out_f[width];
        if constexpr (sizeof(C) == 2 && width == 8) {
            Pack8<C> ps, pb;
            ps.v = ld_b128(s_row + col);
            pb.v = ld_b128(b_row + col);
            unpack8_to_float<C>(ps, sv);
            unpack8_to_float<C>(pb, bv);
        } else if constexpr (std::is_same_v<C, float> && width == 4) {
            float4 fs = ld_f4(s_row + col);
            float4 fb = ld_f4(b_row + col);
            sv[0] = fs.x; sv[1] = fs.y; sv[2] = fs.z; sv[3] = fs.w;
            bv[0] = fb.x; bv[1] = fb.y; bv[2] = fb.z; bv[3] = fb.w;
        } else {
#pragma unroll
            for (int i = 0; i < width; ++i) {
                sv[i] = to_float<C>(s_row[col + i]);
                bv[i] = to_float<C>(b_row[col + i]);
            }
        }

        if (weight != nullptr) {
            float wv[width];
            if constexpr (sizeof(C) == 2 && width == 8) {
                Pack8<C> pw;
                pw.v = ld_b128(weight + col);
                unpack8_to_float<C>(pw, wv);
            } else if constexpr (std::is_same_v<C, float> && width == 4) {
                float4 fw = ld_f4(weight + col);
                wv[0] = fw.x; wv[1] = fw.y; wv[2] = fw.z; wv[3] = fw.w;
            } else {
#pragma unroll
                for (int i = 0; i < width; ++i) wv[i] = to_float<C>(weight[col + i]);
            }
#pragma unroll
            for (int i = 0; i < width; ++i) {
                const float xh = UseRMS ? (x_reg[iter][i] * rstd) : ((x_reg[iter][i] - mean) * rstd);
                out_f[i] = (xh * wv[i]) * (1.0f + sv[i]) + bv[i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < width; ++i) {
                const float xh = UseRMS ? (x_reg[iter][i] * rstd) : ((x_reg[iter][i] - mean) * rstd);
                out_f[i] = xh * (1.0f + sv[i]) + bv[i];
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

template <typename T, typename C, bool UseRMS>
__global__ void adaln_fwd_generic_kernel(
    const T* __restrict__ x,
    const C* __restrict__ scale,
    const C* __restrict__ shift,
    const C* __restrict__ weight,
    T* __restrict__ y,
    acc_t<T>* __restrict__ mean_out,
    acc_t<T>* __restrict__ rstd_out,
    int64_t B,
    int64_t S,
    int64_t H,
    int per_token_cond,
    double eps) {
    using Acc = acc_t<T>;
    const int64_t row = blockIdx.x;
    const int64_t total_rows = B * S;
    if (row >= total_rows) return;

    const int64_t cond_row = per_token_cond ? row : (row / S);
    const T* x_row = x + row * H;
    T* y_row = y + row * H;
    const C* s_row = scale + cond_row * H;
    const C* b_row = shift + cond_row * H;

    __shared__ Acc smem[32];
    const Acc inv_H = static_cast<Acc>(1.0) / static_cast<Acc>(H);
    Acc mean = 0;
    Acc rstd = 0;

    if constexpr (UseRMS) {
        Acc sum_sq = 0;
        for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
            const Acc v = to_acc<T>(x_row[col]);
            sum_sq += v * v;
        }
        const Acc total_sq = block_reduce_sum(sum_sq, smem);
        if constexpr (std::is_same_v<Acc, double>) {
            rstd = rsqrt(total_sq * inv_H + eps);
        } else {
            rstd = rsqrtf(total_sq * inv_H + static_cast<float>(eps));
        }
    } else {
        Acc sum = 0;
        for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
            sum += to_acc<T>(x_row[col]);
        }
        mean = block_reduce_sum(sum, smem) * inv_H;
        Acc var_acc = 0;
        for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
            const Acc d = to_acc<T>(x_row[col]) - mean;
            var_acc += d * d;
        }
        const Acc total_var = block_reduce_sum(var_acc, smem);
        if constexpr (std::is_same_v<Acc, double>) {
            rstd = rsqrt(total_var * inv_H + eps);
        } else {
            rstd = rsqrtf(total_var * inv_H + static_cast<float>(eps));
        }
    }

    if (threadIdx.x == 0) {
        if (!UseRMS && mean_out != nullptr) mean_out[row] = mean;
        if (rstd_out != nullptr) rstd_out[row] = rstd;
    }

    for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
        const Acc xv = to_acc<T>(x_row[col]);
        const Acc xh = UseRMS ? (xv * rstd) : ((xv - mean) * rstd);
        const Acc wv = (weight != nullptr) ? static_cast<Acc>(to_acc<C>(weight[col])) : static_cast<Acc>(1);
        const Acc sv = static_cast<Acc>(to_acc<C>(s_row[col]));
        const Acc bv = static_cast<Acc>(to_acc<C>(b_row[col]));
        y_row[col] = from_acc<T>((xh * wv) * (static_cast<Acc>(1) + sv) + bv);
    }
}

// ============================================================================
// AdaLN Backward (Per-Batch conditioning: scale/shift [B, H], x [B, S, H])
//   1D flattened grid = B * s_parts (never uses grid.y so B > 65535 works!).
//   Block blk handles (b = blk / s_parts, part = blk % s_parts), looping over
//   tokens s = part, part + s_parts, ... and accumulating dscale/dshift/dweight
//   in registers across tokens.
// ============================================================================
template <typename T, typename C, int MAX_VEC_ITERS, bool UseRMS>
__global__ void adaln_bwd_batch_vec_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ x,
    const C* __restrict__ scale,
    const C* __restrict__ weight,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    T* __restrict__ dx,
    float* __restrict__ partial_dscale,  // [B * s_parts, H]
    float* __restrict__ partial_dshift,  // [B * s_parts, H]
    float* __restrict__ partial_dw,      // [B * s_parts, H] or nullptr
    int64_t B,
    int64_t S,
    int64_t H,
    int s_parts,
    int need_dx,
    int need_dscale,
    int need_dshift,
    int need_dw) {
    constexpr int width = 16 / sizeof(T);
    const int64_t total_blocks = B * s_parts;
    const int64_t part_idx = static_cast<int64_t>(blockIdx.x);
    if (part_idx >= total_blocks) return;
    const int64_t b = part_idx / s_parts;
    const int part = static_cast<int>(part_idx - b * s_parts);

    const int num_vecs = static_cast<int>(H / width);
    const C* s_row = scale + b * H;

    float s1_reg[MAX_VEC_ITERS][width];  // 1 + scale
    float w_reg[MAX_VEC_ITERS][width];
    float ds_acc[MAX_VEC_ITERS][width];
    float db_acc[MAX_VEC_ITERS][width];
    float dw_acc[MAX_VEC_ITERS][width];

    int iter = 0;
    for (int v = threadIdx.x; v < num_vecs; v += blockDim.x) {
        const int col = v * width;
        float sv[width];
        if constexpr (sizeof(C) == 2 && width == 8) {
            Pack8<C> ps;
            ps.v = ld_b128(s_row + col);
            unpack8_to_float<C>(ps, sv);
        } else if constexpr (std::is_same_v<C, float> && width == 4) {
            float4 fs = ld_f4(s_row + col);
            sv[0] = fs.x; sv[1] = fs.y; sv[2] = fs.z; sv[3] = fs.w;
        } else {
#pragma unroll
            for (int i = 0; i < width; ++i) sv[i] = to_float<C>(s_row[col + i]);
        }
        if (weight != nullptr) {
            if constexpr (sizeof(C) == 2 && width == 8) {
                Pack8<C> pw;
                pw.v = ld_b128(weight + col);
                unpack8_to_float<C>(pw, w_reg[iter]);
            } else if constexpr (std::is_same_v<C, float> && width == 4) {
                float4 fw = ld_f4(weight + col);
                w_reg[iter][0] = fw.x; w_reg[iter][1] = fw.y; w_reg[iter][2] = fw.z; w_reg[iter][3] = fw.w;
            } else {
#pragma unroll
                for (int i = 0; i < width; ++i) w_reg[iter][i] = to_float<C>(weight[col + i]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < width; ++i) w_reg[iter][i] = 1.0f;
        }
#pragma unroll
        for (int i = 0; i < width; ++i) {
            s1_reg[iter][i] = 1.0f + sv[i];
            ds_acc[iter][i] = 0.0f;
            db_acc[iter][i] = 0.0f;
            dw_acc[iter][i] = 0.0f;
        }
        ++iter;
    }

    __shared__ float smem0[32];
    __shared__ float smem1[32];
    const float inv_H = 1.0f / static_cast<float>(H);

    for (int64_t s = part; s < S; s += s_parts) {
        const int64_t row = b * S + s;
        const T* x_row = x + row * H;
        const T* dy_row = dy + row * H;
        const float mean = UseRMS ? 0.0f : mean_in[row];
        const float rstd = rstd_in[row];

        float xh_reg[MAX_VEC_ITERS][width];
        float ghat_reg[MAX_VEC_ITERS][width];
        float sum_g = 0.0f;
        float sum_g_xh = 0.0f;

        iter = 0;
        for (int v = threadIdx.x; v < num_vecs; v += blockDim.x) {
            const int col = v * width;
            float xv[width], dyv[width];
            if constexpr (sizeof(T) == 2) {
                Pack8<T> px, pdy;
                px.v = ld_b128(x_row + col);
                pdy.v = ld_b128(dy_row + col);
                unpack8_to_float<T>(px, xv);
                unpack8_to_float<T>(pdy, dyv);
            } else {
                float4 fx = ld_f4(x_row + col);
                float4 fdy = ld_f4(dy_row + col);
                xv[0] = fx.x; xv[1] = fx.y; xv[2] = fx.z; xv[3] = fx.w;
                dyv[0] = fdy.x; dyv[1] = fdy.y; dyv[2] = fdy.z; dyv[3] = fdy.w;
            }
#pragma unroll
            for (int i = 0; i < width; ++i) {
                const float xh = UseRMS ? (xv[i] * rstd) : ((xv[i] - mean) * rstd);
                const float dy_s1 = dyv[i] * s1_reg[iter][i];
                const float ghat = dy_s1 * w_reg[iter][i];
                xh_reg[iter][i] = xh;
                ghat_reg[iter][i] = ghat;
                if (need_dx) {
                    if constexpr (!UseRMS) sum_g += ghat;
                    sum_g_xh += ghat * xh;
                }
                if (need_dscale) ds_acc[iter][i] += dyv[i] * (xh * w_reg[iter][i]);
                if (need_dshift) db_acc[iter][i] += dyv[i];
                if (need_dw) dw_acc[iter][i] += dy_s1 * xh;
            }
            ++iter;
        }

        if (need_dx) {
            float mean_g = 0.0f;
            float mean_g_xh = 0.0f;
            if constexpr (UseRMS) {
                mean_g_xh = block_reduce_sum(sum_g_xh, smem0) * inv_H;
            } else {
                float tot_g = 0.0f, tot_g_xh = 0.0f;
                block_reduce_sum2(sum_g, sum_g_xh, tot_g, tot_g_xh, smem0, smem1);
                mean_g = tot_g * inv_H;
                mean_g_xh = tot_g_xh * inv_H;
            }
            T* dx_row = dx + row * H;
            iter = 0;
            for (int v = threadIdx.x; v < num_vecs; v += blockDim.x) {
                const int col = v * width;
                float out_f[width];
#pragma unroll
                for (int i = 0; i < width; ++i) {
                    if constexpr (UseRMS) {
                        out_f[i] = rstd * (ghat_reg[iter][i] - xh_reg[iter][i] * mean_g_xh);
                    } else {
                        out_f[i] = rstd * (ghat_reg[iter][i] - mean_g - xh_reg[iter][i] * mean_g_xh);
                    }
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

    iter = 0;
    for (int v = threadIdx.x; v < num_vecs; v += blockDim.x) {
        const int col = v * width;
        if (need_dscale) {
            float* dst = partial_dscale + part_idx * H + col;
            if constexpr (width == 8) {
                st_f4(dst, make_float4(ds_acc[iter][0], ds_acc[iter][1], ds_acc[iter][2], ds_acc[iter][3]));
                st_f4(dst + 4, make_float4(ds_acc[iter][4], ds_acc[iter][5], ds_acc[iter][6], ds_acc[iter][7]));
            } else {
                st_f4(dst, make_float4(ds_acc[iter][0], ds_acc[iter][1], ds_acc[iter][2], ds_acc[iter][3]));
            }
        }
        if (need_dshift) {
            float* dst = partial_dshift + part_idx * H + col;
            if constexpr (width == 8) {
                st_f4(dst, make_float4(db_acc[iter][0], db_acc[iter][1], db_acc[iter][2], db_acc[iter][3]));
                st_f4(dst + 4, make_float4(db_acc[iter][4], db_acc[iter][5], db_acc[iter][6], db_acc[iter][7]));
            } else {
                st_f4(dst, make_float4(db_acc[iter][0], db_acc[iter][1], db_acc[iter][2], db_acc[iter][3]));
            }
        }
        if (need_dw) {
            float* dst = partial_dw + part_idx * H + col;
            if constexpr (width == 8) {
                st_f4(dst, make_float4(dw_acc[iter][0], dw_acc[iter][1], dw_acc[iter][2], dw_acc[iter][3]));
                st_f4(dst + 4, make_float4(dw_acc[iter][4], dw_acc[iter][5], dw_acc[iter][6], dw_acc[iter][7]));
            } else {
                st_f4(dst, make_float4(dw_acc[iter][0], dw_acc[iter][1], dw_acc[iter][2], dw_acc[iter][3]));
            }
        }
        ++iter;
    }
}

// Generic AdaLN backward (handles per_token_cond=0 OR 1, unaligned H, H > 8192, and FP64).
template <typename T, typename C, bool UseRMS>
__global__ void adaln_bwd_generic_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ x,
    const C* __restrict__ scale,
    const C* __restrict__ weight,
    const acc_t<T>* __restrict__ mean_in,
    const acc_t<T>* __restrict__ rstd_in,
    T* __restrict__ dx,
    C* __restrict__ dscale_direct,       // used when per_token_cond == 1
    C* __restrict__ dshift_direct,       // used when per_token_cond == 1
    acc_t<T>* __restrict__ partial_dscale,  // [B * s_parts, H] when per_token_cond == 0
    acc_t<T>* __restrict__ partial_dshift,  // [B * s_parts, H] when per_token_cond == 0
    acc_t<T>* __restrict__ partial_dw,      // [B * s_parts, H] if need_dw
    int64_t B,
    int64_t S,
    int64_t H,
    int s_parts,
    int per_token_cond,
    int need_dx,
    int need_dscale,
    int need_dshift,
    int need_dw) {
    using Acc = acc_t<T>;
    const int64_t total_blocks = B * s_parts;
    const int64_t part_idx = static_cast<int64_t>(blockIdx.x);
    if (part_idx >= total_blocks) return;
    const int64_t b = part_idx / s_parts;
    const int part = static_cast<int>(part_idx - b * s_parts);

    Acc* p_ds = (!per_token_cond && need_dscale) ? (partial_dscale + part_idx * H) : nullptr;
    Acc* p_db = (!per_token_cond && need_dshift) ? (partial_dshift + part_idx * H) : nullptr;
    Acc* p_dw = need_dw ? (partial_dw + part_idx * H) : nullptr;

    if (p_ds || p_db || p_dw) {
        for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
            if (p_ds) p_ds[col] = 0;
            if (p_db) p_db[col] = 0;
            if (p_dw) p_dw[col] = 0;
        }
        __syncthreads();
    }

    __shared__ Acc smem0[32];
    __shared__ Acc smem1[32];
    const Acc inv_H = static_cast<Acc>(1.0) / static_cast<Acc>(H);

    for (int64_t s = part; s < S; s += s_parts) {
        const int64_t row = b * S + s;
        const int64_t cond_row = per_token_cond ? row : b;
        const T* x_row = x + row * H;
        const T* dy_row = dy + row * H;
        const C* s_row = scale + cond_row * H;
        const Acc mean = UseRMS ? static_cast<Acc>(0) : mean_in[row];
        const Acc rstd = rstd_in[row];

        Acc sum_g = 0;
        Acc sum_g_xh = 0;
        for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
            const Acc xv = to_acc<T>(x_row[col]);
            const Acc dyv = to_acc<T>(dy_row[col]);
            const Acc xh = UseRMS ? (xv * rstd) : ((xv - mean) * rstd);
            const Acc wv = (weight != nullptr) ? static_cast<Acc>(to_acc<C>(weight[col])) : static_cast<Acc>(1);
            const Acc s1 = static_cast<Acc>(1) + static_cast<Acc>(to_acc<C>(s_row[col]));
            const Acc dy_s1 = dyv * s1;
            const Acc ghat = dy_s1 * wv;

            if (need_dx) {
                if constexpr (!UseRMS) sum_g += ghat;
                sum_g_xh += ghat * xh;
            }
            if (per_token_cond) {
                if (need_dscale) dscale_direct[row * H + col] = from_acc<C>(static_cast<acc_t<C>>(dyv * (xh * wv)));
                if (need_dshift) dshift_direct[row * H + col] = from_acc<C>(static_cast<acc_t<C>>(dyv));
            } else {
                if (p_ds) p_ds[col] += dyv * (xh * wv);
                if (p_db) p_db[col] += dyv;
            }
            if (p_dw) p_dw[col] += dy_s1 * xh;
        }

        if (need_dx) {
            Acc mean_g = 0;
            Acc mean_g_xh = 0;
            if constexpr (UseRMS) {
                mean_g_xh = block_reduce_sum(sum_g_xh, smem0) * inv_H;
            } else {
                Acc tot_g = 0, tot_g_xh = 0;
                block_reduce_sum2(sum_g, sum_g_xh, tot_g, tot_g_xh, smem0, smem1);
                mean_g = tot_g * inv_H;
                mean_g_xh = tot_g_xh * inv_H;
            }
            T* dx_row = dx + row * H;
            for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
                const Acc xv = to_acc<T>(x_row[col]);
                const Acc dyv = to_acc<T>(dy_row[col]);
                const Acc xh = UseRMS ? (xv * rstd) : ((xv - mean) * rstd);
                const Acc wv = (weight != nullptr) ? static_cast<Acc>(to_acc<C>(weight[col])) : static_cast<Acc>(1);
                const Acc s1 = static_cast<Acc>(1) + static_cast<Acc>(to_acc<C>(s_row[col]));
                const Acc ghat = dyv * s1 * wv;
                if constexpr (UseRMS) {
                    dx_row[col] = from_acc<T>(rstd * (ghat - xh * mean_g_xh));
                } else {
                    dx_row[col] = from_acc<T>(rstd * (ghat - mean_g - xh * mean_g_xh));
                }
            }
        }
    }
}

// Fast per-token vectorized backward (writes dx, dscale, dshift in ONE pass!).
template <typename T, typename C, int MAX_VEC_ITERS, bool UseRMS>
__global__ void adaln_bwd_token_vec_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ x,
    const C* __restrict__ scale,
    const C* __restrict__ weight,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    T* __restrict__ dx,
    C* __restrict__ dscale,
    C* __restrict__ dshift,
    int64_t total_rows,
    int64_t H,
    int need_dx,
    int need_dscale,
    int need_dshift) {
    constexpr int width = 16 / sizeof(T);
    const int64_t row = blockIdx.x;
    if (row >= total_rows) return;

    const int num_vecs = static_cast<int>(H / width);
    const T* x_row = x + row * H;
    const T* dy_row = dy + row * H;
    const C* s_row = scale + row * H;
    const float mean = UseRMS ? 0.0f : mean_in[row];
    const float rstd = rstd_in[row];

    float xh_reg[MAX_VEC_ITERS][width];
    float ghat_reg[MAX_VEC_ITERS][width];
    float sum_g = 0.0f;
    float sum_g_xh = 0.0f;

    int iter = 0;
    for (int v = threadIdx.x; v < num_vecs; v += blockDim.x) {
        const int col = v * width;
        float xv[width], dyv[width], sv[width], wv[width], dsv[width];
        if constexpr (sizeof(T) == 2) {
            Pack8<T> px, pdy;
            px.v = ld_b128(x_row + col);
            pdy.v = ld_b128(dy_row + col);
            unpack8_to_float<T>(px, xv);
            unpack8_to_float<T>(pdy, dyv);
        } else {
            float4 fx = ld_f4(x_row + col);
            float4 fdy = ld_f4(dy_row + col);
            xv[0] = fx.x; xv[1] = fx.y; xv[2] = fx.z; xv[3] = fx.w;
            dyv[0] = fdy.x; dyv[1] = fdy.y; dyv[2] = fdy.z; dyv[3] = fdy.w;
        }
        if constexpr (sizeof(C) == 2 && width == 8) {
            Pack8<C> ps;
            ps.v = ld_b128(s_row + col);
            unpack8_to_float<C>(ps, sv);
        } else if constexpr (std::is_same_v<C, float> && width == 4) {
            float4 fs = ld_f4(s_row + col);
            sv[0] = fs.x; sv[1] = fs.y; sv[2] = fs.z; sv[3] = fs.w;
        } else {
#pragma unroll
            for (int i = 0; i < width; ++i) sv[i] = to_float<C>(s_row[col + i]);
        }
        if (weight != nullptr) {
#pragma unroll
            for (int i = 0; i < width; ++i) wv[i] = to_float<C>(weight[col + i]);
        } else {
#pragma unroll
            for (int i = 0; i < width; ++i) wv[i] = 1.0f;
        }
#pragma unroll
        for (int i = 0; i < width; ++i) {
            const float xh = UseRMS ? (xv[i] * rstd) : ((xv[i] - mean) * rstd);
            const float ghat = dyv[i] * (1.0f + sv[i]) * wv[i];
            xh_reg[iter][i] = xh;
            ghat_reg[iter][i] = ghat;
            if (need_dx) {
                if constexpr (!UseRMS) sum_g += ghat;
                sum_g_xh += ghat * xh;
            }
            dsv[i] = dyv[i] * (xh * wv[i]);
        }
        if (need_dscale) {
            C* ds_row = dscale + row * H + col;
            if constexpr (sizeof(C) == 2 && width == 8) {
                st_b128(ds_row, pack8_from_float<C>(dsv).v);
            } else if constexpr (std::is_same_v<C, float> && width == 4) {
                st_f4(ds_row, make_float4(dsv[0], dsv[1], dsv[2], dsv[3]));
            } else {
#pragma unroll
                for (int i = 0; i < width; ++i) ds_row[i] = from_float<C>(dsv[i]);
            }
        }
        if (need_dshift) {
            C* db_row = dshift + row * H + col;
            if constexpr (sizeof(C) == 2 && width == 8) {
                st_b128(db_row, pack8_from_float<C>(dyv).v);
            } else if constexpr (std::is_same_v<C, float> && width == 4) {
                st_f4(db_row, make_float4(dyv[0], dyv[1], dyv[2], dyv[3]));
            } else {
#pragma unroll
                for (int i = 0; i < width; ++i) db_row[i] = from_float<C>(dyv[i]);
            }
        }
        ++iter;
    }

    if (need_dx) {
        __shared__ float smem0[32];
        __shared__ float smem1[32];
        const float inv_H = 1.0f / static_cast<float>(H);
        float mean_g = 0.0f;
        float mean_g_xh = 0.0f;
        if constexpr (UseRMS) {
            mean_g_xh = block_reduce_sum(sum_g_xh, smem0) * inv_H;
        } else {
            float tot_g = 0.0f, tot_g_xh = 0.0f;
            block_reduce_sum2(sum_g, sum_g_xh, tot_g, tot_g_xh, smem0, smem1);
            mean_g = tot_g * inv_H;
            mean_g_xh = tot_g_xh * inv_H;
        }
        T* dx_row = dx + row * H;
        iter = 0;
        for (int v = threadIdx.x; v < num_vecs; v += blockDim.x) {
            const int col = v * width;
            float out_f[width];
#pragma unroll
            for (int i = 0; i < width; ++i) {
                if constexpr (UseRMS) {
                    out_f[i] = rstd * (ghat_reg[iter][i] - xh_reg[iter][i] * mean_g_xh);
                } else {
                    out_f[i] = rstd * (ghat_reg[iter][i] - mean_g - xh_reg[iter][i] * mean_g_xh);
                }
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

// Stage 2: reduce partial_dscale / partial_dshift [B, s_parts, H] -> [B, H]
// Flattened 1D grid = B * h_blocks so B > 65535 never hits CUDA grid.y limits.
template <typename C, typename Acc>
__global__ void reduce_batch_cond_kernel(
    const Acc* __restrict__ partial_ds,
    const Acc* __restrict__ partial_db,
    C* __restrict__ dscale,
    C* __restrict__ dshift,
    int64_t B,
    int s_parts,
    int64_t H,
    int64_t h_blocks,
    int need_ds,
    int need_db) {
    const int64_t blk = static_cast<int64_t>(blockIdx.x);
    const int64_t b = blk / h_blocks;
    const int64_t hb = blk - b * h_blocks;
    const int64_t col = hb * blockDim.x + threadIdx.x;
    if (b >= B || col >= H) return;

    if (need_ds) {
        Acc acc = 0;
        const Acc* base = partial_ds + b * s_parts * H + col;
        for (int p = 0; p < s_parts; ++p) acc += base[static_cast<int64_t>(p) * H];
        dscale[b * H + col] = from_acc<C>(static_cast<acc_t<C>>(acc));
    }
    if (need_db) {
        Acc acc = 0;
        const Acc* base = partial_db + b * s_parts * H + col;
        for (int p = 0; p < s_parts; ++p) acc += base[static_cast<int64_t>(p) * H];
        dshift[b * H + col] = from_acc<C>(static_cast<acc_t<C>>(acc));
    }
}

template <typename C, typename Acc>
__global__ void reduce_adaln_dw_kernel(
    const Acc* __restrict__ partial_dw,
    C* __restrict__ dweight,
    int total_parts,
    int64_t H) {
    const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= H) return;
    Acc acc = 0;
    for (int p = 0; p < total_parts; ++p) {
        acc += partial_dw[static_cast<int64_t>(p) * H + col];
    }
    dweight[col] = from_acc<C>(static_cast<acc_t<C>>(acc));
}

template <typename T, typename C, bool UseRMS>
void launch_adaln_fwd(
    const void* x_p, const void* s_p, const void* b_p, const void* w_p,
    void* y_p, void* mean_p, void* rstd_p,
    int64_t B, int64_t S, int64_t H, int per_token_cond, double eps, cudaStream_t stream) {
    const int64_t rows = B * S;
    if (rows <= 0 || H <= 0) return;
    const auto* x = reinterpret_cast<const T*>(x_p);
    const auto* s = reinterpret_cast<const C*>(s_p);
    const auto* b = reinterpret_cast<const C*>(b_p);
    const auto* w = reinterpret_cast<const C*>(w_p);
    auto* y = reinterpret_cast<T*>(y_p);

    if constexpr (sizeof(T) <= 4 && sizeof(C) <= 4) {
        constexpr int width = 16 / sizeof(T);
        const bool aligned = (H % width == 0) && is_aligned_16(x_p) && is_aligned_16(y_p) &&
                             is_aligned_16(s_p) && is_aligned_16(b_p) &&
                             (w_p == nullptr || is_aligned_16(w_p));
        if (aligned && H <= 8192) {
            const int num_vecs = static_cast<int>(H / width);
            const int threads = (num_vecs <= 128) ? 128 : ((num_vecs <= 256) ? 256 : 512);
            const int iters = (num_vecs + threads - 1) / threads;
            if (iters == 1) {
                adaln_fwd_vec_cached_kernel<T, C, 1, UseRMS><<<static_cast<unsigned int>(rows), threads, 0, stream>>>(
                    x, s, b, w, y, reinterpret_cast<float*>(mean_p), reinterpret_cast<float*>(rstd_p),
                    B, S, H, per_token_cond, static_cast<float>(eps));
                return;
            } else if (iters <= 2) {
                adaln_fwd_vec_cached_kernel<T, C, 2, UseRMS><<<static_cast<unsigned int>(rows), threads, 0, stream>>>(
                    x, s, b, w, y, reinterpret_cast<float*>(mean_p), reinterpret_cast<float*>(rstd_p),
                    B, S, H, per_token_cond, static_cast<float>(eps));
                return;
            } else if (iters <= 4) {
                adaln_fwd_vec_cached_kernel<T, C, 4, UseRMS><<<static_cast<unsigned int>(rows), threads, 0, stream>>>(
                    x, s, b, w, y, reinterpret_cast<float*>(mean_p), reinterpret_cast<float*>(rstd_p),
                    B, S, H, per_token_cond, static_cast<float>(eps));
                return;
            }
        }
    }
    const int threads = (H <= 256) ? 128 : ((H <= 1024) ? 256 : 512);
    adaln_fwd_generic_kernel<T, C, UseRMS><<<static_cast<unsigned int>(rows), threads, 0, stream>>>(
        x, s, b, w, y, reinterpret_cast<acc_t<T>*>(mean_p), reinterpret_cast<acc_t<T>*>(rstd_p),
        B, S, H, per_token_cond, eps);
}

template <typename T, typename C, bool UseRMS>
cudaError_t launch_adaln_bwd(
    const void* dy_p, const void* x_p, const void* s_p, const void* w_p,
    const void* mean_p, const void* rstd_p,
    void* dx_p, void* ds_p, void* db_p, void* dw_p,
    void* part_ds_p, void* part_db_p, void* part_dw_p,
    int64_t B, int64_t S, int64_t H, int s_parts,
    int per_token_cond, int need_dx, int need_ds, int need_db, int need_dw,
    cudaStream_t stream) {
    if (B <= 0 || S <= 0 || H <= 0) return cudaSuccess;
    const auto* dy = reinterpret_cast<const T*>(dy_p);
    const auto* x = reinterpret_cast<const T*>(x_p);
    const auto* s = reinterpret_cast<const C*>(s_p);
    const auto* w = reinterpret_cast<const C*>(w_p);
    auto* dx = reinterpret_cast<T*>(dx_p);
    auto* ds = reinterpret_cast<C*>(ds_p);
    auto* db = reinterpret_cast<C*>(db_p);
    auto* dw = reinterpret_cast<C*>(dw_p);
    const int eff_s_parts = std::max(1, std::min<int>(s_parts, static_cast<int>(S)));
    const int64_t total_grid_blocks = B * eff_s_parts;

    // Fast 1-pass per-token vectorized path (when no weight grad needed).
    if constexpr (sizeof(T) <= 4 && sizeof(C) <= 4) {
        constexpr int width = 16 / sizeof(T);
        const bool aligned = (H % width == 0) && is_aligned_16(dy_p) && is_aligned_16(x_p) &&
                             is_aligned_16(s_p) && (w_p == nullptr || is_aligned_16(w_p)) &&
                             (!need_dx || is_aligned_16(dx_p));
        if (per_token_cond && !need_dw && aligned && H <= 8192 &&
            (!need_ds || is_aligned_16(ds_p)) && (!need_db || is_aligned_16(db_p))) {
            const int num_vecs = static_cast<int>(H / width);
            const int threads = (num_vecs <= 128) ? 128 : ((num_vecs <= 256) ? 256 : 512);
            const int iters = (num_vecs + threads - 1) / threads;
            const int64_t rows = B * S;
            if (iters == 1) {
                adaln_bwd_token_vec_kernel<T, C, 1, UseRMS><<<static_cast<unsigned int>(rows), threads, 0, stream>>>(
                    dy, x, s, w, reinterpret_cast<const float*>(mean_p), reinterpret_cast<const float*>(rstd_p),
                    dx, ds, db, rows, H, need_dx, need_ds, need_db);
                return cudaGetLastError();
            } else if (iters <= 2) {
                adaln_bwd_token_vec_kernel<T, C, 2, UseRMS><<<static_cast<unsigned int>(rows), threads, 0, stream>>>(
                    dy, x, s, w, reinterpret_cast<const float*>(mean_p), reinterpret_cast<const float*>(rstd_p),
                    dx, ds, db, rows, H, need_dx, need_ds, need_db);
                return cudaGetLastError();
            } else if (iters <= 4) {
                adaln_bwd_token_vec_kernel<T, C, 4, UseRMS><<<static_cast<unsigned int>(rows), threads, 0, stream>>>(
                    dy, x, s, w, reinterpret_cast<const float*>(mean_p), reinterpret_cast<const float*>(rstd_p),
                    dx, ds, db, rows, H, need_dx, need_ds, need_db);
                return cudaGetLastError();
            }
        }

        // Fast per-batch register-accumulating vectorized path (flattened 1D grid).
        if (!per_token_cond && aligned && H <= 8192 &&
            (!need_ds || is_aligned_16(part_ds_p)) &&
            (!need_db || is_aligned_16(part_db_p)) &&
            (!need_dw || is_aligned_16(part_dw_p))) {
            const int num_vecs = static_cast<int>(H / width);
            const int threads = (num_vecs <= 128) ? 128 : ((num_vecs <= 256) ? 256 : 512);
            const int iters = (num_vecs + threads - 1) / threads;
            bool launched = false;
            if (iters == 1) {
                adaln_bwd_batch_vec_kernel<T, C, 1, UseRMS><<<static_cast<unsigned int>(total_grid_blocks), threads, 0, stream>>>(
                    dy, x, s, w, reinterpret_cast<const float*>(mean_p), reinterpret_cast<const float*>(rstd_p),
                    dx, reinterpret_cast<float*>(part_ds_p), reinterpret_cast<float*>(part_db_p),
                    reinterpret_cast<float*>(part_dw_p), B, S, H, eff_s_parts,
                    need_dx, need_ds, need_db, need_dw);
                launched = true;
            } else if (iters <= 2) {
                adaln_bwd_batch_vec_kernel<T, C, 2, UseRMS><<<static_cast<unsigned int>(total_grid_blocks), threads, 0, stream>>>(
                    dy, x, s, w, reinterpret_cast<const float*>(mean_p), reinterpret_cast<const float*>(rstd_p),
                    dx, reinterpret_cast<float*>(part_ds_p), reinterpret_cast<float*>(part_db_p),
                    reinterpret_cast<float*>(part_dw_p), B, S, H, eff_s_parts,
                    need_dx, need_ds, need_db, need_dw);
                launched = true;
            } else if (iters <= 4) {
                adaln_bwd_batch_vec_kernel<T, C, 4, UseRMS><<<static_cast<unsigned int>(total_grid_blocks), threads, 0, stream>>>(
                    dy, x, s, w, reinterpret_cast<const float*>(mean_p), reinterpret_cast<const float*>(rstd_p),
                    dx, reinterpret_cast<float*>(part_ds_p), reinterpret_cast<float*>(part_db_p),
                    reinterpret_cast<float*>(part_dw_p), B, S, H, eff_s_parts,
                    need_dx, need_ds, need_db, need_dw);
                launched = true;
            }
            if (launched) {
                cudaError_t err = cudaGetLastError();
                if (err != cudaSuccess) return err;
                if (need_ds || need_db) {
                    constexpr int rthreads = 256;
                    const int64_t h_blocks = (H + rthreads - 1) / rthreads;
                    reduce_batch_cond_kernel<C, float><<<static_cast<unsigned int>(B * h_blocks), rthreads, 0, stream>>>(
                        reinterpret_cast<const float*>(part_ds_p), reinterpret_cast<const float*>(part_db_p),
                        ds, db, B, eff_s_parts, H, h_blocks, need_ds, need_db);
                    err = cudaGetLastError();
                    if (err != cudaSuccess) return err;
                }
                if (need_dw) {
                    constexpr int rthreads = 256;
                    const int rblocks = static_cast<int>((H + rthreads - 1) / rthreads);
                    reduce_adaln_dw_kernel<C, float><<<rblocks, rthreads, 0, stream>>>(
                        reinterpret_cast<const float*>(part_dw_p), dw, static_cast<int>(total_grid_blocks), H);
                    err = cudaGetLastError();
                    if (err != cudaSuccess) return err;
                }
                return cudaSuccess;
            }
        }
    }

    // Generic path (FP64, unaligned H, H > 8192, or per-token with weight grad).
    const int threads = (H <= 256) ? 128 : ((H <= 1024) ? 256 : 512);
    adaln_bwd_generic_kernel<T, C, UseRMS><<<static_cast<unsigned int>(total_grid_blocks), threads, 0, stream>>>(
        dy, x, s, w, reinterpret_cast<const acc_t<T>*>(mean_p), reinterpret_cast<const acc_t<T>*>(rstd_p),
        dx, ds, db,
        reinterpret_cast<acc_t<T>*>(part_ds_p),
        reinterpret_cast<acc_t<T>*>(part_db_p),
        reinterpret_cast<acc_t<T>*>(part_dw_p),
        B, S, H, eff_s_parts, per_token_cond, need_dx, need_ds, need_db, need_dw);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (!per_token_cond && (need_ds || need_db)) {
        constexpr int rthreads = 256;
        const int64_t h_blocks = (H + rthreads - 1) / rthreads;
        reduce_batch_cond_kernel<C, acc_t<T>><<<static_cast<unsigned int>(B * h_blocks), rthreads, 0, stream>>>(
            reinterpret_cast<const acc_t<T>*>(part_ds_p), reinterpret_cast<const acc_t<T>*>(part_db_p),
            ds, db, B, eff_s_parts, H, h_blocks, need_ds, need_db);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    if (need_dw) {
        constexpr int rthreads = 256;
        const int rblocks = static_cast<int>((H + rthreads - 1) / rthreads);
        reduce_adaln_dw_kernel<C, acc_t<T>><<<rblocks, rthreads, 0, stream>>>(
            reinterpret_cast<const acc_t<T>*>(part_dw_p), dw, static_cast<int>(total_grid_blocks), H);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

template <typename Fn>
int dispatch_adaln_types(int x_dtype, int c_dtype, Fn&& fn) {
    if (x_dtype == DTYPE_BF16 && c_dtype == DTYPE_BF16) {
        fn(static_cast<__nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr));
        return 0;
    }
    if (x_dtype == DTYPE_BF16 && c_dtype == DTYPE_FP32) {
        fn(static_cast<__nv_bfloat16*>(nullptr), static_cast<float*>(nullptr));
        return 0;
    }
    if (x_dtype == DTYPE_FP16 && c_dtype == DTYPE_FP16) {
        fn(static_cast<__half*>(nullptr), static_cast<__half*>(nullptr));
        return 0;
    }
    if (x_dtype == DTYPE_FP16 && c_dtype == DTYPE_FP32) {
        fn(static_cast<__half*>(nullptr), static_cast<float*>(nullptr));
        return 0;
    }
    if (x_dtype == DTYPE_FP32 && c_dtype == DTYPE_FP32) {
        fn(static_cast<float*>(nullptr), static_cast<float*>(nullptr));
        return 0;
    }
    if (x_dtype == DTYPE_FP64 && c_dtype == DTYPE_FP64) {
        fn(static_cast<double*>(nullptr), static_cast<double*>(nullptr));
        return 0;
    }
    return static_cast<int>(cudaErrorInvalidValue);
}

}  // namespace

extern "C" int ppu_dit_adaln_modulate_fwd(
    const void* x, const void* scale, const void* shift, const void* weight,
    void* y, void* mean_out, void* rstd_out,
    int64_t B, int64_t S, int64_t H,
    int per_token_cond, int use_rms, double eps,
    int x_dtype, int c_dtype, int device, void* stream_handle) {
    if (B <= 0 || S <= 0 || H <= 0) return 0;
    DeviceGuard guard(device);
    if (guard.init_err != cudaSuccess) return static_cast<int>(guard.init_err);
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    int rc = dispatch_adaln_types(x_dtype, c_dtype, [&](auto* xt, auto* ct) {
        using T = std::remove_pointer_t<decltype(xt)>;
        using C = std::remove_pointer_t<decltype(ct)>;
        if (use_rms) {
            launch_adaln_fwd<T, C, true>(x, scale, shift, weight, y, mean_out, rstd_out,
                                         B, S, H, per_token_cond, eps, stream);
        } else {
            launch_adaln_fwd<T, C, false>(x, scale, shift, weight, y, mean_out, rstd_out,
                                          B, S, H, per_token_cond, eps, stream);
        }
    });
    if (rc != 0) return rc;
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ppu_dit_adaln_modulate_bwd(
    const void* dy, const void* x, const void* scale, const void* weight,
    const void* mean_in, const void* rstd_in,
    void* dx, void* dscale, void* dshift, void* dweight,
    void* part_ds, void* part_db, void* part_dw,
    int64_t B, int64_t S, int64_t H, int s_parts,
    int per_token_cond, int use_rms,
    int x_dtype, int c_dtype,
    int need_dx, int need_ds, int need_db, int need_dw,
    int device, void* stream_handle) {
    if (B <= 0 || S <= 0 || H <= 0 || (!need_dx && !need_ds && !need_db && !need_dw)) return 0;
    DeviceGuard guard(device);
    if (guard.init_err != cudaSuccess) return static_cast<int>(guard.init_err);
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const int eff_need_dw = (need_dw && weight != nullptr && dweight != nullptr) ? 1 : 0;
    cudaError_t launch_err = cudaSuccess;
    int rc = dispatch_adaln_types(x_dtype, c_dtype, [&](auto* xt, auto* ct) {
        using T = std::remove_pointer_t<decltype(xt)>;
        using C = std::remove_pointer_t<decltype(ct)>;
        if (use_rms) {
            launch_err = launch_adaln_bwd<T, C, true>(
                dy, x, scale, weight, mean_in, rstd_in, dx, dscale, dshift, dweight,
                part_ds, part_db, part_dw, B, S, H, s_parts, per_token_cond,
                need_dx, need_ds, need_db, eff_need_dw, stream);
        } else {
            launch_err = launch_adaln_bwd<T, C, false>(
                dy, x, scale, weight, mean_in, rstd_in, dx, dscale, dshift, dweight,
                part_ds, part_db, part_dw, B, S, H, s_parts, per_token_cond,
                need_dx, need_ds, need_db, eff_need_dw, stream);
        }
    });
    if (rc != 0) return rc;
    return static_cast<int>(launch_err);
}
