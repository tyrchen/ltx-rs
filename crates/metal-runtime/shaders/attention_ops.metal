#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// LTX-2.5 Split-RoPE & Tiled FlashAttention (Self / Cross / GQA / Causal)
// Layout: Q[L_q, H_q, D], K[L_k, H_kv, D], V[L_k, H_kv, D], Out[L_q, H_q, D]
// ============================================================================

/// Applies LTX-2.5 Split-RoPE in-place to `x[L, H, D]` (BF16).
/// `cos_table` / `sin_table` have shape `[L, H * (D / 2)]` in FP32 (matching per-head split freqs).
/// For each head `h` and `k in [0..D/2)`:
///   `out[k]        = x[k] * cos - x[k + half] * sin`
///   `out[k + half] = x[k + half] * cos + x[k] * sin`
/// Grid: `(D/2, H, L)`.
kernel void apply_split_rope_bf16(
    device bfloat* x [[buffer(0)]],
    device const float* cos_table [[buffer(1)]],
    device const float* sin_table [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& num_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint k = gid.x;
    uint h = gid.y;
    uint l = gid.z;
    if (k >= half_d || h >= num_heads || l >= seq_len) return;

    ulong x_base = ((ulong)l * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
    ulong f_idx = ((ulong)l * (ulong)num_heads + (ulong)h) * (ulong)half_d + (ulong)k;

    float x0 = float(x[x_base + k]);
    float x1 = float(x[x_base + k + half_d]);
    float c = cos_table[f_idx];
    float s = sin_table[f_idx];

    x[x_base + k]          = bfloat(fma(x0, c, -x1 * s));
    x[x_base + k + half_d] = bfloat(fma(x1, c,  x0 * s));
}

/// Applies broadcast-across-heads Split-RoPE (Gemma 4 default & proportional RoPE) in-place
/// to `x[L, H, D]` (BF16). `cos_table` / `sin_table` have shape `[L, D/2]` (FP32).
/// Grid: `(D/2, H, L)`.
kernel void apply_shared_rope_bf16(
    device bfloat* x [[buffer(0)]],
    device const float* cos_table [[buffer(1)]],
    device const float* sin_table [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& num_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint k = gid.x;
    uint h = gid.y;
    uint l = gid.z;
    if (k >= half_d || h >= num_heads || l >= seq_len) return;

    ulong x_base = ((ulong)l * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
    ulong f_idx = (ulong)l * (ulong)half_d + (ulong)k;

    float x0 = float(x[x_base + k]);
    float x1 = float(x[x_base + k + half_d]);
    float c = cos_table[f_idx];
    float s = sin_table[f_idx];

    x[x_base + k]          = bfloat(fma(x0, c, -x1 * s));
    x[x_base + k + half_d] = bfloat(fma(x1, c,  x0 * s));
}

/// Portable Metal 3 Online-Softmax FlashAttention (`L_q != L_k`, GQA/MHA, optional causal mask
/// and optional sliding window). Supports `head_dim <= 512` (covers Gemma 4 `global_head_dim=512`
/// and `head_dim=256` as well as LTX-2.5 `128`/`64`).
/// Grid: `(H_q, L_q, 1)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void flash_sdpa_bf16_m3(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& l_q [[buffer(4)]],
    constant uint& l_k [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    constant uint& is_causal [[buffer(10)]],
    constant uint& sliding_window [[buffer(11)]],
    constant uint& first_valid_k [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    if (head >= num_heads || q_pos >= l_q) return;

    uint kv_head = head / (num_heads / num_kv_heads);
    uint k_limit = (is_causal != 0) ? min(l_k, q_pos + 1) : l_k;
    uint k_start = (is_causal != 0 && sliding_window > 0 && q_pos + 1 > sliding_window)
        ? (q_pos + 1 - sliding_window)
        : 0u;
    if (first_valid_k > k_start) {
        k_start = first_valid_k;
    }
    uint q_stride = num_heads * head_dim;
    uint kv_stride = num_kv_heads * head_dim;

    device const bfloat* q_ptr = q + (ulong)q_pos * (ulong)q_stride + (ulong)head * (ulong)head_dim;

    float q_reg[16];
    float acc[16];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = -INFINITY;
    float running_sum = 0.0f;

    if (k_start < k_limit) {
        for (uint k_pos = k_start; k_pos < k_limit; ++k_pos) {
            ulong kv_off = (ulong)k_pos * (ulong)kv_stride + (ulong)kv_head * (ulong)head_dim;
            device const bfloat* k_ptr = k + kv_off;
            float dot_val = 0.0f;
            for (uint j = 0; j < n_iters; ++j) {
                uint d = j * 32 + lane;
                if (d < head_dim) {
                    dot_val = fma(q_reg[j], float(k_ptr[d]), dot_val);
                }
            }
            float score = simd_sum(dot_val) * scale;
            float new_max = max(running_max, score);
            float alpha = (k_pos == k_start) ? 0.0f : exp(running_max - new_max);
            float w = exp(score - new_max);
            running_sum = fma(running_sum, alpha, w);
            running_max = new_max;

            device const bfloat* v_ptr = v + kv_off;
            for (uint j = 0; j < n_iters; ++j) {
                uint d = j * 32 + lane;
                if (d < head_dim) {
                    acc[j] = fma(acc[j], alpha, w * float(v_ptr[d]));
                }
            }
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device bfloat* out_ptr = out + (ulong)q_pos * (ulong)q_stride + (ulong)head * (ulong)head_dim;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) {
            out_ptr[d] = bfloat(acc[j] * inv_sum);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX Tiled FlashAttention-2 (`BQ=16, BK=32`, supports `head_dim == 64` or `128`):
/// Uses Apple M5 `mpp::tensor_ops::matmul2d` for both `S = Q @ K^T` and `O += P @ V`
/// with FP32 online softmax rescaling and < 24 KB threadgroup SRAM footprint.
/// Grid: `(H_q, ceil(L_q / 16), 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 simdgroups).
kernel void flash_sdpa_bf16_nax(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& l_q [[buffer(4)]],
    constant uint& l_k [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    constant uint& is_causal [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ = 16;
    constexpr uint BK = 32;
    constexpr uint BD = 32;

    uint head = tgid.x;
    uint q_start = tgid.y * BQ;
    if (head >= num_heads || q_start >= l_q) return;

    uint kv_head = head / (num_heads / num_kv_heads);
    uint q_stride = num_heads * head_dim;
    uint kv_stride = num_kv_heads * head_dim;
    uint tid = sgitg * 32 + lane;

    // Total threadgroup memory <= 23.5 KB (fits well within 32 KB Apple Silicon SRAM budget).
    threadgroup bfloat sQ[BQ * 128];
    threadgroup bfloat sKV[BK * 128];
    threadgroup float  sS[BQ * BK];
    threadgroup bfloat sP[BQ * BK];
    threadgroup float  sO[BQ * 128];
    threadgroup float  sMax[BQ];
    threadgroup float  sSum[BQ];

    // Load Q tile in [d_chunk][BQ][BD] layout once and initialize running softmax stats & sO.
    for (uint idx = tid; idx < BQ * head_dim; idx += 128) {
        uint chunk = idx / (BQ * BD);
        uint rem = idx % (BQ * BD);
        uint r = rem / BD;
        uint d = chunk * BD + (rem % BD);
        uint gq = q_start + r;
        sQ[idx] = (gq < l_q)
            ? q[(ulong)gq * (ulong)q_stride + (ulong)head * (ulong)head_dim + (ulong)d]
            : bfloat(0.0f);
        sO[idx] = 0.0f;
    }
    if (tid < BQ) {
        sMax[tid] = -INFINITY;
        sSum[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(
        int(BQ), int(BK), int(BD),
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<qk_desc, execution_simdgroups<4>> mm_qk;

    constexpr auto pv_desc = matmul2d_descriptor(
        int(BQ), int(BD), int(BK),
        false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<pv_desc, execution_simdgroups<4>> mm_pv;

    uint k_end = (is_causal != 0) ? min(l_k, q_start + BQ) : l_k;

    for (uint k_start = 0; k_start < k_end; k_start += BK) {
        // 1. Load K tile in [d_chunk][BK][BD] layout into sKV
        for (uint idx = tid; idx < BK * head_dim; idx += 128) {
            uint chunk = idx / (BK * BD);
            uint rem = idx % (BK * BD);
            uint r = rem / BD;
            uint d = chunk * BD + (rem % BD);
            uint gk = k_start + r;
            sKV[idx] = (gk < l_k)
                ? k[(ulong)gk * (ulong)kv_stride + (ulong)kv_head * (ulong)head_dim + (ulong)d]
                : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S[BQ, BK] = Q[BQ, D] @ K[BK, D]^T via NAX (tiling across D in BD=32 chunks)
        auto sT = mm_qk.get_destination_cooperative_tensor<
            tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>,
            tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>,
            float
        >();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) sT[i] = 0.0f;
        }
        for (uint d0 = 0; d0 < head_dim; d0 += BD) {
            uint chunk = d0 / BD;
            auto tQ = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
                sQ + chunk * (BQ * BD), dextents<int, 2>(BD, BQ)
            );
            auto tK = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
                sKV + chunk * (BK * BD), dextents<int, 2>(BD, BK)
            );
            mm_qk.run(tQ, tK, sT);
        }
        auto tS = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sS, dextents<int, 2>(BK, BQ));
        sT.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online Softmax per row (4 simdgroups, each handles 4 rows of BQ=16; lane 0..31 == BK=32!)
        for (uint r = sgitg; r < BQ; r += 4) {
            uint gq = q_start + r;
            uint gk = k_start + lane;
            bool valid = (gq < l_q) && (gk < l_k) && ((is_causal == 0) || (gk <= gq));
            float score = valid ? (sS[r * BK + lane] * scale) : -INFINITY;

            float row_max = simd_max(score);
            float prev_max = sMax[r];
            float new_max = max(prev_max, row_max);
            float alpha = (prev_max == -INFINITY) ? 0.0f : exp(prev_max - new_max);
            float p = valid ? exp(score - new_max) : 0.0f;
            float row_sum = simd_sum(p);

            sP[r * BK + lane] = bfloat(p);
            if (lane == 0) {
                sMax[r] = new_max;
                sSum[r] = fma(sSum[r], alpha, row_sum);
                // Store alpha temporarily in sS[r * BK] for O rescaling!
                sS[r * BK] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale running accumulator sO[BQ, head_dim] by alpha[r]
        for (uint idx = tid; idx < BQ * head_dim; idx += 128) {
            uint r = idx / head_dim;
            sO[idx] *= sS[r * BK];
        }

        // 5. Load V tile [BK, head_dim] into sKV in [d_chunk][BK][BD] layout
        for (uint idx = tid; idx < BK * head_dim; idx += 128) {
            uint chunk = idx / (BK * BD);
            uint rem = idx % (BK * BD);
            uint r = rem / BD;
            uint d = chunk * BD + (rem % BD);
            uint gk = k_start + r;
            sKV[idx] = (gk < l_k)
                ? v[(ulong)gk * (ulong)kv_stride + (ulong)kv_head * (ulong)head_dim + (ulong)d]
                : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. O_chunk += P[BQ, BK] @ V_chunk[BK, BD] via NAX
        auto tP = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sP, dextents<int, 2>(BK, BQ));
        for (uint d0 = 0; d0 < head_dim; d0 += BD) {
            uint chunk = d0 / BD;
            auto tV = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
                sKV + chunk * (BK * BD), dextents<int, 2>(BD, BK)
            );
            auto oT = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) oT[i] = 0.0f;
            }
            mm_pv.run(tP, tV, oT);

            // Reuse sS[BQ * BD] (same 16*32 floats!) as staging buffer for O delta!
            auto tOtmp = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sS, dextents<int, 2>(BD, BQ));
            oT.store(tOtmp);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < BQ * BD; idx += 128) {
                uint r = idx / BD;
                uint dd = idx % BD;
                sO[r * head_dim + d0 + dd] += sS[idx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Write final normalized Out[BQ, head_dim]
    for (uint idx = tid; idx < BQ * head_dim; idx += 128) {
        uint r = idx / head_dim;
        uint d = idx % head_dim;
        uint gq = q_start + r;
        if (gq < l_q) {
            float inv_sum = (sSum[r] > 0.0f) ? (1.0f / sSum[r]) : 0.0f;
            out[(ulong)gq * (ulong)q_stride + (ulong)head * (ulong)head_dim + (ulong)d] =
                bfloat(sO[idx] * inv_sum);
        }
    }
}
#endif
