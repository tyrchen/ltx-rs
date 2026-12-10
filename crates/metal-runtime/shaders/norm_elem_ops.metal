#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Normalization, Fused AdaLN, Residual Gating, Activations, Casts, and SDE
// ============================================================================

/// Row-wise RMSNorm: `y[r, d] = x[r, d] * rsqrt(mean(x^2) + eps) * (has_weight ? w[d] : 1)`.
/// Grid: `(num_rows, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void rmsnorm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint& has_weight [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device const bfloat* x_row = x + (ulong)row * (ulong)dim;
    device bfloat* y_row = y + (ulong)row * (ulong)dim;

    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256) {
        float v = float(x_row[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    if (lane == 0) sg_sums[sgitg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (sgitg == 0) {
        float v = (lane < 8) ? sg_sums[lane] : 0.0f;
        total = simd_sum(v);
        if (lane == 0) sg_sums[0] = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (uint d = tid; d < dim; d += 256) {
        float v = float(x_row[d]) * inv_rms;
        if (has_weight != 0) v *= float(weight[d]);
        y_row[d] = bfloat(v);
    }
}

/// Fused RMSNorm + AdaLN modulation (used before every LTX-2.5 Self/Cross-Attn and FFN):
/// `y[r, d] = rmsnorm(x[r, d]) * (1.0 + scale[d]) + shift[d]`.
/// When `per_row_mod != 0`, `scale` and `shift` have shape `[num_rows, dim]`; otherwise `[dim]`.
/// Grid: `(num_rows, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void rmsnorm_adaln_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* scale [[buffer(1)]],
    device const bfloat* shift [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint& per_row_mod [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device const bfloat* x_row = x + (ulong)row * (ulong)dim;
    device bfloat* y_row = y + (ulong)row * (ulong)dim;
    ulong mod_base = (per_row_mod != 0) ? (ulong)row * (ulong)dim : 0ul;
    device const bfloat* sc = scale + mod_base;
    device const bfloat* sh = shift + mod_base;

    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256) {
        float v = float(x_row[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    if (lane == 0) sg_sums[sgitg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = (lane < 8) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0) sg_sums[0] = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (uint d = tid; d < dim; d += 256) {
        float norm_v = float(x_row[d]) * inv_rms;
        float out_v = fma(norm_v, 1.0f + float(sc[d]), float(sh[d]));
        y_row[d] = bfloat(out_v);
    }
}

/// Fused gated residual connection: `out[r, d] = x[r, d] + gate[d] * y[r, d]`.
/// Supports in-place (`out == x`).
kernel void residual_gate_add_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* y [[buffer(1)]],
    device const bfloat* gate [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant uint& per_row_gate [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint r = gid.y;
    if (d >= dim || r >= num_rows) return;
    ulong idx = (ulong)r * (ulong)dim + (ulong)d;
    ulong g_idx = (per_row_gate != 0) ? idx : (ulong)d;
    out[idx] = bfloat(fma(float(gate[g_idx]), float(y[idx]), float(x[idx])));
}

/// Approximate GELU (tanh approximation matching PyTorch `gelu-approximate`).
kernel void gelu_approx_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float v = float(x[gid]);
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    float inner = SQRT_2_OVER_PI * (v + 0.044715f * v * v * v);
    y[gid] = bfloat(0.5f * v * (1.0f + tanh(inner)));
}

/// SiLU activation: `y[i] = x[i] / (1 + exp(-x[i]))`.
kernel void silu_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float v = float(x[gid]);
    y[gid] = bfloat(v / (1.0f + exp(-v)));
}

/// Fused SwiGLU (`Gemma 4` FFN): `out[i] = silu(gate[i]) * up[i]`.
kernel void swiglu_bf16(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float g = float(gate[gid]);
    float s = g / (1.0f + exp(-g));
    out[gid] = bfloat(s * float(up[gid]));
}

kernel void cast_bf16_to_f32(
    device const bfloat* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    dst[gid] = float(src[gid]);
}

kernel void cast_f32_to_bf16(
    device const float* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    dst[gid] = bfloat(src[gid]);
}

/// FP32 Flow-Matching / Ancestral Euler SDE latent step:
/// `out[i] = sample[i] + dt * velocity[i] + noise_coeff * noise[i]`.
kernel void ancestral_euler_step_f32(
    device const float* sample [[buffer(0)]],
    device const float* velocity [[buffer(1)]],
    device const float* noise [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant float& dt [[buffer(5)]],
    constant float& noise_coeff [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float val = fma(dt, velocity[gid], sample[gid]);
    if (noise_coeff != 0.0f) {
        val = fma(noise_coeff, noise[gid], val);
    }
    out[gid] = val;
}
