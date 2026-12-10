#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// Block-wise Normalized Regular Hadamard Transform (ConvRot activation hook)
// Matches `comfy_kitchen/tensor/int8_utils.py::_build_hadamard`:
//   H_4 = [[ 1,  1,  1, -1],
//          [ 1,  1, -1,  1],
//          [ 1, -1,  1,  1],
//          [-1,  1,  1,  1]]
//   H_G = (H_4 \otimes ... \otimes H_4) / sqrt(G)  for G = 4^k (G = 256 -> 4 radix-4 stages)
// ============================================================================

/// Applies normalized block-wise Regular Hadamard transform (`H_4^{\otimes k} / sqrt(group_size)`)
/// along the K dimension of `x[M, K]` (BF16) -> `y[M, K]` (BF16). Safe for in-place (`x == y`).
/// Supports power-of-4 `group_size` in `{4, 16, 64, 256, 1024}` dividing `k_dim`.
/// Grid: `(k_dim / group_size, m_dim, 1)` threadgroups.
/// Threadgroup: `(min(group_size / 4, 256), 1, 1)` (or at least 1).
kernel void fwht_block_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant uint& m_dim [[buffer(2)]],
    constant uint& k_dim [[buffer(3)]],
    constant uint& group_size [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]]
) {
    uint blk = tgid.x;
    uint row = tgid.y;
    uint tg_size = tg_dims.x;
    uint num_blocks = k_dim / group_size;
    if (row >= m_dim || blk >= num_blocks) return;

    threadgroup float buf[1024];

    ulong base = (ulong)row * (ulong)k_dim + (ulong)blk * (ulong)group_size;
    for (uint i = tid; i < group_size; i += tg_size) {
        buf[i] = float(x[base + i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Check if group_size is an exact power of 4 (4, 16, 64, 256, 1024).
    bool is_pow4 = (group_size >= 4u) && ((group_size & (group_size - 1u)) == 0u) && ((group_size & 0x55555555u) != 0u);
    if (is_pow4) {
        uint quad_g = group_size >> 2;
        for (uint stride = 1; stride < group_size; stride <<= 2) {
            uint mask = stride - 1;
            for (uint p = tid; p < quad_g; p += tg_size) {
                uint b_idx = p / stride;
                uint off = p & mask;
                uint i0 = (b_idx * (stride << 2)) + off;
                uint i1 = i0 + stride;
                uint i2 = i1 + stride;
                uint i3 = i2 + stride;
                float a = buf[i0];
                float b = buf[i1];
                float c = buf[i2];
                float d = buf[i3];
                float s = (a + b) + (c + d);
                buf[i0] = s - 2.0f * d;
                buf[i1] = s - 2.0f * c;
                buf[i2] = s - 2.0f * b;
                buf[i3] = s - 2.0f * a;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint half_g = group_size >> 1;
        for (uint stride = 1; stride < group_size; stride <<= 1) {
            uint mask = stride - 1;
            for (uint p = tid; p < half_g; p += tg_size) {
                uint b_idx = p / stride;
                uint off = p & mask;
                uint i0 = (b_idx * (stride << 1)) + off;
                uint i1 = i0 + stride;
                float a = buf[i0];
                float b = buf[i1];
                buf[i0] = a + b;
                buf[i1] = a - b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float inv_sqrt = rsqrt(float(group_size));
    for (uint i = tid; i < group_size; i += tg_size) {
        y[base + i] = bfloat(buf[i] * inv_sqrt);
    }
}

// ============================================================================
// INT8 Rowwise / ConvRot GEMV & GEMM (Metal 3 portable + Metal 4 NAX)
// Y[M, N] = (X[M, K] @ W_int8[N, K]^T) * scale[N] + bias[N]
// ============================================================================

/// INT8 GEMV (`M == 1`): 4 simdgroups per threadgroup (4 output rows/tg).
/// Grid: `(ceil(N / 4), 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void int8_gemv(
    device const bfloat* x [[buffer(0)]],
    device const char* w [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= n_dim) return;

    device const char* w_row = w + (ulong)row * (ulong)k_dim;
    float acc = 0.0f;

    uint k4 = k_dim / 4;
    bool aligned = ((k_dim & 3u) == 0u) && (((ulong)x & 7ul) == 0ul) && (((ulong)w_row & 3ul) == 0ul);
    if (aligned) {
        for (uint i = lane; i < k4; i += 32) {
            uint base = i * 4;
            bfloat4 xb = *reinterpret_cast<device const bfloat4*>(x + base);
            char4 wb = *reinterpret_cast<device const char4*>(w_row + base);
            acc += dot(float4(xb), float4(wb));
        }
    } else {
        for (uint i = lane; i < k_dim; i += 32) {
            acc = fma(float(x[i]), float(w_row[i]), acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        float val = acc * scale[row];
        if (has_bias != 0) val += float(bias[row]);
        y[row] = bfloat(val);
    }
}

/// Portable Metal 3 tiled INT8 GEMM (`Y[M, N] = (X[M, K] @ W[N, K]^T) * scale[N] + bias[N]`).
/// Uses 32x32 threadgroup tiling with `simdgroup_float8x8` (4 simdgroups -> 4x 16x16 quadrants).
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void int8_gemm_m3(
    device const bfloat* x [[buffer(0)]],
    device const char* w [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    threadgroup float sA[BM * BK];
    threadgroup float sB[BK * BN]; // Transposed tile: sB[k * BN + n]

    uint sg_r = (sgitg >> 1) * 16;
    uint sg_c = (sgitg & 1) * 16;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc[i][j] = simdgroup_float8x8(0.0f);
        }
    }

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        // Load sA[BM, BK] and sB[BK, BN] (from W[BN, BK])
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + c;
            sA[idx] = (gr < m_dim && gk < k_dim)
                ? float(x[(ulong)gr * (ulong)k_dim + (ulong)gk])
                : 0.0f;

            uint gn = col0 + r; // reuse r as local N index, c as local K index
            sB[c * BN + r] = (gn < n_dim && gk < k_dim)
                ? float(w[(ulong)gn * (ulong)k_dim + (ulong)gk])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_r + 0) * BK + kk, BK);
            simdgroup_load(a1, sA + (sg_r + 8) * BK + kk, BK);
            simdgroup_load(b0, sB + kk * BN + (sg_c + 0), BN);
            simdgroup_load(b1, sB + kk * BN + (sg_c + 8), BN);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], sC + (sg_r + i * 8) * BN + (sg_c + j * 8), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < m_dim && gc < n_dim) {
            float val = sC[idx] * scale[gc];
            if (has_bias != 0) val += float(bias[gc]);
            y[(ulong)gr * (ulong)n_dim + (ulong)gc] = bfloat(val);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX INT8-weight GEMM (32x32x32 tile):
/// Streams 1-byte INT8 weights from DRAM, unpacks to `bfloat` in threadgroup SRAM,
/// executes `mpp::tensor_ops::matmul2d` on Apple M5 Neural Accelerators with FP32
/// accumulation, and fuses per-row `scale` + optional `bias` in the epilogue.
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void int8_gemm_nax_32(
    device const bfloat* x [[buffer(0)]],
    device const char* w [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    threadgroup bfloat sA[BM * BK];
    threadgroup bfloat sB[BN * BK];

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
    auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB, dextents<int, 2>(BK, BN));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    bool full_m = (row0 + BM <= m_dim);
    bool full_n = (col0 + BN <= n_dim);
    bool k_vec = ((k_dim & 3u) == 0u);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        bool full_k = (k0 + BK <= k_dim);
        if (full_k && k_vec) {
            for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gn = col0 + r;
                if (full_m || gr < m_dim) {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) =
                        *reinterpret_cast<device const bfloat4*>(x + (ulong)gr * (ulong)k_dim + (ulong)(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) = bfloat4(bfloat(0.0f));
                }
                if (full_n || gn < n_dim) {
                    char4 wb = *reinterpret_cast<device const char4*>(w + (ulong)gn * (ulong)k_dim + (ulong)(k0 + c));
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) =
                        bfloat4(bfloat(wb.x), bfloat(wb.y), bfloat(wb.z), bfloat(wb.w));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) = bfloat4(bfloat(0.0f));
                }
            }
        } else {
            for (uint idx = tid; idx < BM * BK; idx += 128) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gn = col0 + r;
                uint gk = k0 + c;
                sA[idx] = (gr < m_dim && gk < k_dim)
                    ? x[(ulong)gr * (ulong)k_dim + (ulong)gk]
                    : bfloat(0.0f);
                sB[idx] = (gn < n_dim && gk < k_dim)
                    ? bfloat(w[(ulong)gn * (ulong)k_dim + (ulong)gk])
                    : bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sC, dextents<int, 2>(BN, BM));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < m_dim && gc < n_dim) {
            float val = sC[idx] * scale[gc];
            if (has_bias != 0) val += float(bias[gc]);
            y[(ulong)gr * (ulong)n_dim + (ulong)gc] = bfloat(val);
        }
    }
}

/// High-throughput Metal 4 NAX INT8-weight GEMM (64x64x32 tile) for large DiT/Gemma prefill
/// matrices (`M >= 64, N >= 64`). Doubles arithmetic intensity per byte read from Unified Memory.
/// Grid: `(ceil(N / 64), ceil(M / 64), 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void int8_gemm_nax_64(
    device const bfloat* x [[buffer(0)]],
    device const char* w [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint BK = 32;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    threadgroup bfloat sA[BM * BK];
    threadgroup bfloat sB[BN * BK];

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
    auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB, dextents<int, 2>(BK, BN));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    bool full_m = (row0 + BM <= m_dim);
    bool full_n = (col0 + BN <= n_dim);
    bool k_vec = ((k_dim & 3u) == 0u);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        bool full_k = (k0 + BK <= k_dim);
        if (full_k && k_vec) {
            for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gn = col0 + r;
                if (full_m || gr < m_dim) {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) =
                        *reinterpret_cast<device const bfloat4*>(x + (ulong)gr * (ulong)k_dim + (ulong)(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) = bfloat4(bfloat(0.0f));
                }
                if (full_n || gn < n_dim) {
                    char4 wb = *reinterpret_cast<device const char4*>(w + (ulong)gn * (ulong)k_dim + (ulong)(k0 + c));
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) =
                        bfloat4(bfloat(wb.x), bfloat(wb.y), bfloat(wb.z), bfloat(wb.w));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) = bfloat4(bfloat(0.0f));
                }
            }
        } else {
            for (uint idx = tid; idx < BM * BK; idx += 128) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gn = col0 + r;
                uint gk = k0 + c;
                sA[idx] = (gr < m_dim && gk < k_dim)
                    ? x[(ulong)gr * (ulong)k_dim + (ulong)gk]
                    : bfloat(0.0f);
                sB[idx] = (gn < n_dim && gk < k_dim)
                    ? bfloat(w[(ulong)gn * (ulong)k_dim + (ulong)gk])
                    : bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sC, dextents<int, 2>(BN, BM));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < m_dim && gc < n_dim) {
            float val = sC[idx] * scale[gc];
            if (has_bias != 0) val += float(bias[gc]);
            y[(ulong)gr * (ulong)n_dim + (ulong)gc] = bfloat(val);
        }
    }
}
#endif

// ============================================================================
// Dense BF16 GEMV & GEMM (Metal 3 portable + Metal 4 NAX)
// ============================================================================

kernel void bf16_gemv(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& k_dim [[buffer(4)]],
    constant uint& n_dim [[buffer(5)]],
    constant uint& has_bias [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= n_dim) return;

    device const bfloat* w_row = w + (ulong)row * (ulong)k_dim;
    float acc = 0.0f;
    uint k4 = k_dim / 4;
    bool aligned = ((k_dim & 3u) == 0u) && ((((ulong)x | (ulong)w_row) & 7ul) == 0ul);
    if (aligned) {
        for (uint i = lane; i < k4; i += 32) {
            uint base = i * 4;
            bfloat4 xb = *reinterpret_cast<device const bfloat4*>(x + base);
            bfloat4 wb = *reinterpret_cast<device const bfloat4*>(w_row + base);
            acc += dot(float4(xb), float4(wb));
        }
    } else {
        for (uint i = lane; i < k_dim; i += 32) {
            acc = fma(float(x[i]), float(w_row[i]), acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        if (has_bias != 0) acc += float(bias[row]);
        y[row] = bfloat(acc);
    }
}

kernel void bf16_gemm_m3(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    threadgroup float sA[BM * BK];
    threadgroup float sB[BK * BN];

    uint sg_r = (sgitg >> 1) * 16;
    uint sg_c = (sgitg & 1) * 16;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc[i][j] = simdgroup_float8x8(0.0f);
        }
    }

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + c;
            sA[idx] = (gr < m_dim && gk < k_dim)
                ? float(x[(ulong)gr * (ulong)k_dim + (ulong)gk])
                : 0.0f;

            uint gn = col0 + r;
            sB[c * BN + r] = (gn < n_dim && gk < k_dim)
                ? float(w[(ulong)gn * (ulong)k_dim + (ulong)gk])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_r + 0) * BK + kk, BK);
            simdgroup_load(a1, sA + (sg_r + 8) * BK + kk, BK);
            simdgroup_load(b0, sB + kk * BN + (sg_c + 0), BN);
            simdgroup_load(b1, sB + kk * BN + (sg_c + 8), BN);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], sC + (sg_r + i * 8) * BN + (sg_c + j * 8), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < m_dim && gc < n_dim) {
            float val = sC[idx];
            if (has_bias != 0) val += float(bias[gc]);
            y[(ulong)gr * (ulong)n_dim + (ulong)gc] = bfloat(val);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
kernel void bf16_gemm_nax_32(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    threadgroup bfloat sA[BM * BK];
    threadgroup bfloat sB[BN * BK];

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
    auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB, dextents<int, 2>(BK, BN));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    bool full_m = (row0 + BM <= m_dim);
    bool full_n = (col0 + BN <= n_dim);
    bool k_vec = ((k_dim & 3u) == 0u);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        bool full_k = (k0 + BK <= k_dim);
        if (full_k && k_vec) {
            for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gn = col0 + r;
                if (full_m || gr < m_dim) {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) =
                        *reinterpret_cast<device const bfloat4*>(x + (ulong)gr * (ulong)k_dim + (ulong)(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) = bfloat4(bfloat(0.0f));
                }
                if (full_n || gn < n_dim) {
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) =
                        *reinterpret_cast<device const bfloat4*>(w + (ulong)gn * (ulong)k_dim + (ulong)(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) = bfloat4(bfloat(0.0f));
                }
            }
        } else {
            for (uint idx = tid; idx < BM * BK; idx += 128) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gn = col0 + r;
                uint gk = k0 + c;
                sA[idx] = (gr < m_dim && gk < k_dim)
                    ? x[(ulong)gr * (ulong)k_dim + (ulong)gk]
                    : bfloat(0.0f);
                sB[idx] = (gn < n_dim && gk < k_dim)
                    ? w[(ulong)gn * (ulong)k_dim + (ulong)gk]
                    : bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sC, dextents<int, 2>(BN, BM));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < m_dim && gc < n_dim) {
            float val = sC[idx];
            if (has_bias != 0) val += float(bias[gc]);
            y[(ulong)gr * (ulong)n_dim + (ulong)gc] = bfloat(val);
        }
    }
}

kernel void bf16_gemm_nax_64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint BK = 32;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    threadgroup bfloat sA[BM * BK];
    threadgroup bfloat sB[BN * BK];

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
    auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB, dextents<int, 2>(BK, BN));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    bool full_m = (row0 + BM <= m_dim);
    bool full_n = (col0 + BN <= n_dim);
    bool k_vec = ((k_dim & 3u) == 0u);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        bool full_k = (k0 + BK <= k_dim);
        if (full_k && k_vec) {
            for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gn = col0 + r;
                if (full_m || gr < m_dim) {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) =
                        *reinterpret_cast<device const bfloat4*>(x + (ulong)gr * (ulong)k_dim + (ulong)(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) = bfloat4(bfloat(0.0f));
                }
                if (full_n || gn < n_dim) {
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) =
                        *reinterpret_cast<device const bfloat4*>(w + (ulong)gn * (ulong)k_dim + (ulong)(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) = bfloat4(bfloat(0.0f));
                }
            }
        } else {
            for (uint idx = tid; idx < BM * BK; idx += 128) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gn = col0 + r;
                uint gk = k0 + c;
                sA[idx] = (gr < m_dim && gk < k_dim)
                    ? x[(ulong)gr * (ulong)k_dim + (ulong)gk]
                    : bfloat(0.0f);
                sB[idx] = (gn < n_dim && gk < k_dim)
                    ? w[(ulong)gn * (ulong)k_dim + (ulong)gk]
                    : bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sC, dextents<int, 2>(BN, BM));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < m_dim && gc < n_dim) {
            float val = sC[idx];
            if (has_bias != 0) val += float(bias[gc]);
            y[(ulong)gr * (ulong)n_dim + (ulong)gc] = bfloat(val);
        }
    }
}
#endif
