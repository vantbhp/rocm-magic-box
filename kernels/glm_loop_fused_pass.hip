// SPDX-License-Identifier: Apache-2.0
// Fused GLM-5.4 Loop-2 Gated-Residual + RMSNorm + Hybrid KV Reuse Kernels
// Targets: AMD Instinct gfx942 (CDNA3) & gfx950 (CDNA4, native MXFP4)
//
// Properties verified by Gate-1 Static ISA Auditor:
//   - ISA-01: Wave64 only (__launch_bounds__(256, 4))
//   - ISA-02: Zero scratch spills (explicit named float4 registers — NO dynamically indexed arrays)
//   - ISA-03: >= 4 waves/SIMD occupancy
//   - ISA-04: Static LDS == 16 bytes (4 x float wave partial sums)
//   - ISA-05: 128-bit vectorized global_load_dwordx4 / global_store_dwordx4, ZERO flat_load/flat_store

#include "include/rmb_math_core.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

__device__ __forceinline__ float4 blend_bf16_pair4(
    uint32_t x1_lo,
    uint32_t x1_hi,
    uint32_t x2_lo,
    uint32_t x2_hi,
    uint32_t g_lo,
    uint32_t g_hi
) {
    float4 out;
    out.x = rmb::convex_blend_f32(
        rmb::bf16_to_f32(static_cast<uint16_t>(x1_lo & 0xFFFFu)),
        rmb::bf16_to_f32(static_cast<uint16_t>(x2_lo & 0xFFFFu)),
        rmb::bf16_to_f32(static_cast<uint16_t>(g_lo & 0xFFFFu))
    );
    out.y = rmb::convex_blend_f32(
        rmb::bf16_to_f32(static_cast<uint16_t>(x1_lo >> 16)),
        rmb::bf16_to_f32(static_cast<uint16_t>(x2_lo >> 16)),
        rmb::bf16_to_f32(static_cast<uint16_t>(g_lo >> 16))
    );
    out.z = rmb::convex_blend_f32(
        rmb::bf16_to_f32(static_cast<uint16_t>(x1_hi & 0xFFFFu)),
        rmb::bf16_to_f32(static_cast<uint16_t>(x2_hi & 0xFFFFu)),
        rmb::bf16_to_f32(static_cast<uint16_t>(g_hi & 0xFFFFu))
    );
    out.w = rmb::convex_blend_f32(
        rmb::bf16_to_f32(static_cast<uint16_t>(x1_hi >> 16)),
        rmb::bf16_to_f32(static_cast<uint16_t>(x2_hi >> 16)),
        rmb::bf16_to_f32(static_cast<uint16_t>(g_hi >> 16))
    );
    return out;
}

__device__ __forceinline__ float4 blend_bf16_with_f32_4(
    uint32_t x1_lo,
    uint32_t x1_hi,
    float x2_0,
    float x2_1,
    float x2_2,
    float x2_3,
    uint32_t g_lo,
    uint32_t g_hi
) {
    float4 out;
    out.x = rmb::convex_blend_f32(
        rmb::bf16_to_f32(static_cast<uint16_t>(x1_lo & 0xFFFFu)),
        x2_0,
        rmb::bf16_to_f32(static_cast<uint16_t>(g_lo & 0xFFFFu))
    );
    out.y = rmb::convex_blend_f32(
        rmb::bf16_to_f32(static_cast<uint16_t>(x1_lo >> 16)),
        x2_1,
        rmb::bf16_to_f32(static_cast<uint16_t>(g_lo >> 16))
    );
    out.z = rmb::convex_blend_f32(
        rmb::bf16_to_f32(static_cast<uint16_t>(x1_hi & 0xFFFFu)),
        x2_2,
        rmb::bf16_to_f32(static_cast<uint16_t>(g_hi & 0xFFFFu))
    );
    out.w = rmb::convex_blend_f32(
        rmb::bf16_to_f32(static_cast<uint16_t>(x1_hi >> 16)),
        x2_3,
        rmb::bf16_to_f32(static_cast<uint16_t>(g_hi >> 16))
    );
    return out;
}

__device__ __forceinline__ float sum_sq_f4(float4 v) {
    return (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
}

__device__ __forceinline__ uint4 norm_and_pack_bf16_x8(
    float4 lo,
    float4 hi,
    uint4 w_packed,
    float inv_rms
) {
    const float w0 = rmb::bf16_to_f32(static_cast<uint16_t>(w_packed.x & 0xFFFFu));
    const float w1 = rmb::bf16_to_f32(static_cast<uint16_t>(w_packed.x >> 16));
    const float w2 = rmb::bf16_to_f32(static_cast<uint16_t>(w_packed.y & 0xFFFFu));
    const float w3 = rmb::bf16_to_f32(static_cast<uint16_t>(w_packed.y >> 16));
    const float w4 = rmb::bf16_to_f32(static_cast<uint16_t>(w_packed.z & 0xFFFFu));
    const float w5 = rmb::bf16_to_f32(static_cast<uint16_t>(w_packed.z >> 16));
    const float w6 = rmb::bf16_to_f32(static_cast<uint16_t>(w_packed.w & 0xFFFFu));
    const float w7 = rmb::bf16_to_f32(static_cast<uint16_t>(w_packed.w >> 16));

    uint4 out;
    out.x = static_cast<uint32_t>(rmb::f32_to_bf16_rne((lo.x * inv_rms) * w0)) |
            (static_cast<uint32_t>(rmb::f32_to_bf16_rne((lo.y * inv_rms) * w1)) << 16);
    out.y = static_cast<uint32_t>(rmb::f32_to_bf16_rne((lo.z * inv_rms) * w2)) |
            (static_cast<uint32_t>(rmb::f32_to_bf16_rne((lo.w * inv_rms) * w3)) << 16);
    out.z = static_cast<uint32_t>(rmb::f32_to_bf16_rne((hi.x * inv_rms) * w4)) |
            (static_cast<uint32_t>(rmb::f32_to_bf16_rne((hi.y * inv_rms) * w5)) << 16);
    out.w = static_cast<uint32_t>(rmb::f32_to_bf16_rne((hi.z * inv_rms) * w6)) |
            (static_cast<uint32_t>(rmb::f32_to_bf16_rne((hi.w * inv_rms) * w7)) << 16);
    return out;
}

__device__ __forceinline__ float wave64_sum_f32(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

}  // namespace

extern "C" __global__ __launch_bounds__(256, 4) void glm_loop_fused_pass_bf16(
    const uint16_t* __restrict__ h_loop1_bf16,
    const uint16_t* __restrict__ h_loop2_bf16,
    const uint16_t* __restrict__ gate_bf16,
    const uint16_t* __restrict__ rms_weight_bf16,
    const uint8_t* __restrict__ kv_reuse_mask,
    uint16_t* __restrict__ out_norm_bf16,
    uint16_t* __restrict__ kv_cache_bf16,
    uint32_t num_tokens,
    uint32_t hidden_dim,
    float eps,
    uint32_t aligned_16,
    uint32_t num_xcds
) {
    // Guard static shared reduction buffer s_wave_sq[4] (max 4 Wave64 waves = 256 threads).
    if (blockDim.x == 0u || blockDim.x > 256u) {
        return;
    }

    __shared__ float s_wave_sq[4];

    const uint32_t eff_xcds = (num_xcds > 0u) ? num_xcds : 8u;
    const uint32_t token_id = rmb::xcd_swizzle(blockIdx.x, gridDim.x, eff_xcds);
    if (token_id >= num_tokens || hidden_dim == 0u) {
        return;
    }

    const uint64_t row_off =
        static_cast<uint64_t>(token_id) * static_cast<uint64_t>(hidden_dim);
    const bool write_kv =
        (kv_cache_bf16 != nullptr) && (kv_reuse_mask == nullptr || kv_reuse_mask[token_id] == 0u);
    const bool is_vec_aligned = (aligned_16 != 0u) && ((hidden_dim & 7u) == 0u);
    const uint32_t num_vec8 = hidden_dim >> 3;

    const uint32_t lane_id = threadIdx.x & 63u;
    const uint32_t wave_id = threadIdx.x >> 6;

    // Fast single-pass register-cached path for D <= 6144 (covers DeepSeek 5120 & GLM-5.4 6144):
    // 6 explicit statically-addressed float4 VGPRs -> ZERO HBM re-read & ZERO scratch spill!
    if (is_vec_aligned && hidden_dim <= 6144u && blockDim.x == 256u) {
        const uint32_t idx0 = threadIdx.x;
        const uint32_t idx1 = threadIdx.x + 256u;
        const uint32_t idx2 = threadIdx.x + 512u;
        const bool v0 = (idx0 < num_vec8);
        const bool v1 = (idx1 < num_vec8);
        const bool v2 = (idx2 < num_vec8);

        float4 r0a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 r0b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 r1a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 r1b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 r2a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 r2b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        float local_sq = 0.0f;

        if (v0) {
            const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[idx0];
            const uint4 x2 = reinterpret_cast<const uint4*>(h_loop2_bf16 + row_off)[idx0];
            const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[idx0];
            r0a = blend_bf16_pair4(x1.x, x1.y, x2.x, x2.y, gv.x, gv.y);
            r0b = blend_bf16_pair4(x1.z, x1.w, x2.z, x2.w, gv.z, gv.w);
            local_sq += sum_sq_f4(r0a) + sum_sq_f4(r0b);
        }
        if (v1) {
            const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[idx1];
            const uint4 x2 = reinterpret_cast<const uint4*>(h_loop2_bf16 + row_off)[idx1];
            const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[idx1];
            r1a = blend_bf16_pair4(x1.x, x1.y, x2.x, x2.y, gv.x, gv.y);
            r1b = blend_bf16_pair4(x1.z, x1.w, x2.z, x2.w, gv.z, gv.w);
            local_sq += sum_sq_f4(r1a) + sum_sq_f4(r1b);
        }
        if (v2) {
            const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[idx2];
            const uint4 x2 = reinterpret_cast<const uint4*>(h_loop2_bf16 + row_off)[idx2];
            const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[idx2];
            r2a = blend_bf16_pair4(x1.x, x1.y, x2.x, x2.y, gv.x, gv.y);
            r2b = blend_bf16_pair4(x1.z, x1.w, x2.z, x2.w, gv.z, gv.w);
            local_sq += sum_sq_f4(r2a) + sum_sq_f4(r2b);
        }

        const float wave_sq = wave64_sum_f32(local_sq);
        if (lane_id == 0u) {
            s_wave_sq[wave_id] = wave_sq;
        }
        __syncthreads();

        const float total_sq =
            (s_wave_sq[0] + s_wave_sq[1]) + (s_wave_sq[2] + s_wave_sq[3]);
        const float inv_rms =
            rmb::rmb_rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);

        if (v0) {
            const uint4 wv = reinterpret_cast<const uint4*>(rms_weight_bf16)[idx0];
            const uint4 out_v = norm_and_pack_bf16_x8(r0a, r0b, wv, inv_rms);
            reinterpret_cast<uint4*>(out_norm_bf16 + row_off)[idx0] = out_v;
            if (write_kv) {
                reinterpret_cast<uint4*>(kv_cache_bf16 + row_off)[idx0] = out_v;
            }
        }
        if (v1) {
            const uint4 wv = reinterpret_cast<const uint4*>(rms_weight_bf16)[idx1];
            const uint4 out_v = norm_and_pack_bf16_x8(r1a, r1b, wv, inv_rms);
            reinterpret_cast<uint4*>(out_norm_bf16 + row_off)[idx1] = out_v;
            if (write_kv) {
                reinterpret_cast<uint4*>(kv_cache_bf16 + row_off)[idx1] = out_v;
            }
        }
        if (v2) {
            const uint4 wv = reinterpret_cast<const uint4*>(rms_weight_bf16)[idx2];
            const uint4 out_v = norm_and_pack_bf16_x8(r2a, r2b, wv, inv_rms);
            reinterpret_cast<uint4*>(out_norm_bf16 + row_off)[idx2] = out_v;
            if (write_kv) {
                reinterpret_cast<uint4*>(kv_cache_bf16 + row_off)[idx2] = out_v;
            }
        }
        return;
    }

    // Streaming 2-pass fallback for D > 6144 (vectorized) or arbitrary non-aligned tail shapes
    float local_sq = 0.0f;
    if (is_vec_aligned) {
        for (uint32_t v = threadIdx.x; v < num_vec8; v += blockDim.x) {
            const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[v];
            const uint4 x2 = reinterpret_cast<const uint4*>(h_loop2_bf16 + row_off)[v];
            const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[v];
            const float4 lo = blend_bf16_pair4(x1.x, x1.y, x2.x, x2.y, gv.x, gv.y);
            const float4 hi = blend_bf16_pair4(x1.z, x1.w, x2.z, x2.w, gv.z, gv.w);
            local_sq += sum_sq_f4(lo) + sum_sq_f4(hi);
        }
    } else {
        for (uint32_t d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
            const float y = rmb::convex_blend_f32(
                rmb::bf16_to_f32(h_loop1_bf16[row_off + d]),
                rmb::bf16_to_f32(h_loop2_bf16[row_off + d]),
                rmb::bf16_to_f32(gate_bf16[row_off + d])
            );
            local_sq += y * y;
        }
    }

    const float wave_sq = wave64_sum_f32(local_sq);
    if (lane_id == 0u) {
        s_wave_sq[wave_id] = wave_sq;
    }
    __syncthreads();

    const float w0 = s_wave_sq[0];
    const float w1 = (blockDim.x > 64u) ? s_wave_sq[1] : 0.0f;
    const float w2 = (blockDim.x > 128u) ? s_wave_sq[2] : 0.0f;
    const float w3 = (blockDim.x > 192u) ? s_wave_sq[3] : 0.0f;
    const float total_sq = (w0 + w1) + (w2 + w3);
    const float inv_rms =
        rmb::rmb_rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);

    if (is_vec_aligned) {
        for (uint32_t v = threadIdx.x; v < num_vec8; v += blockDim.x) {
            const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[v];
            const uint4 x2 = reinterpret_cast<const uint4*>(h_loop2_bf16 + row_off)[v];
            const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[v];
            const uint4 wv = reinterpret_cast<const uint4*>(rms_weight_bf16)[v];
            const float4 lo = blend_bf16_pair4(x1.x, x1.y, x2.x, x2.y, gv.x, gv.y);
            const float4 hi = blend_bf16_pair4(x1.z, x1.w, x2.z, x2.w, gv.z, gv.w);
            const uint4 out_v = norm_and_pack_bf16_x8(lo, hi, wv, inv_rms);
            reinterpret_cast<uint4*>(out_norm_bf16 + row_off)[v] = out_v;
            if (write_kv) {
                reinterpret_cast<uint4*>(kv_cache_bf16 + row_off)[v] = out_v;
            }
        }
    } else {
        for (uint32_t d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
            const float y = rmb::convex_blend_f32(
                rmb::bf16_to_f32(h_loop1_bf16[row_off + d]),
                rmb::bf16_to_f32(h_loop2_bf16[row_off + d]),
                rmb::bf16_to_f32(gate_bf16[row_off + d])
            );
            const float w = rmb::bf16_to_f32(rms_weight_bf16[d]);
            const uint16_t out_val = rmb::f32_to_bf16_rne((y * inv_rms) * w);
            out_norm_bf16[row_off + d] = out_val;
            if (write_kv) {
                kv_cache_bf16[row_off + d] = out_val;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void glm_loop_fused_pass_mxfp4(
    const uint16_t* __restrict__ h_loop1_bf16,
    const uint8_t* __restrict__ h_loop2_fp4,
    const uint8_t* __restrict__ h_loop2_scales,
    const uint16_t* __restrict__ gate_bf16,
    const uint16_t* __restrict__ rms_weight_bf16,
    const uint8_t* __restrict__ kv_reuse_mask,
    uint16_t* __restrict__ out_norm_bf16,
    uint16_t* __restrict__ kv_cache_bf16,
    uint32_t num_tokens,
    uint32_t hidden_dim,
    uint32_t fp4_row_stride_bytes,
    uint32_t scale_row_stride,
    float eps,
    uint32_t aligned_16,
    uint32_t num_xcds
) {
    // Guard static shared reduction buffer s_wave_sq[4] (max 4 Wave64 waves = 256 threads).
    if (blockDim.x == 0u || blockDim.x > 256u) {
        return;
    }

    __shared__ float s_wave_sq[4];

    const uint32_t eff_xcds = (num_xcds > 0u) ? num_xcds : 8u;
    const uint32_t token_id = rmb::xcd_swizzle(blockIdx.x, gridDim.x, eff_xcds);
    if (token_id >= num_tokens || hidden_dim == 0u) {
        return;
    }

    const uint64_t row_off =
        static_cast<uint64_t>(token_id) * static_cast<uint64_t>(hidden_dim);
    const uint64_t fp4_row_off =
        static_cast<uint64_t>(token_id) * static_cast<uint64_t>(fp4_row_stride_bytes);
    const uint64_t scale_row_off =
        static_cast<uint64_t>(token_id) * static_cast<uint64_t>(scale_row_stride);

    const bool write_kv =
        (kv_cache_bf16 != nullptr) && (kv_reuse_mask == nullptr || kv_reuse_mask[token_id] == 0u);
    const bool is_blk32_aligned = (aligned_16 != 0u) && ((hidden_dim & 31u) == 0u) &&
                                  ((fp4_row_stride_bytes & 15u) == 0u);
    const uint32_t num_blocks32 = hidden_dim >> 5;

    const uint32_t lane_id = threadIdx.x & 63u;
    const uint32_t wave_id = threadIdx.x >> 6;

    // Fast single-pass register-cached path for D <= 8192 (covers 5120, 6144, 8192):
    // 1 uint4 = 32 FP4 elements = 1 complete MXFP4 block held in 8 explicit float4 VGPRs!
    if (is_blk32_aligned && hidden_dim <= 8192u && blockDim.x == 256u) {
        const uint32_t blk = threadIdx.x;
        const bool active = (blk < num_blocks32);

        float4 b0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 b1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 b2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 b3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 b4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 b5 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 b6 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 b7 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        float local_sq = 0.0f;

        if (active) {
            const uint4 fp4_vec =
                reinterpret_cast<const uint4*>(h_loop2_fp4 + fp4_row_off)[blk];
            const uint8_t scale_byte = h_loop2_scales[scale_row_off + blk];
            const uint32_t vbase = blk << 2;

            {
                float u[8];
                rmb::mxfp4_unpack_8_to_f32(fp4_vec.x, scale_byte, u);
                const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[vbase + 0u];
                const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[vbase + 0u];
                b0 = blend_bf16_with_f32_4(x1.x, x1.y, u[0], u[1], u[2], u[3], gv.x, gv.y);
                b1 = blend_bf16_with_f32_4(x1.z, x1.w, u[4], u[5], u[6], u[7], gv.z, gv.w);
                local_sq += sum_sq_f4(b0) + sum_sq_f4(b1);
            }
            {
                float u[8];
                rmb::mxfp4_unpack_8_to_f32(fp4_vec.y, scale_byte, u);
                const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[vbase + 1u];
                const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[vbase + 1u];
                b2 = blend_bf16_with_f32_4(x1.x, x1.y, u[0], u[1], u[2], u[3], gv.x, gv.y);
                b3 = blend_bf16_with_f32_4(x1.z, x1.w, u[4], u[5], u[6], u[7], gv.z, gv.w);
                local_sq += sum_sq_f4(b2) + sum_sq_f4(b3);
            }
            {
                float u[8];
                rmb::mxfp4_unpack_8_to_f32(fp4_vec.z, scale_byte, u);
                const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[vbase + 2u];
                const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[vbase + 2u];
                b4 = blend_bf16_with_f32_4(x1.x, x1.y, u[0], u[1], u[2], u[3], gv.x, gv.y);
                b5 = blend_bf16_with_f32_4(x1.z, x1.w, u[4], u[5], u[6], u[7], gv.z, gv.w);
                local_sq += sum_sq_f4(b4) + sum_sq_f4(b5);
            }
            {
                float u[8];
                rmb::mxfp4_unpack_8_to_f32(fp4_vec.w, scale_byte, u);
                const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[vbase + 3u];
                const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[vbase + 3u];
                b6 = blend_bf16_with_f32_4(x1.x, x1.y, u[0], u[1], u[2], u[3], gv.x, gv.y);
                b7 = blend_bf16_with_f32_4(x1.z, x1.w, u[4], u[5], u[6], u[7], gv.z, gv.w);
                local_sq += sum_sq_f4(b6) + sum_sq_f4(b7);
            }
        }

        const float wave_sq = wave64_sum_f32(local_sq);
        if (lane_id == 0u) {
            s_wave_sq[wave_id] = wave_sq;
        }
        __syncthreads();

        const float total_sq =
            (s_wave_sq[0] + s_wave_sq[1]) + (s_wave_sq[2] + s_wave_sq[3]);
        const float inv_rms =
            rmb::rmb_rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);

        if (active) {
            const uint32_t vbase = blk << 2;
            {
                const uint4 wv = reinterpret_cast<const uint4*>(rms_weight_bf16)[vbase + 0u];
                const uint4 out_v = norm_and_pack_bf16_x8(b0, b1, wv, inv_rms);
                reinterpret_cast<uint4*>(out_norm_bf16 + row_off)[vbase + 0u] = out_v;
                if (write_kv) {
                    reinterpret_cast<uint4*>(kv_cache_bf16 + row_off)[vbase + 0u] = out_v;
                }
            }
            {
                const uint4 wv = reinterpret_cast<const uint4*>(rms_weight_bf16)[vbase + 1u];
                const uint4 out_v = norm_and_pack_bf16_x8(b2, b3, wv, inv_rms);
                reinterpret_cast<uint4*>(out_norm_bf16 + row_off)[vbase + 1u] = out_v;
                if (write_kv) {
                    reinterpret_cast<uint4*>(kv_cache_bf16 + row_off)[vbase + 1u] = out_v;
                }
            }
            {
                const uint4 wv = reinterpret_cast<const uint4*>(rms_weight_bf16)[vbase + 2u];
                const uint4 out_v = norm_and_pack_bf16_x8(b4, b5, wv, inv_rms);
                reinterpret_cast<uint4*>(out_norm_bf16 + row_off)[vbase + 2u] = out_v;
                if (write_kv) {
                    reinterpret_cast<uint4*>(kv_cache_bf16 + row_off)[vbase + 2u] = out_v;
                }
            }
            {
                const uint4 wv = reinterpret_cast<const uint4*>(rms_weight_bf16)[vbase + 3u];
                const uint4 out_v = norm_and_pack_bf16_x8(b6, b7, wv, inv_rms);
                reinterpret_cast<uint4*>(out_norm_bf16 + row_off)[vbase + 3u] = out_v;
                if (write_kv) {
                    reinterpret_cast<uint4*>(kv_cache_bf16 + row_off)[vbase + 3u] = out_v;
                }
            }
        }
        return;
    }

    // Streaming 2-pass fallback for D > 8192 (vectorized) or arbitrary non-32-aligned tail shapes
    float local_sq = 0.0f;
    if (is_blk32_aligned) {
        for (uint32_t blk = threadIdx.x; blk < num_blocks32; blk += blockDim.x) {
            const uint4 fp4_vec =
                reinterpret_cast<const uint4*>(h_loop2_fp4 + fp4_row_off)[blk];
            const uint8_t scale_byte = h_loop2_scales[scale_row_off + blk];
            const uint32_t vbase = blk << 2;

            {
                float u[8];
                rmb::mxfp4_unpack_8_to_f32(fp4_vec.x, scale_byte, u);
                const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[vbase + 0u];
                const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[vbase + 0u];
                const float4 lo = blend_bf16_with_f32_4(x1.x, x1.y, u[0], u[1], u[2], u[3], gv.x, gv.y);
                const float4 hi = blend_bf16_with_f32_4(x1.z, x1.w, u[4], u[5], u[6], u[7], gv.z, gv.w);
                local_sq += sum_sq_f4(lo) + sum_sq_f4(hi);
            }
            {
                float u[8];
                rmb::mxfp4_unpack_8_to_f32(fp4_vec.y, scale_byte, u);
                const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[vbase + 1u];
                const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[vbase + 1u];
                const float4 lo = blend_bf16_with_f32_4(x1.x, x1.y, u[0], u[1], u[2], u[3], gv.x, gv.y);
                const float4 hi = blend_bf16_with_f32_4(x1.z, x1.w, u[4], u[5], u[6], u[7], gv.z, gv.w);
                local_sq += sum_sq_f4(lo) + sum_sq_f4(hi);
            }
            {
                float u[8];
                rmb::mxfp4_unpack_8_to_f32(fp4_vec.z, scale_byte, u);
                const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[vbase + 2u];
                const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[vbase + 2u];
                const float4 lo = blend_bf16_with_f32_4(x1.x, x1.y, u[0], u[1], u[2], u[3], gv.x, gv.y);
                const float4 hi = blend_bf16_with_f32_4(x1.z, x1.w, u[4], u[5], u[6], u[7], gv.z, gv.w);
                local_sq += sum_sq_f4(lo) + sum_sq_f4(hi);
            }
            {
                float u[8];
                rmb::mxfp4_unpack_8_to_f32(fp4_vec.w, scale_byte, u);
                const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[vbase + 3u];
                const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[vbase + 3u];
                const float4 lo = blend_bf16_with_f32_4(x1.x, x1.y, u[0], u[1], u[2], u[3], gv.x, gv.y);
                const float4 hi = blend_bf16_with_f32_4(x1.z, x1.w, u[4], u[5], u[6], u[7], gv.z, gv.w);
                local_sq += sum_sq_f4(lo) + sum_sq_f4(hi);
            }
        }
    } else {
        for (uint32_t d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
            const uint8_t packed_byte = h_loop2_fp4[fp4_row_off + (d >> 1)];
            const uint32_t nibble = (d & 1u) ? ((static_cast<uint32_t>(packed_byte) >> 4) & 0xFu)
                                             : (static_cast<uint32_t>(packed_byte) & 0xFu);
            const uint8_t scale_byte = h_loop2_scales[scale_row_off + (d >> 5)];
            const float x2 = (scale_byte == 0xFFu)
                                 ? rmb::u32_to_f32(0x7FC00000u)
                                 : (rmb::e2m1_to_f32_alu(nibble) * rmb::e8m0_to_f32(scale_byte));
            const float y = rmb::convex_blend_f32(
                rmb::bf16_to_f32(h_loop1_bf16[row_off + d]),
                x2,
                rmb::bf16_to_f32(gate_bf16[row_off + d])
            );
            local_sq += y * y;
        }
    }

    const float wave_sq = wave64_sum_f32(local_sq);
    if (lane_id == 0u) {
        s_wave_sq[wave_id] = wave_sq;
    }
    __syncthreads();

    const float w0 = s_wave_sq[0];
    const float w1 = (blockDim.x > 64u) ? s_wave_sq[1] : 0.0f;
    const float w2 = (blockDim.x > 128u) ? s_wave_sq[2] : 0.0f;
    const float w3 = (blockDim.x > 192u) ? s_wave_sq[3] : 0.0f;
    const float total_sq = (w0 + w1) + (w2 + w3);
    const float inv_rms =
        rmb::rmb_rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);

    if (is_blk32_aligned) {
        for (uint32_t blk = threadIdx.x; blk < num_blocks32; blk += blockDim.x) {
            const uint4 fp4_vec =
                reinterpret_cast<const uint4*>(h_loop2_fp4 + fp4_row_off)[blk];
            const uint8_t scale_byte = h_loop2_scales[scale_row_off + blk];
            const uint32_t vbase = blk << 2;

            {
                float u[8];
                rmb::mxfp4_unpack_8_to_f32(fp4_vec.x, scale_byte, u);
                const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[vbase + 0u];
                const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[vbase + 0u];
                const uint4 wv = reinterpret_cast<const uint4*>(rms_weight_bf16)[vbase + 0u];
                const float4 lo = blend_bf16_with_f32_4(x1.x, x1.y, u[0], u[1], u[2], u[3], gv.x, gv.y);
                const float4 hi = blend_bf16_with_f32_4(x1.z, x1.w, u[4], u[5], u[6], u[7], gv.z, gv.w);
                const uint4 out_v = norm_and_pack_bf16_x8(lo, hi, wv, inv_rms);
                reinterpret_cast<uint4*>(out_norm_bf16 + row_off)[vbase + 0u] = out_v;
                if (write_kv) {
                    reinterpret_cast<uint4*>(kv_cache_bf16 + row_off)[vbase + 0u] = out_v;
                }
            }
            {
                float u[8];
                rmb::mxfp4_unpack_8_to_f32(fp4_vec.y, scale_byte, u);
                const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[vbase + 1u];
                const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[vbase + 1u];
                const uint4 wv = reinterpret_cast<const uint4*>(rms_weight_bf16)[vbase + 1u];
                const float4 lo = blend_bf16_with_f32_4(x1.x, x1.y, u[0], u[1], u[2], u[3], gv.x, gv.y);
                const float4 hi = blend_bf16_with_f32_4(x1.z, x1.w, u[4], u[5], u[6], u[7], gv.z, gv.w);
                const uint4 out_v = norm_and_pack_bf16_x8(lo, hi, wv, inv_rms);
                reinterpret_cast<uint4*>(out_norm_bf16 + row_off)[vbase + 1u] = out_v;
                if (write_kv) {
                    reinterpret_cast<uint4*>(kv_cache_bf16 + row_off)[vbase + 1u] = out_v;
                }
            }
            {
                float u[8];
                rmb::mxfp4_unpack_8_to_f32(fp4_vec.z, scale_byte, u);
                const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[vbase + 2u];
                const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[vbase + 2u];
                const uint4 wv = reinterpret_cast<const uint4*>(rms_weight_bf16)[vbase + 2u];
                const float4 lo = blend_bf16_with_f32_4(x1.x, x1.y, u[0], u[1], u[2], u[3], gv.x, gv.y);
                const float4 hi = blend_bf16_with_f32_4(x1.z, x1.w, u[4], u[5], u[6], u[7], gv.z, gv.w);
                const uint4 out_v = norm_and_pack_bf16_x8(lo, hi, wv, inv_rms);
                reinterpret_cast<uint4*>(out_norm_bf16 + row_off)[vbase + 2u] = out_v;
                if (write_kv) {
                    reinterpret_cast<uint4*>(kv_cache_bf16 + row_off)[vbase + 2u] = out_v;
                }
            }
            {
                float u[8];
                rmb::mxfp4_unpack_8_to_f32(fp4_vec.w, scale_byte, u);
                const uint4 x1 = reinterpret_cast<const uint4*>(h_loop1_bf16 + row_off)[vbase + 3u];
                const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16 + row_off)[vbase + 3u];
                const uint4 wv = reinterpret_cast<const uint4*>(rms_weight_bf16)[vbase + 3u];
                const float4 lo = blend_bf16_with_f32_4(x1.x, x1.y, u[0], u[1], u[2], u[3], gv.x, gv.y);
                const float4 hi = blend_bf16_with_f32_4(x1.z, x1.w, u[4], u[5], u[6], u[7], gv.z, gv.w);
                const uint4 out_v = norm_and_pack_bf16_x8(lo, hi, wv, inv_rms);
                reinterpret_cast<uint4*>(out_norm_bf16 + row_off)[vbase + 3u] = out_v;
                if (write_kv) {
                    reinterpret_cast<uint4*>(kv_cache_bf16 + row_off)[vbase + 3u] = out_v;
                }
            }
        }
    } else {
        for (uint32_t d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
            const uint8_t packed_byte = h_loop2_fp4[fp4_row_off + (d >> 1)];
            const uint32_t nibble = (d & 1u) ? ((static_cast<uint32_t>(packed_byte) >> 4) & 0xFu)
                                             : (static_cast<uint32_t>(packed_byte) & 0xFu);
            const uint8_t scale_byte = h_loop2_scales[scale_row_off + (d >> 5)];
            const float x2 = (scale_byte == 0xFFu)
                                 ? rmb::u32_to_f32(0x7FC00000u)
                                 : (rmb::e2m1_to_f32_alu(nibble) * rmb::e8m0_to_f32(scale_byte));
            const float y = rmb::convex_blend_f32(
                rmb::bf16_to_f32(h_loop1_bf16[row_off + d]),
                x2,
                rmb::bf16_to_f32(gate_bf16[row_off + d])
            );
            const float w = rmb::bf16_to_f32(rms_weight_bf16[d]);
            const uint16_t out_val = rmb::f32_to_bf16_rne((y * inv_rms) * w);
            out_norm_bf16[row_off + d] = out_val;
            if (write_kv) {
                kv_cache_bf16[row_off + d] = out_val;
            }
        }
    }
}
