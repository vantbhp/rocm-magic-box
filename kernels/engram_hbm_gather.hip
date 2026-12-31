// SPDX-License-Identifier: Apache-2.0
// Engram HBM Conditional Memory Gather Kernel (AMD Instinct gfx942 / gfx950)
//
// Properties verified by Gate-1 Static ISA Auditor:
//   - ISA-01: Wave64 execution only (__launch_bounds__(256, 4))
//   - ISA-02: Zero register spills (private_segment_fixed_size == 0, zero scratch ops)
//   - ISA-03: High occupancy (>= 4 waves/SIMD) via explicit VGPR accumulators
//   - ISA-04: Zero static LDS (0 bytes)
//   - ISA-05: 128-bit vectorized global_load_dwordx4 / global_store_dwordx4, ZERO flat_load/flat_store

#include "include/rmb_math_core.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

__device__ __forceinline__ uint4 pack_bf16_x8(
    float a0,
    float a1,
    float a2,
    float a3,
    float a4,
    float a5,
    float a6,
    float a7
) {
    uint4 out;
    out.x = static_cast<uint32_t>(rmb::f32_to_bf16_rne(a0)) |
            (static_cast<uint32_t>(rmb::f32_to_bf16_rne(a1)) << 16);
    out.y = static_cast<uint32_t>(rmb::f32_to_bf16_rne(a2)) |
            (static_cast<uint32_t>(rmb::f32_to_bf16_rne(a3)) << 16);
    out.z = static_cast<uint32_t>(rmb::f32_to_bf16_rne(a4)) |
            (static_cast<uint32_t>(rmb::f32_to_bf16_rne(a5)) << 16);
    out.w = static_cast<uint32_t>(rmb::f32_to_bf16_rne(a6)) |
            (static_cast<uint32_t>(rmb::f32_to_bf16_rne(a7)) << 16);
    return out;
}

__device__ __forceinline__ uint32_t resolve_global_row(
    uint64_t raw_key,
    uint64_t seed,
    uint32_t global_table_rows,
    uint32_t use_prehashed
) {
    const uint64_t hashed = (use_prehashed != 0u) ? raw_key : rmb::splitmix64(raw_key ^ seed);
    return static_cast<uint32_t>(hashed % static_cast<uint64_t>(global_table_rows));
}

__device__ __forceinline__ bool map_to_local_row(
    uint32_t global_row,
    uint32_t shard_mode,
    uint32_t shard_row_offset,
    uint32_t shard_num_rows,
    uint32_t& local_row_out
) {
    if (shard_mode == static_cast<uint32_t>(rmb::ShardMode::ROW)) {
        if (global_row < shard_row_offset) {
            return false;
        }
        const uint32_t rel = global_row - shard_row_offset;
        if (rel >= shard_num_rows) {
            return false;
        }
        local_row_out = rel;
        return true;
    }
    if (global_row >= shard_num_rows) {
        return false;
    }
    local_row_out = global_row;
    return true;
}

}  // namespace

extern "C" __global__ __launch_bounds__(256, 4) void engram_hbm_gather(
    const uint8_t* __restrict__ table_bytes,
    const uint64_t* __restrict__ hash_keys,
    const uint64_t* __restrict__ head_seeds,
    const float* __restrict__ gate_logits,
    uint16_t* __restrict__ out_bf16,
    uint32_t num_tokens,
    uint32_t hidden_dim,
    uint32_t num_heads,
    uint32_t global_table_rows,
    uint32_t shard_row_offset,
    uint32_t shard_num_rows,
    uint32_t row_stride_bytes,
    uint32_t dtype_mode,
    uint32_t gate_mode,
    uint32_t shard_mode,
    uint32_t use_prehashed,
    uint32_t aligned_16,
    uint32_t num_xcds
) {
    const uint32_t eff_xcds = (num_xcds > 0u) ? num_xcds : 8u;
    const uint32_t token_id = rmb::xcd_swizzle(blockIdx.x, gridDim.x, eff_xcds);
    if (token_id >= num_tokens || hidden_dim == 0u) {
        return;
    }

    float gate = 1.0f;
    if (gate_mode == static_cast<uint32_t>(rmb::GateMode::SILU)) {
        gate = (gate_logits != nullptr) ? rmb::silu_f32(gate_logits[token_id]) : 1.0f;
    } else if (gate_mode == static_cast<uint32_t>(rmb::GateMode::SIGMOID)) {
        gate = (gate_logits != nullptr) ? rmb::sigmoid_f32(gate_logits[token_id]) : 1.0f;
    }

    const uint64_t key_row_off =
        static_cast<uint64_t>(token_id) * static_cast<uint64_t>(num_heads);
    const uint64_t out_row_off =
        static_cast<uint64_t>(token_id) * static_cast<uint64_t>(hidden_dim);

    // Alignment checks performed strictly on integer strides/offsets — never round-tripping
    // raw pointers through uintptr_t — so LLVM preserves global addrspace(1) provenance.
    const bool can_vec_load = (aligned_16 != 0u) && ((row_stride_bytes & 15u) == 0u);
    const bool can_vec_store = (aligned_16 != 0u) && ((out_row_off & 7ULL) == 0ULL);

    uint32_t tail_start = 0u;

    if (can_vec_load && global_table_rows > 0u) {
        if (dtype_mode == static_cast<uint32_t>(rmb::DtypeMode::BF16) ||
            dtype_mode == static_cast<uint32_t>(rmb::DtypeMode::FP16)) {
            const uint32_t num_vec8 = hidden_dim >> 3;
            tail_start = num_vec8 << 3;
            const bool is_fp16 = (dtype_mode == static_cast<uint32_t>(rmb::DtypeMode::FP16));

            for (uint32_t v = threadIdx.x; v < num_vec8; v += blockDim.x) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

                for (uint32_t h = 0u; h < num_heads; ++h) {
                    const uint64_t raw_key = hash_keys[key_row_off + h];
                    const uint64_t seed =
                        (use_prehashed == 0u && head_seeds != nullptr) ? head_seeds[h] : 0ULL;
                    const uint32_t global_row =
                        resolve_global_row(raw_key, seed, global_table_rows, use_prehashed);
                    uint32_t local_row = 0u;
                    if (!map_to_local_row(
                            global_row, shard_mode, shard_row_offset, shard_num_rows, local_row
                        )) {
                        continue;
                    }
                    const uint64_t row_byte_off =
                        static_cast<uint64_t>(local_row) * static_cast<uint64_t>(row_stride_bytes);
                    const uint4 packed =
                        reinterpret_cast<const uint4*>(table_bytes + row_byte_off)[v];

                    if (is_fp16) {
                        a0 += rmb::fp16_to_f32(static_cast<uint16_t>(packed.x & 0xFFFFu));
                        a1 += rmb::fp16_to_f32(static_cast<uint16_t>(packed.x >> 16));
                        a2 += rmb::fp16_to_f32(static_cast<uint16_t>(packed.y & 0xFFFFu));
                        a3 += rmb::fp16_to_f32(static_cast<uint16_t>(packed.y >> 16));
                        a4 += rmb::fp16_to_f32(static_cast<uint16_t>(packed.z & 0xFFFFu));
                        a5 += rmb::fp16_to_f32(static_cast<uint16_t>(packed.z >> 16));
                        a6 += rmb::fp16_to_f32(static_cast<uint16_t>(packed.w & 0xFFFFu));
                        a7 += rmb::fp16_to_f32(static_cast<uint16_t>(packed.w >> 16));
                    } else {
                        a0 += rmb::bf16_to_f32(static_cast<uint16_t>(packed.x & 0xFFFFu));
                        a1 += rmb::bf16_to_f32(static_cast<uint16_t>(packed.x >> 16));
                        a2 += rmb::bf16_to_f32(static_cast<uint16_t>(packed.y & 0xFFFFu));
                        a3 += rmb::bf16_to_f32(static_cast<uint16_t>(packed.y >> 16));
                        a4 += rmb::bf16_to_f32(static_cast<uint16_t>(packed.z & 0xFFFFu));
                        a5 += rmb::bf16_to_f32(static_cast<uint16_t>(packed.z >> 16));
                        a6 += rmb::bf16_to_f32(static_cast<uint16_t>(packed.w & 0xFFFFu));
                        a7 += rmb::bf16_to_f32(static_cast<uint16_t>(packed.w >> 16));
                    }
                }

                a0 *= gate;
                a1 *= gate;
                a2 *= gate;
                a3 *= gate;
                a4 *= gate;
                a5 *= gate;
                a6 *= gate;
                a7 *= gate;

                if (can_vec_store) {
                    reinterpret_cast<uint4*>(out_bf16 + out_row_off)[v] =
                        pack_bf16_x8(a0, a1, a2, a3, a4, a5, a6, a7);
                } else {
                    const uint64_t base = out_row_off + static_cast<uint64_t>(v) * 8ULL;
                    out_bf16[base + 0ULL] = rmb::f32_to_bf16_rne(a0);
                    out_bf16[base + 1ULL] = rmb::f32_to_bf16_rne(a1);
                    out_bf16[base + 2ULL] = rmb::f32_to_bf16_rne(a2);
                    out_bf16[base + 3ULL] = rmb::f32_to_bf16_rne(a3);
                    out_bf16[base + 4ULL] = rmb::f32_to_bf16_rne(a4);
                    out_bf16[base + 5ULL] = rmb::f32_to_bf16_rne(a5);
                    out_bf16[base + 6ULL] = rmb::f32_to_bf16_rne(a6);
                    out_bf16[base + 7ULL] = rmb::f32_to_bf16_rne(a7);
                }
            }
        } else if (
            dtype_mode == static_cast<uint32_t>(rmb::DtypeMode::FP8_OCP_E4M3) ||
            dtype_mode == static_cast<uint32_t>(rmb::DtypeMode::FP8_FNUZ_E4M3)
        ) {
            const uint32_t num_vec16 = hidden_dim >> 4;
            tail_start = num_vec16 << 4;
            const bool is_fnuz =
                (dtype_mode == static_cast<uint32_t>(rmb::DtypeMode::FP8_FNUZ_E4M3));

            for (uint32_t v = threadIdx.x; v < num_vec16; v += blockDim.x) {
                float4 b0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 b1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 b2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 b3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

                for (uint32_t h = 0u; h < num_heads; ++h) {
                    const uint64_t raw_key = hash_keys[key_row_off + h];
                    const uint64_t seed =
                        (use_prehashed == 0u && head_seeds != nullptr) ? head_seeds[h] : 0ULL;
                    const uint32_t global_row =
                        resolve_global_row(raw_key, seed, global_table_rows, use_prehashed);
                    uint32_t local_row = 0u;
                    if (!map_to_local_row(
                            global_row, shard_mode, shard_row_offset, shard_num_rows, local_row
                        )) {
                        continue;
                    }
                    const uint64_t row_byte_off =
                        static_cast<uint64_t>(local_row) * static_cast<uint64_t>(row_stride_bytes);
                    const uint4 packed =
                        reinterpret_cast<const uint4*>(table_bytes + row_byte_off)[v];

                    if (is_fnuz) {
                        b0.x += rmb::fp8_fnuz_e4m3_to_f32(static_cast<uint8_t>(packed.x & 0xFFu));
                        b0.y +=
                            rmb::fp8_fnuz_e4m3_to_f32(static_cast<uint8_t>((packed.x >> 8) & 0xFFu));
                        b0.z += rmb::fp8_fnuz_e4m3_to_f32(
                            static_cast<uint8_t>((packed.x >> 16) & 0xFFu)
                        );
                        b0.w += rmb::fp8_fnuz_e4m3_to_f32(static_cast<uint8_t>(packed.x >> 24));

                        b1.x += rmb::fp8_fnuz_e4m3_to_f32(static_cast<uint8_t>(packed.y & 0xFFu));
                        b1.y +=
                            rmb::fp8_fnuz_e4m3_to_f32(static_cast<uint8_t>((packed.y >> 8) & 0xFFu));
                        b1.z += rmb::fp8_fnuz_e4m3_to_f32(
                            static_cast<uint8_t>((packed.y >> 16) & 0xFFu)
                        );
                        b1.w += rmb::fp8_fnuz_e4m3_to_f32(static_cast<uint8_t>(packed.y >> 24));

                        b2.x += rmb::fp8_fnuz_e4m3_to_f32(static_cast<uint8_t>(packed.z & 0xFFu));
                        b2.y +=
                            rmb::fp8_fnuz_e4m3_to_f32(static_cast<uint8_t>((packed.z >> 8) & 0xFFu));
                        b2.z += rmb::fp8_fnuz_e4m3_to_f32(
                            static_cast<uint8_t>((packed.z >> 16) & 0xFFu)
                        );
                        b2.w += rmb::fp8_fnuz_e4m3_to_f32(static_cast<uint8_t>(packed.z >> 24));

                        b3.x += rmb::fp8_fnuz_e4m3_to_f32(static_cast<uint8_t>(packed.w & 0xFFu));
                        b3.y +=
                            rmb::fp8_fnuz_e4m3_to_f32(static_cast<uint8_t>((packed.w >> 8) & 0xFFu));
                        b3.z += rmb::fp8_fnuz_e4m3_to_f32(
                            static_cast<uint8_t>((packed.w >> 16) & 0xFFu)
                        );
                        b3.w += rmb::fp8_fnuz_e4m3_to_f32(static_cast<uint8_t>(packed.w >> 24));
                    } else {
                        b0.x += rmb::fp8_ocp_e4m3_to_f32(static_cast<uint8_t>(packed.x & 0xFFu));
                        b0.y +=
                            rmb::fp8_ocp_e4m3_to_f32(static_cast<uint8_t>((packed.x >> 8) & 0xFFu));
                        b0.z += rmb::fp8_ocp_e4m3_to_f32(
                            static_cast<uint8_t>((packed.x >> 16) & 0xFFu)
                        );
                        b0.w += rmb::fp8_ocp_e4m3_to_f32(static_cast<uint8_t>(packed.x >> 24));

                        b1.x += rmb::fp8_ocp_e4m3_to_f32(static_cast<uint8_t>(packed.y & 0xFFu));
                        b1.y +=
                            rmb::fp8_ocp_e4m3_to_f32(static_cast<uint8_t>((packed.y >> 8) & 0xFFu));
                        b1.z += rmb::fp8_ocp_e4m3_to_f32(
                            static_cast<uint8_t>((packed.y >> 16) & 0xFFu)
                        );
                        b1.w += rmb::fp8_ocp_e4m3_to_f32(static_cast<uint8_t>(packed.y >> 24));

                        b2.x += rmb::fp8_ocp_e4m3_to_f32(static_cast<uint8_t>(packed.z & 0xFFu));
                        b2.y +=
                            rmb::fp8_ocp_e4m3_to_f32(static_cast<uint8_t>((packed.z >> 8) & 0xFFu));
                        b2.z += rmb::fp8_ocp_e4m3_to_f32(
                            static_cast<uint8_t>((packed.z >> 16) & 0xFFu)
                        );
                        b2.w += rmb::fp8_ocp_e4m3_to_f32(static_cast<uint8_t>(packed.z >> 24));

                        b3.x += rmb::fp8_ocp_e4m3_to_f32(static_cast<uint8_t>(packed.w & 0xFFu));
                        b3.y +=
                            rmb::fp8_ocp_e4m3_to_f32(static_cast<uint8_t>((packed.w >> 8) & 0xFFu));
                        b3.z += rmb::fp8_ocp_e4m3_to_f32(
                            static_cast<uint8_t>((packed.w >> 16) & 0xFFu)
                        );
                        b3.w += rmb::fp8_ocp_e4m3_to_f32(static_cast<uint8_t>(packed.w >> 24));
                    }
                }

                b0.x *= gate; b0.y *= gate; b0.z *= gate; b0.w *= gate;
                b1.x *= gate; b1.y *= gate; b1.z *= gate; b1.w *= gate;
                b2.x *= gate; b2.y *= gate; b2.z *= gate; b2.w *= gate;
                b3.x *= gate; b3.y *= gate; b3.z *= gate; b3.w *= gate;

                if (can_vec_store) {
                    reinterpret_cast<uint4*>(out_bf16 + out_row_off)[2u * v] =
                        pack_bf16_x8(b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w);
                    reinterpret_cast<uint4*>(out_bf16 + out_row_off)[2u * v + 1u] =
                        pack_bf16_x8(b2.x, b2.y, b2.z, b2.w, b3.x, b3.y, b3.z, b3.w);
                } else {
                    const uint64_t base = out_row_off + static_cast<uint64_t>(v) * 16ULL;
                    out_bf16[base + 0ULL] = rmb::f32_to_bf16_rne(b0.x);
                    out_bf16[base + 1ULL] = rmb::f32_to_bf16_rne(b0.y);
                    out_bf16[base + 2ULL] = rmb::f32_to_bf16_rne(b0.z);
                    out_bf16[base + 3ULL] = rmb::f32_to_bf16_rne(b0.w);
                    out_bf16[base + 4ULL] = rmb::f32_to_bf16_rne(b1.x);
                    out_bf16[base + 5ULL] = rmb::f32_to_bf16_rne(b1.y);
                    out_bf16[base + 6ULL] = rmb::f32_to_bf16_rne(b1.z);
                    out_bf16[base + 7ULL] = rmb::f32_to_bf16_rne(b1.w);
                    out_bf16[base + 8ULL] = rmb::f32_to_bf16_rne(b2.x);
                    out_bf16[base + 9ULL] = rmb::f32_to_bf16_rne(b2.y);
                    out_bf16[base + 10ULL] = rmb::f32_to_bf16_rne(b2.z);
                    out_bf16[base + 11ULL] = rmb::f32_to_bf16_rne(b2.w);
                    out_bf16[base + 12ULL] = rmb::f32_to_bf16_rne(b3.x);
                    out_bf16[base + 13ULL] = rmb::f32_to_bf16_rne(b3.y);
                    out_bf16[base + 14ULL] = rmb::f32_to_bf16_rne(b3.z);
                    out_bf16[base + 15ULL] = rmb::f32_to_bf16_rne(b3.w);
                }
            }
        }
    }

    // Safe scalar tail loop for arbitrary non-aligned hidden_dim (1, 13, 65, 127, 193, ...)
    for (uint32_t d = tail_start + threadIdx.x; d < hidden_dim; d += blockDim.x) {
        float acc = 0.0f;
        if (global_table_rows > 0u) {
            for (uint32_t h = 0u; h < num_heads; ++h) {
                const uint64_t raw_key = hash_keys[key_row_off + h];
                const uint64_t seed =
                    (use_prehashed == 0u && head_seeds != nullptr) ? head_seeds[h] : 0ULL;
                const uint32_t global_row =
                    resolve_global_row(raw_key, seed, global_table_rows, use_prehashed);
                uint32_t local_row = 0u;
                if (!map_to_local_row(
                        global_row, shard_mode, shard_row_offset, shard_num_rows, local_row
                    )) {
                    continue;
                }
                const uint64_t row_byte_off =
                    static_cast<uint64_t>(local_row) * static_cast<uint64_t>(row_stride_bytes);

                if (dtype_mode == static_cast<uint32_t>(rmb::DtypeMode::BF16)) {
                    const uint64_t byte_pos = row_byte_off + static_cast<uint64_t>(d) * 2ULL;
                    const uint16_t raw = static_cast<uint16_t>(table_bytes[byte_pos]) |
                                         (static_cast<uint16_t>(table_bytes[byte_pos + 1ULL]) << 8);
                    acc += rmb::bf16_to_f32(raw);
                } else if (dtype_mode == static_cast<uint32_t>(rmb::DtypeMode::FP16)) {
                    const uint64_t byte_pos = row_byte_off + static_cast<uint64_t>(d) * 2ULL;
                    const uint16_t raw = static_cast<uint16_t>(table_bytes[byte_pos]) |
                                         (static_cast<uint16_t>(table_bytes[byte_pos + 1ULL]) << 8);
                    acc += rmb::fp16_to_f32(raw);
                } else if (dtype_mode == static_cast<uint32_t>(rmb::DtypeMode::FP8_FNUZ_E4M3)) {
                    acc += rmb::fp8_fnuz_e4m3_to_f32(table_bytes[row_byte_off + d]);
                } else {
                    acc += rmb::fp8_ocp_e4m3_to_f32(table_bytes[row_byte_off + d]);
                }
            }
        }
        out_bf16[out_row_off + d] = rmb::f32_to_bf16_rne(acc * gate);
    }
}
