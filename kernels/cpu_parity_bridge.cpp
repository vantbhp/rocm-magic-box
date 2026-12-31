// SPDX-License-Identifier: Apache-2.0
// Host CPU Numerical Parity Bridge sharing kernels/include/rmb_math_core.hpp
// Compiled with: -std=c++20 -O2 -ffp-contract=off -fno-fast-math -shared -fPIC
// Loaded by Python ctypes via src/rocm_box/verifier/parity_bridge.py.

#include "include/rmb_math_core.hpp"

#include <cstdint>
#include <vector>

namespace {

inline uint32_t resolve_global_row_cpu(
    uint64_t raw_key,
    uint64_t seed,
    uint32_t global_table_rows,
    uint32_t use_prehashed
) {
    const uint64_t hashed = (use_prehashed != 0u) ? raw_key : rmb::splitmix64(raw_key ^ seed);
    return static_cast<uint32_t>(hashed % static_cast<uint64_t>(global_table_rows));
}

inline bool map_to_local_row_cpu(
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

inline uint32_t load_u32_le(const uint8_t* ptr) {
    return static_cast<uint32_t>(ptr[0]) |
           (static_cast<uint32_t>(ptr[1]) << 8) |
           (static_cast<uint32_t>(ptr[2]) << 16) |
           (static_cast<uint32_t>(ptr[3]) << 24);
}

inline uint16_t load_u16_le(const uint8_t* ptr) {
    return static_cast<uint16_t>(ptr[0]) | (static_cast<uint16_t>(ptr[1]) << 8);
}

}  // namespace

extern "C" {

// -----------------------------------------------------------------------------
// Scalar codec & math verification exports
// -----------------------------------------------------------------------------

float rmb_fp8_ocp_to_f32(uint8_t raw) {
    return rmb::fp8_ocp_e4m3_to_f32(raw);
}

float rmb_fp8_fnuz_to_f32(uint8_t raw) {
    return rmb::fp8_fnuz_e4m3_to_f32(raw);
}

float rmb_bf16_to_f32(uint16_t raw) {
    return rmb::bf16_to_f32(raw);
}

uint16_t rmb_f32_to_bf16_rne(float x) {
    return rmb::f32_to_bf16_rne(x);
}

float rmb_fp16_to_f32(uint16_t raw) {
    return rmb::fp16_to_f32(raw);
}

float rmb_e8m0_to_f32(uint8_t scale) {
    return rmb::e8m0_to_f32(scale);
}

float rmb_e2m1_to_f32(uint32_t nibble) {
    return rmb::e2m1_to_f32_alu(nibble);
}

void rmb_mxfp4_unpack_8(uint32_t packed8, uint8_t e8m0_scale, float* out8) {
    float tmp[8];
    rmb::mxfp4_unpack_8_to_f32(packed8, e8m0_scale, tmp);
    for (int k = 0; k < 8; ++k) {
        out8[k] = tmp[k];
    }
}

uint32_t rmb_xcd_swizzle(uint32_t linear_id, uint32_t total_blocks, uint32_t num_xcds) {
    return rmb::xcd_swizzle(linear_id, total_blocks, num_xcds);
}

uint64_t rmb_splitmix64(uint64_t x) {
    return rmb::splitmix64(x);
}

float rmb_convex_blend_f32(float x1, float x2, float g) {
    return rmb::convex_blend_f32(x1, x2, g);
}

// -----------------------------------------------------------------------------
// Kernel numerical parity mirrors (exact algorithm as .hip kernels)
// -----------------------------------------------------------------------------

void rmb_cpu_engram_hbm_gather(
    const uint8_t* table_bytes,
    const uint64_t* hash_keys,
    const uint64_t* head_seeds,
    const float* gate_logits,
    uint16_t* out_bf16,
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
    (void)aligned_16;
    if (num_tokens == 0u || hidden_dim == 0u) {
        return;
    }

    const uint32_t eff_xcds = (num_xcds > 0u) ? num_xcds : 8u;
    for (uint32_t blk = 0u; blk < num_tokens; ++blk) {
        const uint32_t token_id = rmb::xcd_swizzle(blk, num_tokens, eff_xcds);
        if (token_id >= num_tokens) {
            continue;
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

        for (uint32_t d = 0u; d < hidden_dim; ++d) {
            float acc = 0.0f;
            if (global_table_rows > 0u) {
                for (uint32_t h = 0u; h < num_heads; ++h) {
                    const uint64_t raw_key = hash_keys[key_row_off + h];
                    const uint64_t seed =
                        (use_prehashed == 0u && head_seeds != nullptr) ? head_seeds[h] : 0ULL;
                    const uint32_t global_row =
                        resolve_global_row_cpu(raw_key, seed, global_table_rows, use_prehashed);
                    uint32_t local_row = 0u;
                    if (!map_to_local_row_cpu(
                            global_row, shard_mode, shard_row_offset, shard_num_rows, local_row
                        )) {
                        continue;
                    }
                    const uint64_t row_byte_off =
                        static_cast<uint64_t>(local_row) * static_cast<uint64_t>(row_stride_bytes);

                    if (dtype_mode == static_cast<uint32_t>(rmb::DtypeMode::BF16)) {
                        const uint16_t raw =
                            load_u16_le(table_bytes + row_byte_off + static_cast<uint64_t>(d) * 2ULL);
                        acc += rmb::bf16_to_f32(raw);
                    } else if (dtype_mode == static_cast<uint32_t>(rmb::DtypeMode::FP16)) {
                        const uint16_t raw =
                            load_u16_le(table_bytes + row_byte_off + static_cast<uint64_t>(d) * 2ULL);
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
}

void rmb_cpu_glm_loop_fused_pass_bf16(
    const uint16_t* h_loop1_bf16,
    const uint16_t* h_loop2_bf16,
    const uint16_t* gate_bf16,
    const uint16_t* rms_weight_bf16,
    const uint8_t* kv_reuse_mask,
    uint16_t* out_norm_bf16,
    uint16_t* kv_cache_bf16,
    uint32_t num_tokens,
    uint32_t hidden_dim,
    float eps,
    uint32_t aligned_16,
    uint32_t num_xcds
) {
    (void)aligned_16;
    if (num_tokens == 0u || hidden_dim == 0u) {
        return;
    }

    std::vector<float> blended(hidden_dim);
    const uint32_t eff_xcds = (num_xcds > 0u) ? num_xcds : 8u;

    for (uint32_t blk = 0u; blk < num_tokens; ++blk) {
        const uint32_t token_id = rmb::xcd_swizzle(blk, num_tokens, eff_xcds);
        if (token_id >= num_tokens) {
            continue;
        }

        const uint64_t row_off =
            static_cast<uint64_t>(token_id) * static_cast<uint64_t>(hidden_dim);
        const bool write_kv = (kv_cache_bf16 != nullptr) &&
                              (kv_reuse_mask == nullptr || kv_reuse_mask[token_id] == 0u);

        float sum_sq = 0.0f;
        for (uint32_t d = 0u; d < hidden_dim; ++d) {
            const float y = rmb::convex_blend_f32(
                rmb::bf16_to_f32(h_loop1_bf16[row_off + d]),
                rmb::bf16_to_f32(h_loop2_bf16[row_off + d]),
                rmb::bf16_to_f32(gate_bf16[row_off + d])
            );
            blended[d] = y;
            sum_sq += y * y;
        }

        const float inv_rms =
            rmb::rmb_rsqrtf(sum_sq / static_cast<float>(hidden_dim) + eps);

        for (uint32_t d = 0u; d < hidden_dim; ++d) {
            const float w = rmb::bf16_to_f32(rms_weight_bf16[d]);
            const uint16_t out_val = rmb::f32_to_bf16_rne((blended[d] * inv_rms) * w);
            out_norm_bf16[row_off + d] = out_val;
            if (write_kv) {
                kv_cache_bf16[row_off + d] = out_val;
            }
        }
    }
}

void rmb_cpu_glm_loop_fused_pass_mxfp4(
    const uint16_t* h_loop1_bf16,
    const uint8_t* h_loop2_fp4,
    const uint8_t* h_loop2_scales,
    const uint16_t* gate_bf16,
    const uint16_t* rms_weight_bf16,
    const uint8_t* kv_reuse_mask,
    uint16_t* out_norm_bf16,
    uint16_t* kv_cache_bf16,
    uint32_t num_tokens,
    uint32_t hidden_dim,
    uint32_t fp4_row_stride_bytes,
    uint32_t scale_row_stride,
    float eps,
    uint32_t aligned_16,
    uint32_t num_xcds
) {
    (void)aligned_16;
    if (num_tokens == 0u || hidden_dim == 0u) {
        return;
    }

    std::vector<float> blended(hidden_dim);
    const uint32_t eff_xcds = (num_xcds > 0u) ? num_xcds : 8u;

    for (uint32_t blk = 0u; blk < num_tokens; ++blk) {
        const uint32_t token_id = rmb::xcd_swizzle(blk, num_tokens, eff_xcds);
        if (token_id >= num_tokens) {
            continue;
        }

        const uint64_t row_off =
            static_cast<uint64_t>(token_id) * static_cast<uint64_t>(hidden_dim);
        const uint64_t fp4_row_off =
            static_cast<uint64_t>(token_id) * static_cast<uint64_t>(fp4_row_stride_bytes);
        const uint64_t scale_row_off =
            static_cast<uint64_t>(token_id) * static_cast<uint64_t>(scale_row_stride);
        const bool write_kv = (kv_cache_bf16 != nullptr) &&
                              (kv_reuse_mask == nullptr || kv_reuse_mask[token_id] == 0u);

        float sum_sq = 0.0f;
        const uint32_t num_groups8 = hidden_dim >> 3;
        const uint32_t tail_start = num_groups8 << 3;

        for (uint32_t g8 = 0u; g8 < num_groups8; ++g8) {
            const uint32_t d_base = g8 << 3;
            const uint32_t packed8 = load_u32_le(h_loop2_fp4 + fp4_row_off + (d_base >> 1));
            const uint8_t scale_byte = h_loop2_scales[scale_row_off + (d_base >> 5)];
            float unpacked[8];
            rmb::mxfp4_unpack_8_to_f32(packed8, scale_byte, unpacked);
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t d = d_base + k;
                const float y = rmb::convex_blend_f32(
                    rmb::bf16_to_f32(h_loop1_bf16[row_off + d]),
                    unpacked[k],
                    rmb::bf16_to_f32(gate_bf16[row_off + d])
                );
                blended[d] = y;
                sum_sq += y * y;
            }
        }

        for (uint32_t d = tail_start; d < hidden_dim; ++d) {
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
            blended[d] = y;
            sum_sq += y * y;
        }

        const float inv_rms =
            rmb::rmb_rsqrtf(sum_sq / static_cast<float>(hidden_dim) + eps);

        for (uint32_t d = 0u; d < hidden_dim; ++d) {
            const float w = rmb::bf16_to_f32(rms_weight_bf16[d]);
            const uint16_t out_val = rmb::f32_to_bf16_rne((blended[d] * inv_rms) * w);
            out_norm_bf16[row_off + d] = out_val;
            if (write_kv) {
                kv_cache_bf16[row_off + d] = out_val;
            }
        }
    }
}

}  // extern "C"
