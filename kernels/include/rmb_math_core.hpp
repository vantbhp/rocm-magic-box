// SPDX-License-Identifier: Apache-2.0
// Single-source portable math core shared by:
//   1. AMD Instinct HIP kernels (gfx942 CDNA3 & gfx950 CDNA4 via amdclang++ -x hip)
//   2. Host CPU numerical parity library (clang++ -x c++ -shared -fPIC)
//
// Compile both GPU and CPU targets with `-ffp-contract=off -fno-fast-math`
// to guarantee deterministic IEEE-754 rounding and zero silent precision drift.

#pragma once

#include <cmath>
#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#include <hip/hip_runtime.h>
#define RMB_HD __host__ __device__ __forceinline__
#else
#define RMB_HD inline
#endif

namespace rmb {

enum class Fp8Format : uint32_t {
    OCP_E4M3 = 0u,   // gfx950 native / HF OCP: bias=7, max=448, NaN=0x7F/0xFF, signed zero
    FNUZ_E4M3 = 1u,  // gfx942 native:          bias=8, max=240, NaN=0x80, unsigned zero only
};

enum class DtypeMode : uint32_t {
    BF16 = 0u,
    FP8_OCP_E4M3 = 1u,
    FP8_FNUZ_E4M3 = 2u,
    FP16 = 3u,
};

enum class GateMode : uint32_t {
    NONE = 0u,
    SILU = 1u,
    SIGMOID = 2u,
};

enum class ShardMode : uint32_t {
    COLUMN = 0u,  // Default: hidden-dim sharded (D/4 per TP rank), zero wasted lanes
    ROW = 1u,     // Fallback: row-sharded across TP ranks with out-of-range zero masking
};

RMB_HD uint32_t f32_to_u32(float x) {
    uint32_t bits = 0u;
    __builtin_memcpy(&bits, &x, sizeof(bits));
    return bits;
}

RMB_HD float u32_to_f32(uint32_t bits) {
    float x = 0.0f;
    __builtin_memcpy(&x, &bits, sizeof(x));
    return x;
}

RMB_HD float rmb_rsqrtf(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(x);
#else
    return 1.0f / __builtin_sqrtf(x);
#endif
}

RMB_HD float rmb_expf(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return expf(x);
#else
    return __builtin_expf(x);
#endif
}

RMB_HD float rmb_fmaf(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return fmaf(a, b, c);
#else
    return __builtin_fmaf(a, b, c);
#endif
}

// -----------------------------------------------------------------------------
// BF16 & FP16 bit-exact codecs (zero LUT, zero scratch)
// -----------------------------------------------------------------------------

RMB_HD float bf16_to_f32(uint16_t raw) {
    return u32_to_f32(static_cast<uint32_t>(raw) << 16);
}

RMB_HD uint16_t f32_to_bf16_rne(float x) {
    uint32_t bits = f32_to_u32(x);
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    // Preserve NaN with quiet bit set so sNaN never collapses to Inf
    if (abs_bits > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    // Round-to-nearest-even (IEEE-754)
    uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    bits += rounding_bias;
    return static_cast<uint16_t>(bits >> 16);
}

RMB_HD float fp16_to_f32(uint16_t raw) {
    uint32_t sign = static_cast<uint32_t>(raw & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(raw) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(raw) & 0x3FFu;
    uint32_t out_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            // Subnormal FP16 -> normalized FP32
            uint32_t shift = 0u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                ++shift;
            }
            mant &= 0x3FFu;
            uint32_t f32_exp = (127u - 14u - shift) << 23;
            out_bits = sign | f32_exp | (mant << 13);
        }
    } else if (exp == 31u) {
        if (mant == 0u) {
            out_bits = sign | 0x7F800000u;
        } else {
            out_bits = sign | 0x7FC00000u | (mant << 13);
        }
    } else {
        uint32_t f32_exp = (exp + (127u - 15u)) << 23;
        out_bits = sign | f32_exp | (mant << 13);
    }
    return u32_to_f32(out_bits);
}

// -----------------------------------------------------------------------------
// Dual-flavor FP8 codecs: OCP E4M3 (gfx950) vs FNUZ E4M3 (gfx942)
// Explicit parameterization prevents the silent 2x magnitude bug across CDNA3/4.
// -----------------------------------------------------------------------------

RMB_HD float fp8_ocp_e4m3_to_f32(uint8_t raw) {
    uint32_t sign = static_cast<uint32_t>(raw & 0x80u) << 24;
    uint32_t exp = (static_cast<uint32_t>(raw) >> 3) & 0x0Fu;
    uint32_t mant = static_cast<uint32_t>(raw) & 0x07u;

    // OCP E4M3: only 0x7F and 0xFF are NaN (no Inf)
    if (exp == 0x0Fu && mant == 0x07u) {
        return u32_to_f32(sign | 0x7FC00000u);
    }
    if (exp == 0u) {
        if (mant == 0u) {
            return u32_to_f32(sign);
        }
        // Subnormal: mant * 2^-9
        uint32_t shift = 0u;
        while ((mant & 0x08u) == 0u) {
            mant <<= 1;
            ++shift;
        }
        mant &= 0x07u;
        uint32_t f32_exp = (127u - 6u - shift) << 23;
        return u32_to_f32(sign | f32_exp | (mant << 20));
    }
    uint32_t f32_exp = (exp + (127u - 7u)) << 23;
    return u32_to_f32(sign | f32_exp | (mant << 20));
}

RMB_HD float fp8_fnuz_e4m3_to_f32(uint8_t raw) {
    // FNUZ E4M3: 0x80 is the sole NaN encoding; 0x00 is +0.0 (no -0.0, no Inf)
    if (raw == 0x80u) {
        return u32_to_f32(0x7FC00000u);
    }
    if (raw == 0x00u) {
        return 0.0f;
    }
    uint32_t sign = static_cast<uint32_t>(raw & 0x80u) << 24;
    uint32_t exp = (static_cast<uint32_t>(raw) >> 3) & 0x0Fu;
    uint32_t mant = static_cast<uint32_t>(raw) & 0x07u;
    if (exp == 0u) {
        // Subnormal: mant * 2^-10 (bias=8)
        uint32_t shift = 0u;
        while ((mant & 0x08u) == 0u) {
            mant <<= 1;
            ++shift;
        }
        mant &= 0x07u;
        uint32_t f32_exp = (127u - 7u - shift) << 23;
        return u32_to_f32(sign | f32_exp | (mant << 20));
    }
    uint32_t f32_exp = (exp + (127u - 8u)) << 23;
    return u32_to_f32(sign | f32_exp | (mant << 20));
}

// -----------------------------------------------------------------------------
// OCP MXFP4 (E2M1 + E8M0, block size = 32)
// Zero-LUT ALU on gfx942 & CPU; native hardware builtin on gfx950.
// -----------------------------------------------------------------------------

RMB_HD float e8m0_to_f32(uint8_t scale) {
    if (scale == 0xFFu) {
        return u32_to_f32(0x7FC00000u);  // Quiet NaN (poisons entire 32-elem block)
    }
    if (scale == 0x00u) {
        return u32_to_f32(0x00400000u);  // Exact 2^-127 IEEE-754 FP32 subnormal
    }
    return u32_to_f32(static_cast<uint32_t>(scale) << 23);
}

RMB_HD float e2m1_to_f32_alu(uint32_t nibble) {
    uint32_t sign = (nibble & 0x8u) << 28;
    uint32_t mag = nibble & 0x7u;
    uint32_t norm = ((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22);
    uint32_t bits = (mag == 0u) ? 0u : ((mag == 1u) ? 0x3F000000u : norm);
    return u32_to_f32(bits | sign);
}

RMB_HD void mxfp4_unpack_8_to_f32(uint32_t packed8, uint8_t e8m0_scale, float out[8]) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
    if (e8m0_scale == 0xFFu) {
        const float qnan = u32_to_f32(0x7FC00000u);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            out[k] = qnan;
        }
        return;
    }
    if (e8m0_scale == 0x00u) {
        // Explicit subnormal 2^-127 handling so OCP MX v1.0 matches bit-exact
        const float sub_scale = u32_to_f32(0x00400000u);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            out[k] = e2m1_to_f32_alu((packed8 >> (4 * k)) & 0xFu) * sub_scale;
        }
        return;
    }
    // Native CDNA4 gfx950 hardware FP4->FP32 scaled conversion (compile-time nibble_sel 0..3)
    const float scale_f32 = u32_to_f32(static_cast<uint32_t>(e8m0_scale) << 23);
    using f32x2 = float __attribute__((ext_vector_type(2)));
    f32x2 p0 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(packed8, scale_f32, 0);
    f32x2 p1 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(packed8, scale_f32, 1);
    f32x2 p2 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(packed8, scale_f32, 2);
    f32x2 p3 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(packed8, scale_f32, 3);
    out[0] = p0[0];
    out[1] = p0[1];
    out[2] = p1[0];
    out[3] = p1[1];
    out[4] = p2[0];
    out[5] = p2[1];
    out[6] = p3[0];
    out[7] = p3[1];
#else
    const float scale_f32 = e8m0_to_f32(e8m0_scale);
    if (e8m0_scale == 0xFFu) {
        // Explicit qNaN propagation even when E2M1 nibble is +/-0.0
        for (int k = 0; k < 8; ++k) {
            out[k] = scale_f32;
        }
        return;
    }
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (int k = 0; k < 8; ++k) {
        out[k] = e2m1_to_f32_alu((packed8 >> (4 * k)) & 0xFu) * scale_f32;
    }
#endif
}

// -----------------------------------------------------------------------------
// Activations, cancellation-safe convex blend, SplitMix64 & XCD swizzle
// -----------------------------------------------------------------------------

RMB_HD float sigmoid_f32(float x) {
    // Overflow-safe sigmoid for extreme outliers (e.g. +/-1e4)
    if (x >= 0.0f) {
        float ez = rmb_expf(-x);
        return 1.0f / (1.0f + ez);
    }
    float ez = rmb_expf(x);
    return ez / (1.0f + ez);
}

RMB_HD float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

RMB_HD float convex_blend_f32(float x1, float x2, float g) {
    // Cancellation-safe: avoids x1 + g * (x2 - x1) catastrophic precision loss
    // when g == 1.0, x1 == +/-1e4, x2 == 1e-6.
    const float one_minus_g = 1.0f - g;
    return rmb_fmaf(g, x2, one_minus_g * x1);
}

RMB_HD uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

RMB_HD uint32_t xcd_swizzle(uint32_t linear_id, uint32_t total_blocks, uint32_t num_xcds = 8u) {
    if (num_xcds <= 1u || total_blocks <= num_xcds) {
        return linear_id;
    }
    uint32_t q = total_blocks / num_xcds;
    uint32_t r = total_blocks % num_xcds;
    uint32_t xcd = linear_id % num_xcds;
    uint32_t local = linear_id / num_xcds;
    uint32_t prefix = xcd * q + (xcd < r ? xcd : r);
    return prefix + local;
}

}  // namespace rmb
