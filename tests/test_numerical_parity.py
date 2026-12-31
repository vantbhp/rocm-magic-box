# SPDX-License-Identifier: Apache-2.0
"""Gate-1 Host CPU Numerical Parity Verification against Independent FP64 Reference Oracle.

Compiles and loads the real `librmb_cpu_parity.{dylib,so}` (sharing `kernels/include/rmb_math_core.hpp`)
and verifies:
  1. Exhaustive bit-exact (0 ULP) scalar codecs: OCP E4M3, FNUZ E4M3, E2M1 x E8M0, BF16 RNE, FP16.
  2. Exact XCD swizzle bijection across arbitrary block counts.
  3. `engram_hbm_gather` (column & row TP=4 sharding, all 4 dtypes, all 3 gates, extreme outliers,
     non-aligned shapes up to D=5120).
  4. `glm_loop_fused_pass_bf16` and `glm_loop_fused_pass_mxfp4` (cancellation-safe convex blend,
     zero-variance stability, bit-exact KV reuse masking, E8M0=0xFF NaN poisoning & E8M0=0x00
     2^-127 subnormal, non-aligned shapes up to D=6144) within <= 1 BF16 ULP of FP64 oracle.
"""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest
from numpy.typing import NDArray

from rocm_box.verifier.parity_bridge import (
    DtypeMode,
    GateMode,
    ParityBridge,
    ShardMode,
    get_parity_bridge,
)

# -----------------------------------------------------------------------------
# Independent Pure-Python / NumPy FP64 Reference Oracle (Zero shared C++ code!)
# -----------------------------------------------------------------------------


def _f32_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def _bits_to_f32(bits: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0])


def _ref_fp8_ocp_e4m3(raw: int) -> float:
    sign = -1.0 if (raw & 0x80) else 1.0
    exp = (raw >> 3) & 0x0F
    mant = raw & 0x07
    if exp == 0x0F and mant == 0x07:
        return math.nan
    if exp == 0:
        if mant == 0:
            return math.copysign(0.0, sign)
        return sign * float(mant) * (2.0**-9)
    return sign * (1.0 + float(mant) / 8.0) * (2.0 ** (exp - 7))


def _ref_fp8_fnuz_e4m3(raw: int) -> float:
    if raw == 0x80:
        return math.nan
    if raw == 0x00:
        return 0.0
    sign = -1.0 if (raw & 0x80) else 1.0
    exp = (raw >> 3) & 0x0F
    mant = raw & 0x07
    if exp == 0:
        return sign * float(mant) * (2.0**-10)
    return sign * (1.0 + float(mant) / 8.0) * (2.0 ** (exp - 8))


def _ref_e2m1(nibble: int) -> float:
    table = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    val = table[nibble & 0x7]
    return -val if (nibble & 0x8) else val


def _ref_e8m0(scale: int) -> float:
    if scale == 0xFF:
        return math.nan
    if scale == 0x00:
        return 2.0**-127
    return 2.0 ** (scale - 127)


def _ref_bf16_to_f64(arr_u16: NDArray[np.uint16]) -> NDArray[np.float64]:
    bits = arr_u16.astype(np.uint32) << np.uint32(16)
    return bits.view(np.float32).astype(np.float64)


def _ref_f64_to_bf16_rne(arr_f64: NDArray[np.float64]) -> NDArray[np.uint16]:
    f32 = arr_f64.astype(np.float32)
    bits = f32.view(np.uint32).copy()
    is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding_bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    rounded = ((bits + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    nan_bits = ((bits >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_bits, rounded)


def _ref_splitmix64(x: int) -> int:
    mask = 0xFFFFFFFFFFFFFFFF
    z = (x + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return (z ^ (z >> 31)) & mask


def _bf16_max_ulp_diff(actual_u16: NDArray[np.uint16], expected_u16: NDArray[np.uint16]) -> int:
    """Compute exact maximum IEEE-754 BF16 ULP distance between two uint16 BF16 arrays."""
    assert actual_u16.shape == expected_u16.shape
    a = actual_u16.ravel()
    b = expected_u16.ravel()

    a_nan = (a & np.uint16(0x7FFF)) > np.uint16(0x7F80)
    b_nan = (b & np.uint16(0x7FFF)) > np.uint16(0x7F80)
    assert np.array_equal(a_nan, b_nan), "NaN mask mismatch between actual and expected BF16"

    valid = ~a_nan
    if not np.any(valid):
        return 0

    av = a[valid].astype(np.int32)
    bv = b[valid].astype(np.int32)
    a_ord = np.where((av & 0x8000) != 0, 0x8000 - av, av)
    b_ord = np.where((bv & 0x8000) != 0, 0x8000 - bv, bv)
    return int(np.max(np.abs(a_ord - b_ord)))


def _ref_engram_gather_fp64(
    table_bytes: NDArray[np.uint8],
    hash_keys: NDArray[np.uint64],
    *,
    hidden_dim: int,
    global_table_rows: int,
    dtype_mode: DtypeMode,
    gate_mode: GateMode,
    shard_mode: ShardMode = ShardMode.COLUMN,
    shard_row_offset: int = 0,
    head_seeds: NDArray[np.uint64] | None = None,
    gate_logits: NDArray[np.float32] | None = None,
    use_prehashed: bool = False,
) -> NDArray[np.uint16]:
    shard_num_rows = int(table_bytes.shape[0])
    num_tokens, num_heads = int(hash_keys.shape[0]), int(hash_keys.shape[1])

    # Pre-decode full shard table in FP64
    if dtype_mode == DtypeMode.BF16:
        raw_u16 = table_bytes[:, : hidden_dim * 2].copy().view(np.uint16).reshape(shard_num_rows, hidden_dim)
        table_f64 = _ref_bf16_to_f64(raw_u16)
    elif dtype_mode == DtypeMode.FP16:
        raw_f16 = table_bytes[:, : hidden_dim * 2].copy().view(np.float16).reshape(shard_num_rows, hidden_dim)
        table_f64 = raw_f16.astype(np.float64)
    elif dtype_mode == DtypeMode.FP8_OCP_E4M3:
        lut = np.array([_ref_fp8_ocp_e4m3(i) for i in range(256)], dtype=np.float64)
        table_f64 = lut[table_bytes[:, :hidden_dim]]
    else:
        lut = np.array([_ref_fp8_fnuz_e4m3(i) for i in range(256)], dtype=np.float64)
        table_f64 = lut[table_bytes[:, :hidden_dim]]

    out_f64 = np.zeros((num_tokens, hidden_dim), dtype=np.float64)
    for t in range(num_tokens):
        acc = np.zeros(hidden_dim, dtype=np.float64)
        for h in range(num_heads):
            raw_key = int(hash_keys[t, h])
            if use_prehashed:
                g_row = raw_key % global_table_rows
            else:
                seed = int(head_seeds[h]) if head_seeds is not None else 0
                g_row = _ref_splitmix64(raw_key ^ seed) % global_table_rows

            if shard_mode == ShardMode.ROW:
                if not (shard_row_offset <= g_row < shard_row_offset + shard_num_rows):
                    continue
                local_row = g_row - shard_row_offset
            else:
                if g_row >= shard_num_rows:
                    continue
                local_row = g_row
            acc += table_f64[local_row]

        gate = 1.0
        if gate_mode == GateMode.SILU and gate_logits is not None:
            x = float(gate_logits[t])
            sig = (1.0 / (1.0 + math.exp(-x))) if x >= 0.0 else (math.exp(x) / (1.0 + math.exp(x)))
            gate = x * sig
        elif gate_mode == GateMode.SIGMOID and gate_logits is not None:
            x = float(gate_logits[t])
            gate = (1.0 / (1.0 + math.exp(-x))) if x >= 0.0 else (math.exp(x) / (1.0 + math.exp(x)))
        out_f64[t] = acc * gate

    return _ref_f64_to_bf16_rne(out_f64)


def _ref_glm_loop_fp64(
    h1_bf16: NDArray[np.uint16],
    h2_f64: NDArray[np.float64],
    gate_bf16: NDArray[np.uint16],
    rms_weight_bf16: NDArray[np.uint16],
    eps: float = 1e-6,
) -> NDArray[np.uint16]:
    x1 = _ref_bf16_to_f64(h1_bf16)
    g = _ref_bf16_to_f64(gate_bf16)
    w = _ref_bf16_to_f64(rms_weight_bf16)
    y = (1.0 - g) * x1 + g * h2_f64
    mean_sq = np.mean(y * y, axis=1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(mean_sq + float(eps))
    out = (y * inv_rms) * w[np.newaxis, :]
    return _ref_f64_to_bf16_rne(out)


def _decode_mxfp4_matrix_fp64(
    fp4_bytes: NDArray[np.uint8],
    scales: NDArray[np.uint8],
    hidden_dim: int,
) -> NDArray[np.float64]:
    num_tokens = int(fp4_bytes.shape[0])
    e2m1_lut = np.array([_ref_e2m1(n) for n in range(16)], dtype=np.float64)
    e8m0_lut = np.array([_ref_e8m0(s) for s in range(256)], dtype=np.float64)
    out = np.empty((num_tokens, hidden_dim), dtype=np.float64)

    for t in range(num_tokens):
        for d in range(hidden_dim):
            byte_val = int(fp4_bytes[t, d >> 1])
            nibble = (byte_val >> 4) & 0xF if (d & 1) else (byte_val & 0xF)
            scale_byte = int(scales[t, d >> 5])
            if scale_byte == 0xFF:
                out[t, d] = math.nan
            else:
                out[t, d] = e2m1_lut[nibble] * e8m0_lut[scale_byte]
    return out


@pytest.fixture(scope="module")
def bridge() -> ParityBridge:
    return get_parity_bridge()


# -----------------------------------------------------------------------------
# 1. Exhaustive Bit-Exact (0 ULP) Scalar Codecs
# -----------------------------------------------------------------------------


def test_fp8_ocp_and_fnuz_exhaustive_bit_exact(bridge: ParityBridge) -> None:
    for raw in range(256):
        got_ocp = bridge.fp8_ocp_to_f32(raw)
        ref_ocp = _ref_fp8_ocp_e4m3(raw)
        if math.isnan(ref_ocp):
            assert math.isnan(got_ocp), f"OCP 0x{raw:02X} expected NaN, got {got_ocp}"
        else:
            assert _f32_bits(got_ocp) == _f32_bits(ref_ocp), (
                f"OCP 0x{raw:02X}: got {got_ocp} (0x{_f32_bits(got_ocp):08X}), "
                f"ref {ref_ocp} (0x{_f32_bits(ref_ocp):08X})"
            )

        got_fnuz = bridge.fp8_fnuz_to_f32(raw)
        ref_fnuz = _ref_fp8_fnuz_e4m3(raw)
        if math.isnan(ref_fnuz):
            assert math.isnan(got_fnuz), f"FNUZ 0x{raw:02X} expected NaN, got {got_fnuz}"
        else:
            assert _f32_bits(got_fnuz) == _f32_bits(ref_fnuz), (
                f"FNUZ 0x{raw:02X}: got {got_fnuz} (0x{_f32_bits(got_fnuz):08X}), "
                f"ref {ref_fnuz} (0x{_f32_bits(ref_fnuz):08X})"
            )

    # Guard against silent 2x CDNA3/CDNA4 FP8 magnitude mismatch bug
    assert bridge.fp8_ocp_to_f32(0x38) == 1.0
    assert bridge.fp8_fnuz_to_f32(0x38) == 0.5
    assert bridge.fp8_ocp_to_f32(0x7E) == 448.0
    assert bridge.fp8_fnuz_to_f32(0x7F) == 240.0
    assert _f32_bits(bridge.fp8_ocp_to_f32(0x80)) == 0x80000000  # signed -0.0
    assert math.isnan(bridge.fp8_fnuz_to_f32(0x80))  # sole FNUZ NaN


def test_mxfp4_e2m1_x_e8m0_exhaustive_edge_cases(bridge: ParityBridge) -> None:
    edge_scales = (0x00, 0x01, 0x02, 0x7E, 0x7F, 0x80, 0xFE, 0xFF)
    for nibble in range(16):
        assert _f32_bits(bridge.e2m1_to_f32(nibble)) == _f32_bits(_ref_e2m1(nibble))

    for scale in edge_scales:
        got_s = bridge.e8m0_to_f32(scale)
        ref_s = _ref_e8m0(scale)
        if math.isnan(ref_s):
            assert math.isnan(got_s)
        else:
            assert _f32_bits(got_s) == _f32_bits(ref_s)

        # Pack nibbles 0..7 and 8..15 into two 32-bit words and test mxfp4_unpack_8
        for group_base in (0, 8):
            packed8 = 0
            for k in range(8):
                packed8 |= ((group_base + k) & 0xF) << (4 * k)
            unpacked = bridge.mxfp4_unpack_8(packed8, scale)
            assert unpacked.shape == (8,)
            for k in range(8):
                nib = group_base + k
                if scale == 0xFF:
                    # Must poison ENTIRE block to qNaN even when E2M1 nibble is +/-0.0
                    assert math.isnan(float(unpacked[k])), f"scale=0xFF nibble={nib} must be NaN"
                else:
                    with np.errstate(over="ignore"):
                        ref_val = float(
                            np.multiply(
                                np.float32(_ref_e2m1(nib)),
                                np.float32(ref_s),
                                dtype=np.float32,
                            )
                        )
                    assert _f32_bits(float(unpacked[k])) == _f32_bits(ref_val), (
                        f"scale=0x{scale:02X} nibble={nib}: got {unpacked[k]}, ref {ref_val}"
                    )


def test_bf16_rne_ties_specials_and_fp16_exhaustive(bridge: ParityBridge) -> None:
    # Exact tie-to-even checks around 1.0 (0x3F800000):
    # LSB even (0x3F80) + exact halfway 0x00008000 -> rounds DOWN to even 0x3F80
    assert bridge.f32_to_bf16_rne(_bits_to_f32(0x3F808000)) == 0x3F80
    # LSB even (0x3F80) + just above halfway 0x00008001 -> rounds UP to 0x3F81
    assert bridge.f32_to_bf16_rne(_bits_to_f32(0x3F808001)) == 0x3F81
    # LSB odd (0x3F81) + exact halfway 0x00008000 -> rounds UP to even 0x3F82
    assert bridge.f32_to_bf16_rne(_bits_to_f32(0x3F818000)) == 0x3F82
    # Negative -0.0 preservation
    assert bridge.f32_to_bf16_rne(-0.0) == 0x8000
    assert bridge.f32_to_bf16_rne(0.0) == 0x0000
    # +/-Inf preservation
    assert bridge.f32_to_bf16_rne(math.inf) == 0x7F80
    assert bridge.f32_to_bf16_rne(-math.inf) == 0xFF80
    # qNaN and sNaN quiet-bit preservation (must NEVER collapse to Inf!)
    qnan_bf16 = bridge.f32_to_bf16_rne(_bits_to_f32(0x7FC00000))
    assert (qnan_bf16 & 0x7FFF) > 0x7F80
    snan_bf16 = bridge.f32_to_bf16_rne(_bits_to_f32(0x7F800001))
    assert (snan_bf16 & 0x7FFF) > 0x7F80 and (snan_bf16 & 0x0040) != 0

    # Round-trip all non-NaN BF16 bit patterns (0..65535)
    for raw in range(65536):
        f32 = bridge.bf16_to_f32(raw)
        if (raw & 0x7FFF) > 0x7F80:
            assert math.isnan(f32)
        else:
            assert _f32_bits(f32) == (raw << 16)
            assert bridge.f32_to_bf16_rne(f32) == raw

    # Exhaustive 65,536-value FP16 decode verification against NumPy float16
    all_u16 = np.arange(65536, dtype=np.uint16)
    with np.errstate(invalid="ignore"):
        ref_f32 = all_u16.view(np.float16).astype(np.float32)
    for raw in range(65536):
        got = bridge.fp16_to_f32(raw)
        expected = float(ref_f32[raw])
        if math.isnan(expected):
            assert math.isnan(got)
        else:
            assert _f32_bits(got) == _f32_bits(expected), f"FP16 0x{raw:04X}: got {got}, ref {expected}"


# -----------------------------------------------------------------------------
# 2. XCD Swizzle Exact Bijection
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("total_blocks", [1, 2, 7, 8, 9, 13, 65, 127, 193, 1024])
def test_xcd_swizzle_bijection(bridge: ParityBridge, total_blocks: int) -> None:
    mapped = [bridge.xcd_swizzle(i, total_blocks, 8) for i in range(total_blocks)]
    assert len(mapped) == total_blocks
    assert sorted(mapped) == list(range(total_blocks))


# -----------------------------------------------------------------------------
# 3. Engram HBM Gather Parity (Sharding, All Dtypes, All Gates, Outliers, Odd Shapes)
# -----------------------------------------------------------------------------


def _make_random_table(
    rng: np.random.Generator,
    rows: int,
    hidden_dim: int,
    dtype_mode: DtypeMode,
    *,
    inject_outliers: bool = False,
) -> NDArray[np.uint8]:
    elem_bytes = 2 if dtype_mode in (DtypeMode.BF16, DtypeMode.FP16) else 1
    stride = ((hidden_dim * elem_bytes + 15) // 16) * 16
    table = np.zeros((rows, stride), dtype=np.uint8)

    if dtype_mode == DtypeMode.BF16:
        vals = rng.normal(0.0, 2.0, size=(rows, hidden_dim)).astype(np.float64)
        if inject_outliers and hidden_dim >= 2:
            vals[:, 0] = 1e4
            vals[:, 1] = -1e-6
        bf16 = _ref_f64_to_bf16_rne(vals)
        table[:, : hidden_dim * 2] = bf16.view(np.uint8).reshape(rows, hidden_dim * 2)
    elif dtype_mode == DtypeMode.FP16:
        vals = rng.normal(0.0, 2.0, size=(rows, hidden_dim)).astype(np.float16)
        if inject_outliers and hidden_dim >= 2:
            vals[:, 0] = np.float16(1e4)
            vals[:, 1] = np.float16(-1e-4)
        table[:, : hidden_dim * 2] = vals.view(np.uint8).reshape(rows, hidden_dim * 2)
    elif dtype_mode == DtypeMode.FP8_OCP_E4M3:
        # Exclude OCP NaN encodings (0x7F, 0xFF)
        valid = np.array([b for b in range(256) if b not in (0x7F, 0xFF)], dtype=np.uint8)
        table[:, :hidden_dim] = rng.choice(valid, size=(rows, hidden_dim))
    else:
        # Exclude FNUZ NaN encoding (0x80)
        valid = np.array([b for b in range(256) if b != 0x80], dtype=np.uint8)
        table[:, :hidden_dim] = rng.choice(valid, size=(rows, hidden_dim))

    return table


@pytest.mark.parametrize(
    "dtype_mode",
    [DtypeMode.BF16, DtypeMode.FP8_OCP_E4M3, DtypeMode.FP8_FNUZ_E4M3, DtypeMode.FP16],
)
@pytest.mark.parametrize("gate_mode", [GateMode.NONE, GateMode.SILU, GateMode.SIGMOID])
@pytest.mark.parametrize("use_prehashed", [False, True])
def test_engram_all_dtypes_and_gates_with_outliers(
    bridge: ParityBridge,
    dtype_mode: DtypeMode,
    gate_mode: GateMode,
    use_prehashed: bool,
) -> None:
    rng = np.random.default_rng(100 + int(dtype_mode) * 10 + int(gate_mode))
    num_tokens, hidden_dim, num_heads, global_rows = 7, 193, 4, 64
    table = _make_random_table(rng, global_rows, hidden_dim, dtype_mode, inject_outliers=True)
    keys = rng.integers(0, 1 << 60, size=(num_tokens, num_heads), dtype=np.uint64)
    seeds = rng.integers(0, 1 << 60, size=(num_heads,), dtype=np.uint64)
    # Include extreme outlier logits (+/-1e4, +/-1e-6) to verify overflow-safe sigmoid/silu
    logits = np.array([1e4, -1e4, 1e-6, -1e-6, 0.0, 2.5, -3.25], dtype=np.float32)

    got = bridge.engram_hbm_gather(
        table,
        keys,
        hidden_dim=hidden_dim,
        global_table_rows=global_rows,
        dtype_mode=dtype_mode,
        gate_mode=gate_mode,
        shard_mode=ShardMode.COLUMN,
        head_seeds=None if use_prehashed else seeds,
        gate_logits=None if gate_mode == GateMode.NONE else logits,
        use_prehashed=use_prehashed,
    )
    ref = _ref_engram_gather_fp64(
        table,
        keys,
        hidden_dim=hidden_dim,
        global_table_rows=global_rows,
        dtype_mode=dtype_mode,
        gate_mode=gate_mode,
        shard_mode=ShardMode.COLUMN,
        head_seeds=None if use_prehashed else seeds,
        gate_logits=None if gate_mode == GateMode.NONE else logits,
        use_prehashed=use_prehashed,
    )
    assert _bf16_max_ulp_diff(got, ref) <= 1


@pytest.mark.parametrize("num_tokens", [1, 7, 13])
@pytest.mark.parametrize("hidden_dim", [1, 13, 31, 63, 65, 127, 193, 1280, 5120])
def test_engram_non_aligned_and_production_shapes(
    bridge: ParityBridge, num_tokens: int, hidden_dim: int
) -> None:
    rng = np.random.default_rng(7000 + num_tokens * 31 + hidden_dim)
    num_heads, global_rows = 3, 32
    table = _make_random_table(rng, global_rows, hidden_dim, DtypeMode.BF16)
    keys = rng.integers(0, 1 << 50, size=(num_tokens, num_heads), dtype=np.uint64)
    seeds = np.array([0x1111, 0x2222, 0x3333], dtype=np.uint64)
    logits = rng.normal(0.0, 2.0, size=(num_tokens,)).astype(np.float32)

    got = bridge.engram_hbm_gather(
        table,
        keys,
        hidden_dim=hidden_dim,
        global_table_rows=global_rows,
        dtype_mode=DtypeMode.BF16,
        gate_mode=GateMode.SILU,
        head_seeds=seeds,
        gate_logits=logits,
    )
    ref = _ref_engram_gather_fp64(
        table,
        keys,
        hidden_dim=hidden_dim,
        global_table_rows=global_rows,
        dtype_mode=DtypeMode.BF16,
        gate_mode=GateMode.SILU,
        head_seeds=seeds,
        gate_logits=logits,
    )
    assert _bf16_max_ulp_diff(got, ref) <= 1


def test_engram_tp4_column_and_row_sharding_equivalence(bridge: ParityBridge) -> None:
    rng = np.random.default_rng(4242)
    tp = 4
    num_tokens, hidden_dim, num_heads, global_rows = 13, 512, 4, 64
    d_local = hidden_dim // tp
    rows_per_rank = global_rows // tp

    # Use positive values so row-sharded BF16 AllReduce sum avoids catastrophic cancellation
    vals = rng.uniform(0.1, 2.0, size=(global_rows, hidden_dim)).astype(np.float64)
    bf16_full = _ref_f64_to_bf16_rne(vals)
    table_full = bf16_full.view(np.uint8).reshape(global_rows, hidden_dim * 2)
    keys = rng.integers(0, 1 << 50, size=(num_tokens, num_heads), dtype=np.uint64)
    seeds = np.array([101, 202, 303, 404], dtype=np.uint64)
    logits = rng.uniform(-1.0, 2.0, size=(num_tokens,)).astype(np.float32)

    unsharded = bridge.engram_hbm_gather(
        table_full,
        keys,
        hidden_dim=hidden_dim,
        global_table_rows=global_rows,
        dtype_mode=DtypeMode.BF16,
        gate_mode=GateMode.SIGMOID,
        shard_mode=ShardMode.COLUMN,
        head_seeds=seeds,
        gate_logits=logits,
    )

    # TP=4 Column-sharded: concatenate 4 ranks -> BIT-EXACT match to unsharded!
    col_chunks = []
    for r in range(tp):
        col_slice = np.ascontiguousarray(
            bf16_full[:, r * d_local : (r + 1) * d_local].view(np.uint8).reshape(global_rows, d_local * 2)
        )
        col_chunks.append(
            bridge.engram_hbm_gather(
                col_slice,
                keys,
                hidden_dim=d_local,
                global_table_rows=global_rows,
                dtype_mode=DtypeMode.BF16,
                gate_mode=GateMode.SIGMOID,
                shard_mode=ShardMode.COLUMN,
                head_seeds=seeds,
                gate_logits=logits,
            )
        )
    col_joined = np.concatenate(col_chunks, axis=1)
    assert np.array_equal(col_joined, unsharded)

    # TP=4 Row-sharded: sum partial outputs across 4 ranks == unsharded (within BF16 AllReduce rounding)
    row_sum_f64 = np.zeros((num_tokens, hidden_dim), dtype=np.float64)
    for r in range(tp):
        row_offset = r * rows_per_rank
        row_slice = np.ascontiguousarray(table_full[row_offset : row_offset + rows_per_rank, :])
        partial = bridge.engram_hbm_gather(
            row_slice,
            keys,
            hidden_dim=hidden_dim,
            global_table_rows=global_rows,
            dtype_mode=DtypeMode.BF16,
            gate_mode=GateMode.SIGMOID,
            shard_mode=ShardMode.ROW,
            shard_row_offset=row_offset,
            head_seeds=seeds,
            gate_logits=logits,
        )
        row_sum_f64 += _ref_bf16_to_f64(partial)
    row_reconstructed = _ref_f64_to_bf16_rne(row_sum_f64)
    # Summing up to 4 individually BF16-rounded partials matches unsharded within <= 2 BF16 ULPs
    assert _bf16_max_ulp_diff(row_reconstructed, unsharded) <= 2


# -----------------------------------------------------------------------------
# 4. GLM-5.4 Fused Loop-2 Pass Parity (BF16 & MXFP4)
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("num_tokens", [1, 7, 13])
@pytest.mark.parametrize("hidden_dim", [1, 13, 31, 33, 63, 65, 127, 193, 6144])
def test_glm_loop_fused_pass_bf16_shapes_and_kv_reuse(
    bridge: ParityBridge, num_tokens: int, hidden_dim: int
) -> None:
    rng = np.random.default_rng(9000 + num_tokens * 37 + hidden_dim)
    h1 = _ref_f64_to_bf16_rne(rng.normal(0.0, 2.0, size=(num_tokens, hidden_dim)))
    h2 = _ref_f64_to_bf16_rne(rng.normal(0.0, 2.0, size=(num_tokens, hidden_dim)))
    gate = _ref_f64_to_bf16_rne(rng.uniform(0.0, 1.0, size=(num_tokens, hidden_dim)))
    weight = _ref_f64_to_bf16_rne(rng.uniform(0.5, 1.5, size=(hidden_dim,)))
    reuse_mask = np.array([t % 2 for t in range(num_tokens)], dtype=np.uint8)
    kv_sentinel = rng.integers(0, 65536, size=(num_tokens, hidden_dim), dtype=np.uint16)

    out_norm, kv_out = bridge.glm_loop_fused_pass_bf16(
        h1,
        h2,
        gate,
        weight,
        kv_reuse_mask=reuse_mask,
        kv_cache_init_bf16=kv_sentinel,
        eps=1e-6,
    )
    ref_norm = _ref_glm_loop_fp64(h1, _ref_bf16_to_f64(h2), gate, weight, eps=1e-6)
    assert _bf16_max_ulp_diff(out_norm, ref_norm) <= 1

    # Verify bit-exact KV reuse mask semantics
    for t in range(num_tokens):
        if reuse_mask[t] == 1:
            assert np.array_equal(kv_out[t], kv_sentinel[t])
        else:
            assert np.array_equal(kv_out[t], out_norm[t])


def test_glm_loop_bf16_cancellation_safe_outliers_and_zero_variance(bridge: ParityBridge) -> None:
    hidden_dim = 128
    # Token 0: cancellation trap g=1.0, x1=+/-1e4, x2=1e-6 (naive x1 + g*(x2 - x1) returns 0.0!)
    # Token 1: exact zero variance (all zeros -> eps=1e-6 prevents NaN/Inf)
    # Token 2: mixed +/-1e4 and +/-1e-6 outliers with g=0.5
    h1_f64 = np.zeros((3, hidden_dim), dtype=np.float64)
    h2_f64 = np.zeros((3, hidden_dim), dtype=np.float64)
    g_f64 = np.zeros((3, hidden_dim), dtype=np.float64)

    h1_f64[0, :] = np.where(np.arange(hidden_dim) % 2 == 0, 1e4, -1e4)
    h2_f64[0, :] = 1e-6
    g_f64[0, :] = 1.0

    # Token 1 stays all 0.0

    h1_f64[2, :64] = 1e4
    h1_f64[2, 64:] = -1e-6
    h2_f64[2, :64] = -1e4
    h2_f64[2, 64:] = 1e-6
    g_f64[2, :] = 0.25

    h1 = _ref_f64_to_bf16_rne(h1_f64)
    h2 = _ref_f64_to_bf16_rne(h2_f64)
    gate = _ref_f64_to_bf16_rne(g_f64)
    weight = _ref_f64_to_bf16_rne(np.ones(hidden_dim, dtype=np.float64))

    # Direct scalar convex_blend_f32 verification on catastrophic cancellation point
    assert bridge.convex_blend_f32(1e4, 1e-6, 1.0) == pytest.approx(1e-6, rel=1e-6)
    assert bridge.convex_blend_f32(-1e4, 1e-6, 1.0) == pytest.approx(1e-6, rel=1e-6)

    out_norm, _ = bridge.glm_loop_fused_pass_bf16(h1, h2, gate, weight, eps=1e-6)
    ref_norm = _ref_glm_loop_fp64(h1, _ref_bf16_to_f64(h2), gate, weight, eps=1e-6)

    assert _bf16_max_ulp_diff(out_norm, ref_norm) <= 1
    # Token 0 MUST be strictly non-zero (~1e-3) proving cancellation did not occur
    tok0_f64 = _ref_bf16_to_f64(out_norm[0])
    assert np.all(tok0_f64 > 5e-4)
    # Token 1 (zero variance) MUST be exact zero, zero NaN/Inf
    assert np.all(out_norm[1] == 0)


@pytest.mark.parametrize("num_tokens", [1, 7, 13])
@pytest.mark.parametrize("hidden_dim", [1, 13, 31, 33, 63, 65, 127, 193, 6144])
def test_glm_loop_fused_pass_mxfp4_shapes_and_kv_reuse(
    bridge: ParityBridge, num_tokens: int, hidden_dim: int
) -> None:
    rng = np.random.default_rng(12000 + num_tokens * 41 + hidden_dim)
    h1 = _ref_f64_to_bf16_rne(rng.normal(0.0, 2.0, size=(num_tokens, hidden_dim)))
    gate = _ref_f64_to_bf16_rne(rng.uniform(0.0, 1.0, size=(num_tokens, hidden_dim)))
    weight = _ref_f64_to_bf16_rne(rng.uniform(0.5, 1.5, size=(hidden_dim,)))

    fp4_stride = (((hidden_dim + 1) // 2 + 15) // 16) * 16
    scale_stride = (hidden_dim + 31) // 32
    fp4_bytes = rng.integers(0, 256, size=(num_tokens, fp4_stride), dtype=np.uint8)
    # Normal E8M0 exponent range around 2^-4 .. 2^4 (123..131)
    scales = rng.integers(123, 132, size=(num_tokens, scale_stride), dtype=np.uint8)
    reuse_mask = np.array([(t + 1) % 2 for t in range(num_tokens)], dtype=np.uint8)
    kv_sentinel = rng.integers(0, 65536, size=(num_tokens, hidden_dim), dtype=np.uint16)

    out_norm, kv_out = bridge.glm_loop_fused_pass_mxfp4(
        h1,
        fp4_bytes,
        scales,
        gate,
        weight,
        kv_reuse_mask=reuse_mask,
        kv_cache_init_bf16=kv_sentinel,
        eps=1e-6,
    )
    h2_f64 = _decode_mxfp4_matrix_fp64(fp4_bytes, scales, hidden_dim)
    ref_norm = _ref_glm_loop_fp64(h1, h2_f64, gate, weight, eps=1e-6)
    assert _bf16_max_ulp_diff(out_norm, ref_norm) <= 1

    for t in range(num_tokens):
        if reuse_mask[t] == 1:
            assert np.array_equal(kv_out[t], kv_sentinel[t])
        else:
            assert np.array_equal(kv_out[t], out_norm[t])


def test_glm_loop_mxfp4_nan_poisoning_and_subnormal_scale(bridge: ParityBridge) -> None:
    hidden_dim = 64  # 2 complete MXFP4 blocks of 32
    num_tokens = 3
    h1 = _ref_f64_to_bf16_rne(np.zeros((num_tokens, hidden_dim), dtype=np.float64))
    gate = _ref_f64_to_bf16_rne(np.ones((num_tokens, hidden_dim), dtype=np.float64))
    weight = _ref_f64_to_bf16_rne(np.ones(hidden_dim, dtype=np.float64))

    fp4_bytes = np.zeros((num_tokens, hidden_dim // 2), dtype=np.uint8)
    scales = np.full((num_tokens, hidden_dim // 32), 0x7F, dtype=np.uint8)

    # Token 0: E8M0=0xFF NaN poisoning on block 1 even though ALL E2M1 nibbles are 0x0!
    scales[0, 1] = 0xFF

    # Token 1: E8M0=0x00 exact 2^-127 subnormal scale with E2M1 nibble 0x7 (6.0)
    fp4_bytes[1, :] = 0x77
    scales[1, :] = 0x00

    # Token 2: exact zero variance (all E2M1 = 0x0, normal scale 0x7F)
    fp4_bytes[2, :] = 0x00
    scales[2, :] = 0x7F

    out_norm, _ = bridge.glm_loop_fused_pass_mxfp4(h1, fp4_bytes, scales, gate, weight, eps=1e-6)
    h2_f64 = _decode_mxfp4_matrix_fp64(fp4_bytes, scales, hidden_dim)
    ref_norm = _ref_glm_loop_fp64(h1, h2_f64, gate, weight, eps=1e-6)

    # Token 0: entire row must be qNaN (NaN propagates via RMS reduction)
    assert np.all((out_norm[0] & np.uint16(0x7FFF)) > np.uint16(0x7F80))
    # Token 1 & 2: finite and <= 1 BF16 ULP of FP64 oracle (and token 2 exact 0)
    assert _bf16_max_ulp_diff(out_norm, ref_norm) <= 1
    assert np.all(np.isfinite(_ref_bf16_to_f64(out_norm[1])))
    assert np.all(out_norm[2] == 0)
