# SPDX-License-Identifier: Apache-2.0
"""Host CPU Numerical Parity Bridge compiling and loading `kernels/cpu_parity_bridge.cpp`.

Shares the exact single-source `kernels/include/rmb_math_core.hpp` used by the AMD Instinct
HIP kernels, compiled with `-std=c++20 -O2 -ffp-contract=off -fno-fast-math -shared -fPIC`.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import uuid
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


class DtypeMode(IntEnum):
    """Mirrors `rmb::DtypeMode` in `kernels/include/rmb_math_core.hpp`."""

    BF16 = 0
    FP8_OCP_E4M3 = 1
    FP8_FNUZ_E4M3 = 2
    FP16 = 3


class GateMode(IntEnum):
    """Mirrors `rmb::GateMode` in `kernels/include/rmb_math_core.hpp`."""

    NONE = 0
    SILU = 1
    SIGMOID = 2


class ShardMode(IntEnum):
    """Mirrors `rmb::ShardMode` in `kernels/include/rmb_math_core.hpp`."""

    COLUMN = 0
    ROW = 1


_U8_PTR = ctypes.POINTER(ctypes.c_uint8)
_U16_PTR = ctypes.POINTER(ctypes.c_uint16)
_U64_PTR = ctypes.POINTER(ctypes.c_uint64)
_F32_PTR = ctypes.POINTER(ctypes.c_float)


def _find_repo_root(repo_root: Path | None = None) -> Path:
    if repo_root is not None:
        return repo_root.resolve()
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "kernels" / "cpu_parity_bridge.cpp").is_file():
        return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "kernels" / "cpu_parity_bridge.cpp").is_file():
        return cwd
    raise FileNotFoundError(
        "Unable to locate repository root containing `kernels/cpu_parity_bridge.cpp`."
    )


def detect_cxx_compiler() -> str:
    """Detect the host C++20 compiler in priority order."""
    env_cxx = os.environ.get("ROCM_BOX_CXX")
    if env_cxx:
        resolved = shutil.which(env_cxx) if not Path(env_cxx).is_file() else env_cxx
        if resolved:
            return resolved
        raise RuntimeError(f"ROCM_BOX_CXX={env_cxx!r} was set but could not be found.")

    rocm_clang = Path("/opt/rocm/lib/llvm/bin/clang++")
    if rocm_clang.is_file() and os.access(rocm_clang, os.X_OK):
        return str(rocm_clang)

    for tool in ("clang++", "g++"):
        found = shutil.which(tool)
        if found:
            return found

    raise RuntimeError(
        "No C++ compiler found (checked ROCM_BOX_CXX, /opt/rocm/lib/llvm/bin/clang++, "
        "clang++, g++)."
    )


def _shared_lib_filename() -> str:
    return "librmb_cpu_parity.dylib" if sys.platform == "darwin" else "librmb_cpu_parity.so"


def build_parity_library(
    *,
    force_rebuild: bool = False,
    repo_root: Path | None = None,
) -> Path:
    """Compile `kernels/cpu_parity_bridge.cpp` to `build/librmb_cpu_parity.{dylib,so}`."""
    root = _find_repo_root(repo_root)
    kernels_dir = root / "kernels"
    src_cpp = kernels_dir / "cpu_parity_bridge.cpp"
    header_hpp = kernels_dir / "include" / "rmb_math_core.hpp"
    if not src_cpp.is_file() or not header_hpp.is_file():
        raise FileNotFoundError(f"Missing parity bridge sources under {kernels_dir}")

    build_dir = root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    lib_path = build_dir / _shared_lib_filename()

    latest_src_mtime = max(src_cpp.stat().st_mtime, header_hpp.stat().st_mtime)
    if not force_rebuild and lib_path.is_file() and lib_path.stat().st_mtime >= latest_src_mtime:
        return lib_path

    cxx = detect_cxx_compiler()
    tmp_out = build_dir / f".tmp_{os.getpid()}_{uuid.uuid4().hex}_{lib_path.name}"

    cmd = [
        cxx,
        "-std=c++20",
        "-O2",
        "-ffp-contract=off",
        "-fno-fast-math",
        "-shared",
        "-fPIC",
        "-I",
        str(kernels_dir),
    ]
    if sys.platform.startswith("linux") and cxx == "/opt/rocm/lib/llvm/bin/clang++":
        cmd.append("-fuse-ld=lld")
    cmd.extend([str(src_cpp), "-o", str(tmp_out)])

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile {src_cpp} with {cxx} (exit={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        os.replace(tmp_out, lib_path)
    finally:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)

    return lib_path


def _ptr_u8(arr: NDArray[np.uint8] | None) -> Any:
    if arr is None:
        return None
    return arr.ctypes.data_as(_U8_PTR)


def _ptr_u16(arr: NDArray[np.uint16] | None) -> Any:
    if arr is None:
        return None
    return arr.ctypes.data_as(_U16_PTR)


def _ptr_u64(arr: NDArray[np.uint64] | None) -> Any:
    if arr is None:
        return None
    return arr.ctypes.data_as(_U64_PTR)


def _ptr_f32(arr: NDArray[np.float32] | None) -> Any:
    if arr is None:
        return None
    return arr.ctypes.data_as(_F32_PTR)


class ParityBridge:
    """Typed ctypes wrapper around the compiled `librmb_cpu_parity` shared library."""

    def __init__(self, lib_path: Path) -> None:
        self.lib_path = lib_path
        lib = ctypes.CDLL(str(lib_path))
        self._lib = lib

        lib.rmb_fp8_ocp_to_f32.argtypes = [ctypes.c_uint8]
        lib.rmb_fp8_ocp_to_f32.restype = ctypes.c_float

        lib.rmb_fp8_fnuz_to_f32.argtypes = [ctypes.c_uint8]
        lib.rmb_fp8_fnuz_to_f32.restype = ctypes.c_float

        lib.rmb_bf16_to_f32.argtypes = [ctypes.c_uint16]
        lib.rmb_bf16_to_f32.restype = ctypes.c_float

        lib.rmb_f32_to_bf16_rne.argtypes = [ctypes.c_float]
        lib.rmb_f32_to_bf16_rne.restype = ctypes.c_uint16

        lib.rmb_fp16_to_f32.argtypes = [ctypes.c_uint16]
        lib.rmb_fp16_to_f32.restype = ctypes.c_float

        lib.rmb_e8m0_to_f32.argtypes = [ctypes.c_uint8]
        lib.rmb_e8m0_to_f32.restype = ctypes.c_float

        lib.rmb_e2m1_to_f32.argtypes = [ctypes.c_uint32]
        lib.rmb_e2m1_to_f32.restype = ctypes.c_float

        lib.rmb_mxfp4_unpack_8.argtypes = [ctypes.c_uint32, ctypes.c_uint8, _F32_PTR]
        lib.rmb_mxfp4_unpack_8.restype = None

        lib.rmb_xcd_swizzle.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        lib.rmb_xcd_swizzle.restype = ctypes.c_uint32

        lib.rmb_splitmix64.argtypes = [ctypes.c_uint64]
        lib.rmb_splitmix64.restype = ctypes.c_uint64

        lib.rmb_convex_blend_f32.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
        lib.rmb_convex_blend_f32.restype = ctypes.c_float

        lib.rmb_cpu_engram_hbm_gather.argtypes = [
            _U8_PTR,
            _U64_PTR,
            _U64_PTR,
            _F32_PTR,
            _U16_PTR,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.rmb_cpu_engram_hbm_gather.restype = None

        lib.rmb_cpu_glm_loop_fused_pass_bf16.argtypes = [
            _U16_PTR,
            _U16_PTR,
            _U16_PTR,
            _U16_PTR,
            _U8_PTR,
            _U16_PTR,
            _U16_PTR,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.rmb_cpu_glm_loop_fused_pass_bf16.restype = None

        lib.rmb_cpu_glm_loop_fused_pass_mxfp4.argtypes = [
            _U16_PTR,
            _U8_PTR,
            _U8_PTR,
            _U16_PTR,
            _U16_PTR,
            _U8_PTR,
            _U16_PTR,
            _U16_PTR,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.rmb_cpu_glm_loop_fused_pass_mxfp4.restype = None

    def fp8_ocp_to_f32(self, raw: int) -> float:
        return float(self._lib.rmb_fp8_ocp_to_f32(raw & 0xFF))

    def fp8_fnuz_to_f32(self, raw: int) -> float:
        return float(self._lib.rmb_fp8_fnuz_to_f32(raw & 0xFF))

    def bf16_to_f32(self, raw: int) -> float:
        return float(self._lib.rmb_bf16_to_f32(raw & 0xFFFF))

    def f32_to_bf16_rne(self, value: float) -> int:
        return int(self._lib.rmb_f32_to_bf16_rne(float(value)))

    def fp16_to_f32(self, raw: int) -> float:
        return float(self._lib.rmb_fp16_to_f32(raw & 0xFFFF))

    def e8m0_to_f32(self, scale: int) -> float:
        return float(self._lib.rmb_e8m0_to_f32(scale & 0xFF))

    def e2m1_to_f32(self, nibble: int) -> float:
        return float(self._lib.rmb_e2m1_to_f32(nibble & 0xF))

    def mxfp4_unpack_8(self, packed8: int, e8m0_scale: int) -> NDArray[np.float32]:
        out = np.empty(8, dtype=np.float32)
        self._lib.rmb_mxfp4_unpack_8(packed8 & 0xFFFFFFFF, e8m0_scale & 0xFF, _ptr_f32(out))
        return out

    def xcd_swizzle(self, linear_id: int, total_blocks: int, num_xcds: int = 8) -> int:
        return int(self._lib.rmb_xcd_swizzle(linear_id, total_blocks, num_xcds))

    def splitmix64(self, value: int) -> int:
        return int(self._lib.rmb_splitmix64(value & 0xFFFFFFFFFFFFFFFF))

    def convex_blend_f32(self, x1: float, x2: float, g: float) -> float:
        return float(self._lib.rmb_convex_blend_f32(float(x1), float(x2), float(g)))

    def engram_hbm_gather(
        self,
        table_bytes: NDArray[np.uint8],
        hash_keys: NDArray[np.uint64],
        *,
        hidden_dim: int,
        global_table_rows: int,
        dtype_mode: DtypeMode = DtypeMode.BF16,
        gate_mode: GateMode = GateMode.NONE,
        shard_mode: ShardMode = ShardMode.COLUMN,
        shard_row_offset: int = 0,
        head_seeds: NDArray[np.uint64] | None = None,
        gate_logits: NDArray[np.float32] | None = None,
        use_prehashed: bool = False,
        aligned_16: bool = True,
        num_xcds: int = 8,
    ) -> NDArray[np.uint16]:
        """Run CPU numerical parity mirror of `engram_hbm_gather.hip`."""
        tbl = np.ascontiguousarray(table_bytes, dtype=np.uint8)
        if tbl.ndim != 2:
            raise ValueError(f"table_bytes must be 2D [shard_num_rows, row_stride_bytes], got {tbl.shape}")
        shard_num_rows, row_stride_bytes = int(tbl.shape[0]), int(tbl.shape[1])

        keys = np.ascontiguousarray(hash_keys, dtype=np.uint64)
        if keys.ndim != 2:
            raise ValueError(f"hash_keys must be 2D [num_tokens, num_heads], got {keys.shape}")
        num_tokens, num_heads = int(keys.shape[0]), int(keys.shape[1])

        seeds_arr = (
            np.ascontiguousarray(head_seeds, dtype=np.uint64) if head_seeds is not None else None
        )
        gates_arr = (
            np.ascontiguousarray(gate_logits, dtype=np.float32) if gate_logits is not None else None
        )
        out = np.zeros((num_tokens, hidden_dim), dtype=np.uint16)

        self._lib.rmb_cpu_engram_hbm_gather(
            _ptr_u8(tbl),
            _ptr_u64(keys),
            _ptr_u64(seeds_arr),
            _ptr_f32(gates_arr),
            _ptr_u16(out),
            num_tokens,
            hidden_dim,
            num_heads,
            global_table_rows,
            shard_row_offset,
            shard_num_rows,
            row_stride_bytes,
            int(dtype_mode),
            int(gate_mode),
            int(shard_mode),
            1 if use_prehashed else 0,
            1 if aligned_16 else 0,
            int(num_xcds),
        )
        return out

    def glm_loop_fused_pass_bf16(
        self,
        h_loop1_bf16: NDArray[np.uint16],
        h_loop2_bf16: NDArray[np.uint16],
        gate_bf16: NDArray[np.uint16],
        rms_weight_bf16: NDArray[np.uint16],
        *,
        kv_reuse_mask: NDArray[np.uint8] | None = None,
        kv_cache_init_bf16: NDArray[np.uint16] | None = None,
        eps: float = 1e-6,
        aligned_16: bool = True,
        num_xcds: int = 8,
    ) -> tuple[NDArray[np.uint16], NDArray[np.uint16]]:
        """Run CPU numerical parity mirror of `glm_loop_fused_pass_bf16`."""
        h1 = np.ascontiguousarray(h_loop1_bf16, dtype=np.uint16)
        h2 = np.ascontiguousarray(h_loop2_bf16, dtype=np.uint16)
        g = np.ascontiguousarray(gate_bf16, dtype=np.uint16)
        w = np.ascontiguousarray(rms_weight_bf16, dtype=np.uint16)
        if h1.ndim != 2 or h2.shape != h1.shape or g.shape != h1.shape:
            raise ValueError(f"Mismatched shapes: h1={h1.shape}, h2={h2.shape}, gate={g.shape}")
        num_tokens, hidden_dim = int(h1.shape[0]), int(h1.shape[1])
        if w.shape != (hidden_dim,):
            raise ValueError(f"rms_weight_bf16 must have shape ({hidden_dim},), got {w.shape}")

        mask = (
            np.ascontiguousarray(kv_reuse_mask, dtype=np.uint8)
            if kv_reuse_mask is not None
            else None
        )
        out_norm = np.zeros((num_tokens, hidden_dim), dtype=np.uint16)
        kv_out = (
            np.array(kv_cache_init_bf16, dtype=np.uint16, copy=True, order="C")
            if kv_cache_init_bf16 is not None
            else np.zeros((num_tokens, hidden_dim), dtype=np.uint16)
        )

        self._lib.rmb_cpu_glm_loop_fused_pass_bf16(
            _ptr_u16(h1),
            _ptr_u16(h2),
            _ptr_u16(g),
            _ptr_u16(w),
            _ptr_u8(mask),
            _ptr_u16(out_norm),
            _ptr_u16(kv_out),
            num_tokens,
            hidden_dim,
            float(eps),
            1 if aligned_16 else 0,
            int(num_xcds),
        )
        return out_norm, kv_out

    def glm_loop_fused_pass_mxfp4(
        self,
        h_loop1_bf16: NDArray[np.uint16],
        h_loop2_fp4: NDArray[np.uint8],
        h_loop2_scales: NDArray[np.uint8],
        gate_bf16: NDArray[np.uint16],
        rms_weight_bf16: NDArray[np.uint16],
        *,
        kv_reuse_mask: NDArray[np.uint8] | None = None,
        kv_cache_init_bf16: NDArray[np.uint16] | None = None,
        eps: float = 1e-6,
        aligned_16: bool = True,
        num_xcds: int = 8,
    ) -> tuple[NDArray[np.uint16], NDArray[np.uint16]]:
        """Run CPU numerical parity mirror of `glm_loop_fused_pass_mxfp4`."""
        h1 = np.ascontiguousarray(h_loop1_bf16, dtype=np.uint16)
        fp4 = np.ascontiguousarray(h_loop2_fp4, dtype=np.uint8)
        scales = np.ascontiguousarray(h_loop2_scales, dtype=np.uint8)
        g = np.ascontiguousarray(gate_bf16, dtype=np.uint16)
        w = np.ascontiguousarray(rms_weight_bf16, dtype=np.uint16)

        if h1.ndim != 2 or g.shape != h1.shape:
            raise ValueError(f"Mismatched shapes: h1={h1.shape}, gate={g.shape}")
        num_tokens, hidden_dim = int(h1.shape[0]), int(h1.shape[1])
        if w.shape != (hidden_dim,):
            raise ValueError(f"rms_weight_bf16 must have shape ({hidden_dim},), got {w.shape}")
        if fp4.ndim != 2 or fp4.shape[0] != num_tokens:
            raise ValueError(f"h_loop2_fp4 must have shape ({num_tokens}, stride), got {fp4.shape}")
        if scales.ndim != 2 or scales.shape[0] != num_tokens:
            raise ValueError(
                f"h_loop2_scales must have shape ({num_tokens}, stride), got {scales.shape}"
            )

        fp4_row_stride_bytes = int(fp4.shape[1])
        scale_row_stride = int(scales.shape[1])
        if fp4_row_stride_bytes < (hidden_dim + 1) // 2:
            raise ValueError(
                f"fp4_row_stride_bytes={fp4_row_stride_bytes} too small for hidden_dim={hidden_dim}"
            )
        if scale_row_stride < (hidden_dim + 31) // 32:
            raise ValueError(
                f"scale_row_stride={scale_row_stride} too small for hidden_dim={hidden_dim}"
            )

        mask = (
            np.ascontiguousarray(kv_reuse_mask, dtype=np.uint8)
            if kv_reuse_mask is not None
            else None
        )
        out_norm = np.zeros((num_tokens, hidden_dim), dtype=np.uint16)
        kv_out = (
            np.array(kv_cache_init_bf16, dtype=np.uint16, copy=True, order="C")
            if kv_cache_init_bf16 is not None
            else np.zeros((num_tokens, hidden_dim), dtype=np.uint16)
        )

        self._lib.rmb_cpu_glm_loop_fused_pass_mxfp4(
            _ptr_u16(h1),
            _ptr_u8(fp4),
            _ptr_u8(scales),
            _ptr_u16(g),
            _ptr_u16(w),
            _ptr_u8(mask),
            _ptr_u16(out_norm),
            _ptr_u16(kv_out),
            num_tokens,
            hidden_dim,
            fp4_row_stride_bytes,
            scale_row_stride,
            float(eps),
            1 if aligned_16 else 0,
            int(num_xcds),
        )
        return out_norm, kv_out


_CACHED_BRIDGE: ParityBridge | None = None


def get_parity_bridge(*, force_rebuild: bool = False) -> ParityBridge:
    """Build (if stale/missing) and return the cached `ParityBridge` instance."""
    global _CACHED_BRIDGE
    if _CACHED_BRIDGE is None or force_rebuild:
        lib_path = build_parity_library(force_rebuild=force_rebuild)
        _CACHED_BRIDGE = ParityBridge(lib_path)
    return _CACHED_BRIDGE
