# SPDX-License-Identifier: Apache-2.0
"""Surgical SGLang patch spec factory for DeepSeek Engram HBM gather.

Gate-1 vs Gate-2/Gate-3 Scope:
    In Gate-1 (CPU-only offline verification), this module provides the reversible
    kill-switch wrapper, fail-closed version/signature/SHA-256 verification contract,
    5-invariant HIP Graph capture guard, and CPU NumPy reference implementation.
    Binding to live SGLang container `.hsaco` execution via `hipModuleLaunchKernel`
    and pinning exact upstream SGLang package/signature/checksum targets will be locked
    during Gate-2 physical AMD Instinct silicon validation (`docs/AMD_GATE2_RUNBOOK.md`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from rocm_box.patch.registry import SUPPORTED_PATCH_ARCHES, HipGraphGuard, PatchSpec
from rocm_box.planner.schema import GfxArch

DEFAULT_ENGRAM_TARGET_MODULE = "sglang.srt.models.deepseek_v2"
DEFAULT_ENGRAM_TARGET_ATTR = "engram_hbm_gather"


def engram_hbm_gather_patched(
    table: Any,
    indices: Any,
    *,
    weights: Any = None,
    output_buffer: Any = None,
    stream: object = None,
    is_capturing: bool = False,
    eager_loaded: bool = True,
    pass_index: int = 0,
    mask_buffer: object = None,
    has_python_tensor_branch: bool = False,
) -> Any:
    """CPU-safe vectorized Engram HBM gather reference with in-place output_buffer support."""
    del stream, is_capturing, eager_loaded, pass_index, mask_buffer, has_python_tensor_branch
    table_arr = np.asarray(table)
    idx_arr = np.asarray(indices, dtype=np.int64)
    gathered = table_arr[idx_arr]
    if weights is not None:
        weight_arr = np.asarray(weights, dtype=gathered.dtype)
        while weight_arr.ndim < gathered.ndim:
            weight_arr = weight_arr[..., np.newaxis]
        gathered = gathered * weight_arr
    if output_buffer is not None and isinstance(output_buffer, np.ndarray):
        np.copyto(output_buffer, gathered)
        return output_buffer
    return gathered


def _extract_engram_guard_context(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Extract HIP Graph capture guard fields from engram_hbm_gather call arguments."""
    del args
    return {
        "eager_loaded": kwargs.get("eager_loaded", True),
        "is_capturing": kwargs.get("is_capturing", False),
        "stream": kwargs.get("stream"),
        "pass_index": kwargs.get("pass_index", 0),
        "mask_buffer": kwargs.get("mask_buffer"),
        "has_python_tensor_branch": kwargs.get("has_python_tensor_branch", False),
        "output_buffer": kwargs.get("output_buffer"),
    }


def build_engram_patch_spec(
    target_module: str | object = DEFAULT_ENGRAM_TARGET_MODULE,
    target_attr: str = DEFAULT_ENGRAM_TARGET_ATTR,
    *,
    patched_fn: Callable[..., Any] | None = None,
    gfx_arch: str = GfxArch.GFX950.value,
    gfx_arch_resolver: Callable[[], str] | None = None,
    backend_available: Callable[[], bool] | None = None,
    precondition_check: Callable[..., bool] | None = None,
    require_explicit_stream: bool = False,
    supported_arches: frozenset[str] = SUPPORTED_PATCH_ARCHES,
    expected_package: str | None = None,
    min_version: str | None = None,
    max_version: str | None = None,
    expected_params: tuple[str, ...] | None = None,
    target_sha256: str | None = None,
) -> PatchSpec:
    """Create a PatchSpec binding engram_hbm_gather onto a target module or object."""
    guard = HipGraphGuard(
        require_explicit_stream=require_explicit_stream,
        supported_arches=supported_arches,
    )
    return PatchSpec(
        name="engram",
        target_module=target_module,
        target_attr=target_attr,
        patched_fn=engram_hbm_gather_patched if patched_fn is None else patched_fn,
        supported_arches=supported_arches,
        gfx_arch=gfx_arch,
        gfx_arch_resolver=gfx_arch_resolver,
        backend_available=backend_available,
        precondition_check=precondition_check,
        hip_graph_guard=guard,
        guard_context_extractor=_extract_engram_guard_context,
        expected_package=expected_package,
        min_version=min_version,
        max_version=max_version,
        expected_params=expected_params,
        target_sha256=target_sha256,
    )
