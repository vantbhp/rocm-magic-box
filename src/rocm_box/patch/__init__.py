# SPDX-License-Identifier: Apache-2.0
"""Surgical SGLang patch kill-switch, idempotent registry, and HIP Graph capture guards."""

from rocm_box.patch.engram_patch import (
    DEFAULT_ENGRAM_TARGET_ATTR,
    DEFAULT_ENGRAM_TARGET_MODULE,
    build_engram_patch_spec,
    engram_hbm_gather_patched,
)
from rocm_box.patch.glm_loop_patch import (
    DEFAULT_GLM_LOOP_TARGET_ATTR,
    DEFAULT_GLM_LOOP_TARGET_MODULE,
    build_glm_loop_patch_spec,
    glm_loop_fused_pass_patched,
)
from rocm_box.patch.killswitch import (
    ENV_AUTOPATCH,
    ENV_PATCH_ENGRAM,
    ENV_PATCH_GLM_LOOP,
    ENV_STRICT_HIP_GRAPH,
    ENV_USE_PATCH,
    PatchConfig,
)
from rocm_box.patch.registry import (
    SUPPORTED_PATCH_ARCHES,
    HipGraphGuard,
    HipGraphGuardError,
    PatchHandle,
    PatchRegistry,
    PatchSpec,
    PatchTelemetry,
    PatchTelemetrySnapshot,
    compute_callable_sha256,
)


def create_default_registry(
    *,
    engram_target: str | object = DEFAULT_ENGRAM_TARGET_MODULE,
    glm_loop_target: str | object = DEFAULT_GLM_LOOP_TARGET_MODULE,
    gfx_arch: str = "gfx950",
) -> PatchRegistry:
    """Create a PatchRegistry pre-registered with Engram and GLM-Loop patch specs."""
    registry = PatchRegistry()
    registry.register(build_engram_patch_spec(target_module=engram_target, gfx_arch=gfx_arch))
    registry.register(build_glm_loop_patch_spec(target_module=glm_loop_target, gfx_arch=gfx_arch))
    return registry


__all__ = [
    "DEFAULT_ENGRAM_TARGET_ATTR",
    "DEFAULT_ENGRAM_TARGET_MODULE",
    "DEFAULT_GLM_LOOP_TARGET_ATTR",
    "DEFAULT_GLM_LOOP_TARGET_MODULE",
    "ENV_AUTOPATCH",
    "ENV_PATCH_ENGRAM",
    "ENV_PATCH_GLM_LOOP",
    "ENV_STRICT_HIP_GRAPH",
    "ENV_USE_PATCH",
    "SUPPORTED_PATCH_ARCHES",
    "HipGraphGuard",
    "HipGraphGuardError",
    "PatchConfig",
    "PatchHandle",
    "PatchRegistry",
    "PatchSpec",
    "PatchTelemetry",
    "PatchTelemetrySnapshot",
    "build_engram_patch_spec",
    "build_glm_loop_patch_spec",
    "compute_callable_sha256",
    "create_default_registry",
    "engram_hbm_gather_patched",
    "glm_loop_fused_pass_patched",
]
