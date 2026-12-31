# SPDX-License-Identifier: Apache-2.0
"""Environment-driven kill-switch and per-kernel toggle configuration for SGLang patches."""

from __future__ import annotations

import os
from collections.abc import Mapping

from pydantic import Field

from rocm_box.planner.schema import StrictModel

ENV_USE_PATCH = "ROCM_BOX_USE_PATCH"
ENV_PATCH_ENGRAM = "ROCM_BOX_PATCH_ENGRAM"
ENV_PATCH_GLM_LOOP = "ROCM_BOX_PATCH_GLM_LOOP"
ENV_AUTOPATCH = "ROCM_BOX_AUTOPATCH"
ENV_STRICT_HIP_GRAPH = "ROCM_BOX_STRICT_HIP_GRAPH"

_TRUE_TOKENS: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSE_TOKENS: frozenset[str] = frozenset({"0", "false", "no", "off", ""})


def _parse_bool_env(raw: str | None, *, default: bool) -> bool:
    """Parse an environment boolean flag with deterministic fail-safe fallback."""
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in _TRUE_TOKENS:
        return True
    if norm in _FALSE_TOKENS:
        return False
    return default


class PatchConfig(StrictModel):
    """Frozen kill-switch configuration governing SGLang/AITER surgical patches."""

    use_patch: bool = False
    patch_engram: bool = True
    patch_glm_loop: bool = True
    autopatch: bool = False
    strict_hip_graph: bool = True
    extra_kernel_toggles: dict[str, bool] = Field(default_factory=dict)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> PatchConfig:
        """Construct a PatchConfig from the provided mapping or process environment."""
        source: Mapping[str, str] = os.environ if env is None else env
        extra_toggles: dict[str, bool] = {}
        prefix = "ROCM_BOX_PATCH_"
        for key, value in source.items():
            if key in (ENV_PATCH_ENGRAM, ENV_PATCH_GLM_LOOP):
                continue
            if key.startswith(prefix) and len(key) > len(prefix):
                kernel_key = key[len(prefix) :].strip().lower()
                extra_toggles[kernel_key] = _parse_bool_env(value, default=True)

        return cls(
            use_patch=_parse_bool_env(source.get(ENV_USE_PATCH), default=False),
            patch_engram=_parse_bool_env(source.get(ENV_PATCH_ENGRAM), default=True),
            patch_glm_loop=_parse_bool_env(source.get(ENV_PATCH_GLM_LOOP), default=True),
            autopatch=_parse_bool_env(source.get(ENV_AUTOPATCH), default=False),
            strict_hip_graph=_parse_bool_env(source.get(ENV_STRICT_HIP_GRAPH), default=True),
            extra_kernel_toggles=extra_toggles,
        )

    def is_kernel_enabled(self, kernel_name: str) -> bool:
        """Return True iff the master kill-switch AND the per-kernel toggle are enabled."""
        if not self.use_patch:
            return False
        norm = kernel_name.strip().lower()
        if norm in {"engram", "engram_hbm_gather"}:
            return self.patch_engram
        if norm in {"glm_loop", "glm_loop_fused_pass"}:
            return self.patch_glm_loop
        return self.extra_kernel_toggles.get(norm, True)

    def is_enabled(self, kernel_name: str) -> bool:
        """Alias for is_kernel_enabled."""
        return self.is_kernel_enabled(kernel_name)
