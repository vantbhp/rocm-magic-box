# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SGLang patch kill-switch, idempotent registry, and HIP Graph capture guards."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from rocm_box.patch import (
    HipGraphGuard,
    HipGraphGuardError,
    PatchConfig,
    PatchRegistry,
    build_engram_patch_spec,
    build_glm_loop_patch_spec,
    create_default_registry,
)


def _make_fake_modules() -> tuple[SimpleNamespace, SimpleNamespace, Any, Any]:
    def orig_engram(table: Any, indices: Any, **kwargs: Any) -> str:
        del table, indices, kwargs
        return "vanilla_engram"

    def orig_glm(hidden_states: Any, **kwargs: Any) -> str:
        del hidden_states, kwargs
        return "vanilla_glm"

    mod_engram = SimpleNamespace(engram_hbm_gather=orig_engram)
    mod_glm = SimpleNamespace(glm_loop_fused_pass=orig_glm)
    return mod_engram, mod_glm, orig_engram, orig_glm


def test_patch_config_defaults_and_granular_toggles() -> None:
    default_cfg = PatchConfig.from_env({})
    assert default_cfg.use_patch is False
    assert default_cfg.strict_hip_graph is True
    assert default_cfg.autopatch is False
    assert default_cfg.is_kernel_enabled("engram") is False
    assert default_cfg.is_kernel_enabled("glm_loop") is False

    master_off = PatchConfig.from_env(
        {
            "ROCM_BOX_USE_PATCH": "0",
            "ROCM_BOX_PATCH_ENGRAM": "1",
            "ROCM_BOX_PATCH_GLM_LOOP": "1",
        }
    )
    assert master_off.is_kernel_enabled("engram") is False
    assert master_off.is_kernel_enabled("glm_loop") is False

    granular = PatchConfig.from_env(
        {
            "ROCM_BOX_USE_PATCH": "1",
            "ROCM_BOX_PATCH_ENGRAM": "0",
            "ROCM_BOX_PATCH_GLM_LOOP": "1",
            "ROCM_BOX_STRICT_HIP_GRAPH": "0",
        }
    )
    assert granular.use_patch is True
    assert granular.strict_hip_graph is False
    assert granular.is_kernel_enabled("engram") is False
    assert granular.is_kernel_enabled("glm_loop") is True


def test_killswitch_zero_vanilla_bypass_and_one_patched() -> None:
    mod_engram, mod_glm, _, _ = _make_fake_modules()
    registry = create_default_registry(
        engram_target=mod_engram,
        glm_loop_target=mod_glm,
        gfx_arch="gfx950",
    )

    table = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    indices = np.array([2, 0], dtype=np.int64)
    hidden = np.array([2.0, 4.0], dtype=np.float32)

    # Master kill-switch = 0 -> exact vanilla bypass
    registry.apply(env={"ROCM_BOX_USE_PATCH": "0"})
    assert registry.status() == {
        "engram": "bypassed_killswitch",
        "glm_loop": "bypassed_killswitch",
    }
    assert mod_engram.engram_hbm_gather(table, indices) == "vanilla_engram"
    assert mod_glm.glm_loop_fused_pass(hidden, pass_index=0) == "vanilla_glm"

    tel = registry.all_telemetry()
    assert tel["engram"].vanilla_killswitch_calls == 1
    assert tel["engram"].patched_calls == 0
    assert tel["glm_loop"].vanilla_killswitch_calls == 1
    assert tel["glm_loop"].patched_calls == 0

    # Master kill-switch = 1 -> patched kernels active
    registry.apply(env={"ROCM_BOX_USE_PATCH": "1"})
    assert registry.status() == {"engram": "applied", "glm_loop": "applied"}

    out_buf = np.zeros((2, 2), dtype=np.float32)
    gathered = mod_engram.engram_hbm_gather(table, indices, output_buffer=out_buf)
    assert gathered is out_buf
    np.testing.assert_allclose(gathered, np.array([[5.0, 6.0], [1.0, 2.0]], dtype=np.float32))

    looped = mod_glm.glm_loop_fused_pass(hidden, pass_index=1, residual_scale=1.0)
    # pass_index=1 => scale = 1.0 / 2 = 0.5 => hidden * 1.5
    np.testing.assert_allclose(looped, np.array([3.0, 6.0], dtype=np.float32))

    tel2 = registry.all_telemetry()
    assert tel2["engram"].patched_calls == 1
    assert tel2["glm_loop"].patched_calls == 1


def test_per_kernel_granular_toggle() -> None:
    mod_engram, mod_glm, _, _ = _make_fake_modules()
    registry = create_default_registry(
        engram_target=mod_engram,
        glm_loop_target=mod_glm,
        gfx_arch="gfx942",
    )

    registry.apply(
        env={
            "ROCM_BOX_USE_PATCH": "1",
            "ROCM_BOX_PATCH_ENGRAM": "0",
            "ROCM_BOX_PATCH_GLM_LOOP": "1",
        }
    )
    assert registry.status() == {
        "engram": "bypassed_killswitch",
        "glm_loop": "applied",
    }

    table = np.ones((2, 2), dtype=np.float32)
    assert mod_engram.engram_hbm_gather(table, [0]) == "vanilla_engram"

    hidden = np.array([4.0, 8.0], dtype=np.float32)
    looped = mod_glm.glm_loop_fused_pass(hidden, pass_index=0)
    np.testing.assert_allclose(looped, np.array([8.0, 16.0], dtype=np.float32))

    tel = registry.all_telemetry()
    assert tel["engram"].vanilla_killswitch_calls == 1
    assert tel["engram"].patched_calls == 0
    assert tel["glm_loop"].patched_calls == 1
    assert tel["glm_loop"].vanilla_killswitch_calls == 0


def test_idempotent_double_apply_and_exact_revert() -> None:
    mod_engram, mod_glm, orig_engram, orig_glm = _make_fake_modules()
    registry = create_default_registry(
        engram_target=mod_engram,
        glm_loop_target=mod_glm,
    )

    handles_1 = registry.apply(env={"ROCM_BOX_USE_PATCH": "1"})
    wrapped_engram_1 = mod_engram.engram_hbm_gather
    wrapped_glm_1 = mod_glm.glm_loop_fused_pass

    # Second apply must NOT double-wrap
    handles_2 = registry.apply(env={"ROCM_BOX_USE_PATCH": "1"})
    assert mod_engram.engram_hbm_gather is wrapped_engram_1
    assert mod_glm.glm_loop_fused_pass is wrapped_glm_1
    assert getattr(mod_engram.engram_hbm_gather, "__wrapped__", None) is orig_engram
    assert getattr(mod_glm.glm_loop_fused_pass, "__wrapped__", None) is orig_glm
    assert handles_1[0].wrapped_fn is handles_2[0].wrapped_fn

    # Single call increments counter by exactly 1 (never 2)
    mod_engram.engram_hbm_gather(np.zeros((2, 2), dtype=np.float32), [0])
    assert registry.get_telemetry("engram").patched_calls == 1

    # Exact revert restores original function identity
    registry.revert()
    assert mod_engram.engram_hbm_gather is orig_engram
    assert mod_glm.glm_loop_fused_pass is orig_glm
    assert registry.status() == {"engram": "reverted", "glm_loop": "reverted"}
    assert mod_engram.engram_hbm_gather(np.zeros((2, 2)), [0]) == "vanilla_engram"


def test_failsafe_fallbacks_for_unsupported_arch_backend_and_preconditions() -> None:
    mod_engram, mod_glm, _, _ = _make_fake_modules()
    registry = PatchRegistry()
    # Unsupported gfx_arch triggers Stage 2 fallback without crashing
    registry.register(build_engram_patch_spec(target_module=mod_engram, gfx_arch="gfx90a"))
    # Unavailable backend triggers Stage 3 fallback without crashing
    registry.register(
        build_glm_loop_patch_spec(
            target_module=mod_glm,
            gfx_arch="gfx950",
            backend_available=lambda: False,
        )
    )

    registry.apply(env={"ROCM_BOX_USE_PATCH": "1"})
    assert mod_engram.engram_hbm_gather(np.ones((2, 2)), [0]) == "vanilla_engram"
    assert mod_glm.glm_loop_fused_pass(np.ones((2,)), pass_index=0) == "vanilla_glm"

    tel = registry.all_telemetry()
    assert tel["engram"].vanilla_fallback_calls == 1
    assert tel["engram"].patched_calls == 0
    assert tel["glm_loop"].vanilla_fallback_calls == 1
    assert tel["glm_loop"].patched_calls == 0

    # Missing live SGLang module path fails gracefully to target_unavailable
    live_reg = create_default_registry()
    live_reg.apply(env={"ROCM_BOX_USE_PATCH": "1"})
    assert live_reg.status() == {
        "engram": "target_unavailable",
        "glm_loop": "target_unavailable",
    }


def test_all_5_hip_graph_capture_guards_direct_and_via_registry() -> None:
    guard = HipGraphGuard(require_explicit_stream=True)
    fake_stream = object()
    out_buf = np.zeros((4,), dtype=np.float32)
    mask_buf = np.ones((4,), dtype=np.float32)

    # Valid call passes all 5 invariants
    guard.validate(
        gfx_arch="gfx950",
        eager_loaded=True,
        is_capturing=True,
        stream=fake_stream,
        pass_index=1,
        mask_buffer=mask_buf,
        has_python_tensor_branch=False,
        output_buffer=out_buf,
    )

    # Guard 1: eager_loaded=False during capture
    with pytest.raises(HipGraphGuardError, match="invariant 1"):
        guard.validate(
            gfx_arch="gfx950",
            eager_loaded=False,
            is_capturing=True,
            stream=fake_stream,
            output_buffer=out_buf,
        )

    # Guard 2: missing explicit stream handle
    with pytest.raises(HipGraphGuardError, match="invariant 2"):
        guard.validate(
            gfx_arch="gfx950",
            eager_loaded=True,
            is_capturing=False,
            stream=None,
        )

    # Guard 3a: Python tensor branch
    with pytest.raises(HipGraphGuardError, match="invariant 3"):
        guard.validate(
            gfx_arch="gfx950",
            stream=fake_stream,
            has_python_tensor_branch=True,
        )

    # Guard 3b: pass_index is a Python bool (rejected even though bool subclasses int)
    with pytest.raises(HipGraphGuardError, match="invariant 3"):
        guard.validate(
            gfx_arch="gfx950",
            stream=fake_stream,
            pass_index=True,
        )

    # Guard 3c: mask_buffer is a Python bool instead of device buffer
    with pytest.raises(HipGraphGuardError, match="invariant 3"):
        guard.validate(
            gfx_arch="gfx950",
            stream=fake_stream,
            mask_buffer=True,
        )

    # Guard 4: output_buffer=None during capture
    with pytest.raises(HipGraphGuardError, match="invariant 4"):
        guard.validate(
            gfx_arch="gfx950",
            eager_loaded=True,
            is_capturing=True,
            stream=fake_stream,
            output_buffer=None,
        )

    # Guard 5: unsupported gfx_arch
    with pytest.raises(HipGraphGuardError, match="invariant 5"):
        guard.validate(
            gfx_arch="gfx1100",
            stream=fake_stream,
        )

    # End-to-end via PatchRegistry: strict mode raises HipGraphGuardError; non-strict falls back cleanly
    _, mod_glm, _, _ = _make_fake_modules()
    reg = PatchRegistry()
    reg.register(
        build_glm_loop_patch_spec(
            target_module=mod_glm,
            gfx_arch="gfx950",
            require_explicit_stream=True,
        )
    )
    reg.apply(env={"ROCM_BOX_USE_PATCH": "1", "ROCM_BOX_STRICT_HIP_GRAPH": "1"})

    with pytest.raises(HipGraphGuardError, match="invariant 1"):
        mod_glm.glm_loop_fused_pass(
            np.ones((4,), dtype=np.float32),
            is_capturing=True,
            eager_loaded=False,
            stream=fake_stream,
            output_buffer=out_buf,
        )

    # Valid capture call succeeds
    res = mod_glm.glm_loop_fused_pass(
        np.ones((4,), dtype=np.float32),
        pass_index=1,
        mask_buffer=mask_buf,
        is_capturing=True,
        eager_loaded=True,
        stream=fake_stream,
        output_buffer=out_buf,
    )
    assert res is out_buf
    assert reg.get_telemetry("glm_loop").patched_calls == 1

    # Non-strict HIP graph mode falls back to vanilla without crashing
    reg.apply(env={"ROCM_BOX_USE_PATCH": "1", "ROCM_BOX_STRICT_HIP_GRAPH": "0"})
    fallback_res = mod_glm.glm_loop_fused_pass(
        np.ones((4,), dtype=np.float32),
        is_capturing=True,
        eager_loaded=False,
        stream=fake_stream,
        output_buffer=out_buf,
    )
    assert fallback_res == "vanilla_glm"
    assert reg.get_telemetry("glm_loop").vanilla_fallback_calls == 1
