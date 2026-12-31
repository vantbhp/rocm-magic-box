# SPDX-License-Identifier: Apache-2.0
"""Idempotent SGLang patch registry, fail-closed target verifier, 4-stage wrapper, and HIP Graph guard."""

from __future__ import annotations

import functools
import hashlib
import importlib
import importlib.metadata
import inspect
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from rocm_box.patch.killswitch import PatchConfig
from rocm_box.planner.schema import GfxArch, StrictModel

SUPPORTED_PATCH_ARCHES: frozenset[str] = frozenset(
    {GfxArch.GFX942.value, GfxArch.GFX950.value}
)

_VER_NUM_RE = re.compile(r"\d+")


class HipGraphGuardError(RuntimeError):
    """Raised when a patched kernel invocation violates HIP Graph capture safety invariants."""


def _parse_version_tuple(raw: str) -> tuple[int, ...]:
    """Parse numeric release components from a PEP 440 / semver string for deterministic comparison."""
    nums = [int(tok) for tok in _VER_NUM_RE.findall(raw)]
    if not nums:
        raise ValueError(f"Unparseable version string: {raw!r}")
    return tuple(nums)


def _version_in_range(
    installed: str,
    *,
    min_version: str | None,
    max_version: str | None,
) -> bool:
    """Return True iff `installed` satisfies inclusive [min_version, max_version] bounds."""
    try:
        cur = _parse_version_tuple(installed)
        if min_version is not None:
            lo = _parse_version_tuple(min_version)
            max_len = max(len(cur), len(lo))
            if cur + (0,) * (max_len - len(cur)) < lo + (0,) * (max_len - len(lo)):
                return False
        if max_version is not None:
            hi = _parse_version_tuple(max_version)
            max_len = max(len(cur), len(hi))
            if cur + (0,) * (max_len - len(cur)) > hi + (0,) * (max_len - len(hi)):
                return False
    except ValueError:
        return False
    return True


def compute_callable_sha256(fn: Callable[..., Any]) -> str:
    """Compute a deterministic SHA-256 digest of a callable's source code for fail-closed pinning."""
    source = inspect.getsource(fn)
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


class HipGraphGuard:
    """Validates all 5 HIP Graph capture safety invariants before patched kernel execution."""

    def __init__(
        self,
        *,
        require_explicit_stream: bool = True,
        supported_arches: frozenset[str] = SUPPORTED_PATCH_ARCHES,
    ) -> None:
        self.require_explicit_stream = require_explicit_stream
        self.supported_arches = frozenset(arch.strip().lower() for arch in supported_arches)

    def validate(
        self,
        *,
        gfx_arch: str,
        eager_loaded: bool = True,
        is_capturing: bool = False,
        stream: object = None,
        pass_index: int = 0,
        mask_buffer: object = None,
        has_python_tensor_branch: bool = False,
        output_buffer: object = None,
        require_explicit_stream: bool | None = None,
    ) -> None:
        """Verify all 5 HIP Graph invariants; raise HipGraphGuardError on any violation."""
        # Invariant 1: Eager pre-load required before HIP Graph stream capture.
        if is_capturing and not eager_loaded:
            raise HipGraphGuardError(
                "HIP Graph invariant 1 violated: kernel/module must be eager_loaded=True "
                "prior to stream capture."
            )

        # Invariant 2: Explicit HIP stream handle required during capture or GPU execution.
        need_stream = (
            self.require_explicit_stream
            if require_explicit_stream is None
            else require_explicit_stream
        )
        if (need_stream or is_capturing) and stream is None:
            raise HipGraphGuardError(
                "HIP Graph invariant 2 violated: explicit HIP stream handle is required "
                "(got stream=None)."
            )

        # Invariant 3: Zero Python branching on GPU tensors; require static int pass_index
        # and device-buffer mask (never a Python bool from device sync).
        if has_python_tensor_branch:
            raise HipGraphGuardError(
                "HIP Graph invariant 3 violated: Python branching on GPU tensor values "
                "causes device synchronization and breaks stream capture."
            )
        if isinstance(pass_index, bool) or not isinstance(pass_index, int) or pass_index < 0:
            raise HipGraphGuardError(
                "HIP Graph invariant 3 violated: pass_index must be a static non-negative int "
                f"(got {type(pass_index).__name__}: {pass_index!r})."
            )
        if isinstance(mask_buffer, bool):
            raise HipGraphGuardError(
                "HIP Graph invariant 3 violated: mask_buffer cannot be a Python bool; "
                "pass a pre-allocated device buffer."
            )

        # Invariant 4: Pre-allocated / in-place output buffer required when capturing.
        if is_capturing and output_buffer is None:
            raise HipGraphGuardError(
                "HIP Graph invariant 4 violated: pre-allocated output_buffer is required "
                "when is_capturing=True."
            )

        # Invariant 5: Supported AMD Instinct architecture (gfx942 / gfx950).
        norm_arch = gfx_arch.strip().lower()
        if norm_arch not in self.supported_arches:
            allowed = ", ".join(sorted(self.supported_arches))
            raise HipGraphGuardError(
                f"HIP Graph invariant 5 violated: unsupported gfx_arch {gfx_arch!r} "
                f"(supported: {allowed})."
            )


class PatchTelemetrySnapshot(StrictModel):
    """Immutable snapshot of dispatch telemetry counters for a single patch."""

    patched_calls: int
    vanilla_killswitch_calls: int
    vanilla_fallback_calls: int
    total_calls: int


class PatchTelemetry:
    """Thread-safe dispatch counters for a fail-safe patched attribute."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._patched_calls = 0
        self._vanilla_killswitch_calls = 0
        self._vanilla_fallback_calls = 0

    def inc_patched(self) -> None:
        with self._lock:
            self._patched_calls += 1

    def inc_vanilla_killswitch(self) -> None:
        with self._lock:
            self._vanilla_killswitch_calls += 1

    def inc_vanilla_fallback(self) -> None:
        with self._lock:
            self._vanilla_fallback_calls += 1

    @property
    def patched_calls(self) -> int:
        with self._lock:
            return self._patched_calls

    @property
    def vanilla_killswitch_calls(self) -> int:
        with self._lock:
            return self._vanilla_killswitch_calls

    @property
    def vanilla_fallback_calls(self) -> int:
        with self._lock:
            return self._vanilla_fallback_calls

    @property
    def total_calls(self) -> int:
        with self._lock:
            return (
                self._patched_calls
                + self._vanilla_killswitch_calls
                + self._vanilla_fallback_calls
            )

    def snapshot(self) -> PatchTelemetrySnapshot:
        with self._lock:
            total = (
                self._patched_calls
                + self._vanilla_killswitch_calls
                + self._vanilla_fallback_calls
            )
            return PatchTelemetrySnapshot(
                patched_calls=self._patched_calls,
                vanilla_killswitch_calls=self._vanilla_killswitch_calls,
                vanilla_fallback_calls=self._vanilla_fallback_calls,
                total_calls=total,
            )


@dataclass(frozen=True)
class PatchSpec:
    """Declarative specification binding a patched kernel to a target module attribute.

    Fail-closed target verification options (`expected_package`, `min_version`, `max_version`,
    `expected_params`, `target_sha256`) prevent silently monkey-patching drifted upstream APIs.
    """

    name: str
    target_module: str | object
    target_attr: str
    patched_fn: Callable[..., Any]
    supported_arches: frozenset[str] = SUPPORTED_PATCH_ARCHES
    gfx_arch: str = GfxArch.GFX950.value
    gfx_arch_resolver: Callable[[], str] | None = None
    backend_available: Callable[[], bool] | None = None
    precondition_check: Callable[..., bool] | None = None
    hip_graph_guard: HipGraphGuard | None = None
    guard_context_extractor: Callable[..., dict[str, Any]] | None = None
    expected_package: str | None = None
    min_version: str | None = None
    max_version: str | None = None
    expected_params: tuple[str, ...] | None = None
    target_sha256: str | None = None


@dataclass
class PatchHandle:
    """Live handle representing a registered or applied patch."""

    name: str
    target_object: object | None
    target_attr: str
    original_fn: Callable[..., Any] | None
    wrapped_fn: Callable[..., Any] | None
    active: bool
    status: str
    telemetry: PatchTelemetry = field(default_factory=PatchTelemetry)


@dataclass
class _ConfigCell:
    config: PatchConfig


def _resolve_target(
    target_module: str | object,
    target_attr: str,
) -> tuple[object, Callable[..., Any]] | None:
    """Resolve (target_object, original_callable) without crashing if module/attr is absent."""
    if isinstance(target_module, str):
        try:
            target_obj: object = importlib.import_module(target_module)
        except Exception:
            return None
    else:
        target_obj = target_module

    attr = getattr(target_obj, target_attr, None)
    if not callable(attr):
        return None
    return (target_obj, attr)


def _verify_target_constraints(spec: PatchSpec, target_fn: Callable[..., Any]) -> str | None:
    """Run fail-closed version, signature, and SHA-256 checks; return failure status or None."""
    if spec.expected_package is not None:
        try:
            installed_ver = importlib.metadata.version(spec.expected_package)
        except importlib.metadata.PackageNotFoundError:
            return "version_mismatch"
        if not _version_in_range(
            installed_ver,
            min_version=spec.min_version,
            max_version=spec.max_version,
        ):
            return "version_mismatch"

    if spec.expected_params is not None:
        try:
            sig = inspect.signature(target_fn)
        except (TypeError, ValueError):
            return "signature_mismatch"
        if any(param not in sig.parameters for param in spec.expected_params):
            return "signature_mismatch"

    if spec.target_sha256 is not None:
        try:
            actual_sha = compute_callable_sha256(target_fn)
        except (OSError, TypeError):
            return "checksum_mismatch"
        if actual_sha.lower() != spec.target_sha256.strip().lower():
            return "checksum_mismatch"

    return None


class PatchRegistry:
    """Idempotent surgical patch registry with kill-switch bypass, telemetry, and exact revert."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._specs: dict[str, PatchSpec] = {}
        self._handles: dict[str, PatchHandle] = {}
        self._telemetry: dict[str, PatchTelemetry] = {}
        self._config_cell = _ConfigCell(config=PatchConfig())

    def register(self, spec: PatchSpec) -> None:
        """Register a PatchSpec by unique name."""
        with self._lock:
            if spec.name in self._specs:
                raise ValueError(f"Patch {spec.name!r} is already registered.")
            self._specs[spec.name] = spec
            self._telemetry[spec.name] = PatchTelemetry()
            self._handles[spec.name] = PatchHandle(
                name=spec.name,
                target_object=None,
                target_attr=spec.target_attr,
                original_fn=None,
                wrapped_fn=None,
                active=False,
                status="registered",
                telemetry=self._telemetry[spec.name],
            )

    def _build_failsafe_wrapper(
        self,
        spec: PatchSpec,
        original_fn: Callable[..., Any],
        telemetry: PatchTelemetry,
    ) -> Callable[..., Any]:
        """Build a 4-stage fail-safe wrapper delegating cleanly to original_fn on bypass/fallback."""
        config_cell = self._config_cell
        supported_arches = frozenset(arch.strip().lower() for arch in spec.supported_arches)

        @functools.wraps(original_fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            cfg = config_cell.config

            # Stage 1: Master + per-kernel kill-switch check.
            if not cfg.is_kernel_enabled(spec.name):
                telemetry.inc_vanilla_killswitch()
                return original_fn(*args, **kwargs)

            # Stage 2: Target architecture support check.
            arch = (
                spec.gfx_arch_resolver()
                if spec.gfx_arch_resolver is not None
                else spec.gfx_arch
            )
            if arch.strip().lower() not in supported_arches:
                telemetry.inc_vanilla_fallback()
                return original_fn(*args, **kwargs)

            # Stage 3: Backend availability check.
            if spec.backend_available is not None and not spec.backend_available():
                telemetry.inc_vanilla_fallback()
                return original_fn(*args, **kwargs)

            # Stage 4: Preconditions and HIP Graph capture guard check.
            if spec.precondition_check is not None and not spec.precondition_check(*args, **kwargs):
                telemetry.inc_vanilla_fallback()
                return original_fn(*args, **kwargs)

            if spec.hip_graph_guard is not None:
                guard_kwargs: dict[str, Any] = (
                    spec.guard_context_extractor(*args, **kwargs)
                    if spec.guard_context_extractor is not None
                    else {}
                )
                guard_kwargs.setdefault("gfx_arch", arch)
                try:
                    spec.hip_graph_guard.validate(**guard_kwargs)
                except HipGraphGuardError:
                    if cfg.strict_hip_graph:
                        raise
                    telemetry.inc_vanilla_fallback()
                    return original_fn(*args, **kwargs)

            telemetry.inc_patched()
            return spec.patched_fn(*args, **kwargs)

        _wrapper.__dict__["_rocm_box_patch_name"] = spec.name
        return _wrapper

    def apply(self, env: Mapping[str, str] | None = None) -> list[PatchHandle]:
        """Apply all registered patches idempotently with fail-closed target verification."""
        config = PatchConfig.from_env(env)
        results: list[PatchHandle] = []

        with self._lock:
            self._config_cell.config = config
            for name, spec in self._specs.items():
                telemetry = self._telemetry[name]
                existing = self._handles[name]
                enabled = config.is_kernel_enabled(name)
                desired_status = "applied" if enabled else "bypassed_killswitch"

                # Idempotency guard: if already wrapped on target object, do NOT double-wrap.
                if existing.active and existing.target_object is not None:
                    current_attr = getattr(existing.target_object, spec.target_attr, None)
                    if current_attr is existing.wrapped_fn:
                        existing.status = desired_status
                        results.append(existing)
                        continue

                resolved = _resolve_target(spec.target_module, spec.target_attr)
                if resolved is None:
                    handle = PatchHandle(
                        name=name,
                        target_object=None,
                        target_attr=spec.target_attr,
                        original_fn=None,
                        wrapped_fn=None,
                        active=False,
                        status="target_unavailable",
                        telemetry=telemetry,
                    )
                    self._handles[name] = handle
                    results.append(handle)
                    continue

                target_obj, current_fn = resolved
                # Prevent double-wrapping even if another handle/registry wrapped the same attr,
                # and reconcile handle active/target/original/wrapped state cleanly for revert().
                if getattr(current_fn, "_rocm_box_patch_name", None) == name:
                    orig_fn = getattr(current_fn, "__wrapped__", None)
                    reconciled = PatchHandle(
                        name=name,
                        target_object=target_obj,
                        target_attr=spec.target_attr,
                        original_fn=orig_fn if callable(orig_fn) else existing.original_fn,
                        wrapped_fn=current_fn,
                        active=True,
                        status=desired_status,
                        telemetry=telemetry,
                    )
                    self._handles[name] = reconciled
                    results.append(reconciled)
                    continue

                # Fail-closed verification: package version, callable signature, and source SHA-256
                failure_status = _verify_target_constraints(spec, current_fn)
                if failure_status is not None:
                    handle = PatchHandle(
                        name=name,
                        target_object=target_obj,
                        target_attr=spec.target_attr,
                        original_fn=current_fn,
                        wrapped_fn=None,
                        active=False,
                        status=failure_status,
                        telemetry=telemetry,
                    )
                    self._handles[name] = handle
                    results.append(handle)
                    continue

                wrapped_fn = self._build_failsafe_wrapper(spec, current_fn, telemetry)
                setattr(target_obj, spec.target_attr, wrapped_fn)
                handle = PatchHandle(
                    name=name,
                    target_object=target_obj,
                    target_attr=spec.target_attr,
                    original_fn=current_fn,
                    wrapped_fn=wrapped_fn,
                    active=True,
                    status=desired_status,
                    telemetry=telemetry,
                )
                self._handles[name] = handle
                results.append(handle)

        return results

    def revert(self) -> None:
        """Restore every patched target attribute back to its exact original callable."""
        with self._lock:
            for name, handle in self._handles.items():
                if (
                    handle.active
                    and handle.target_object is not None
                    and handle.original_fn is not None
                ):
                    setattr(handle.target_object, handle.target_attr, handle.original_fn)
                    handle.active = False
                    handle.wrapped_fn = None
                    handle.status = "reverted"
                elif handle.status != "registered":
                    handle.active = False
                    handle.status = "reverted"
                self._handles[name] = handle

    def status(self) -> dict[str, str]:
        """Return current lifecycle status for every registered patch."""
        with self._lock:
            return {name: handle.status for name, handle in self._handles.items()}

    def get_telemetry(self, name: str) -> PatchTelemetry:
        """Return live telemetry counters for a registered patch."""
        with self._lock:
            if name not in self._telemetry:
                raise KeyError(f"Unknown patch name: {name!r}")
            return self._telemetry[name]

    def all_telemetry(self) -> dict[str, PatchTelemetrySnapshot]:
        """Return immutable telemetry snapshots for all registered patches."""
        with self._lock:
            return {name: tel.snapshot() for name, tel in self._telemetry.items()}
