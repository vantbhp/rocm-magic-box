# SPDX-License-Identifier: Apache-2.0
"""Thread-safe kernel dispatch spy enforcing positive AITER confirmation."""

from __future__ import annotations

import functools
import inspect
import threading
import time
from collections.abc import Callable
from types import TracebackType
from typing import ParamSpec, TypeVar

from rocm_box.planner.schema import StrictModel

P = ParamSpec("P")
R = TypeVar("R")

_AITER_BACKENDS: frozenset[str] = frozenset(
    {"aiter", "aiter_asm", "aiter_ck", "asm", "ck", "hip_custom", "rocm_box"}
)
_FALLBACK_BACKENDS: frozenset[str] = frozenset(
    {"torch", "pytorch", "triton", "eager", "fallback", "cpu", "naive"}
)


class SilentFallbackError(RuntimeError):
    """Raised when DispatchSpy detects silent fallback or lacks positive AITER confirmation."""


class DispatchRecord(StrictModel):
    """Single recorded kernel dispatch observation."""

    op_name: str
    backend: str
    is_aiter: bool
    is_fallback: bool
    timestamp_ns: int


class DispatchSummary(StrictModel):
    """Aggregated kernel dispatch telemetry across a monitored window."""

    total_calls: int
    aiter_calls: int
    fallback_calls: int
    other_calls: int
    aiter_kernel_pct: float
    backend_counts: dict[str, int]
    fallback_ops: tuple[str, ...]
    records: tuple[DispatchRecord, ...]


def _classify_backend(backend: str) -> tuple[bool, bool]:
    """Return (is_aiter, is_fallback) classification for a backend identifier."""
    norm = backend.strip().lower()
    if (
        norm in _FALLBACK_BACKENDS
        or norm.startswith("torch")
        or norm.startswith("triton")
        or "fallback" in norm
    ):
        return (False, True)
    if (
        norm in _AITER_BACKENDS
        or norm.startswith("aiter")
        or norm.startswith("ck_")
        or norm.startswith("asm_")
    ):
        return (True, False)
    return (False, False)


def _resolve_backend(
    resolver: Callable[..., str],
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> str:
    """Invoke backend_resolver with (*args, **kwargs) or zero arguments as appropriate."""
    sig = inspect.signature(resolver)
    if len(sig.parameters) == 0:
        return resolver()
    return resolver(*args, **kwargs)


class DispatchSpy:
    """Thread-safe recorder and context manager for verifying AITER kernel dispatches."""

    def __init__(
        self,
        *,
        min_aiter_pct: float = 80.0,
        strict: bool = False,
        verify_on_exit: bool = False,
    ) -> None:
        self._min_aiter_pct = min_aiter_pct
        self._strict = strict
        self._verify_on_exit = verify_on_exit
        self._lock = threading.Lock()
        self._records: list[DispatchRecord] = []

    def __enter__(self) -> DispatchSpy:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if exc_type is None and self._verify_on_exit:
            self.verify(min_aiter_pct=self._min_aiter_pct, strict=self._strict)

    def record(self, backend: str, op_name: str) -> DispatchRecord:
        """Record a single dispatch event in a thread-safe manner."""
        is_aiter, is_fallback = _classify_backend(backend)
        entry = DispatchRecord(
            op_name=op_name,
            backend=backend.strip(),
            is_aiter=is_aiter,
            is_fallback=is_fallback,
            timestamp_ns=time.monotonic_ns(),
        )
        with self._lock:
            self._records.append(entry)
        return entry

    def wrap(
        self,
        fn: Callable[P, R],
        backend_resolver: Callable[..., str],
        op_name: str,
    ) -> Callable[P, R]:
        """Wrap a callable to record its resolved dispatch backend on every invocation."""

        @functools.wraps(fn)
        def _wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            result = fn(*args, **kwargs)
            backend = _resolve_backend(backend_resolver, args, kwargs)
            self.record(backend=backend, op_name=op_name)
            return result

        return _wrapped

    def reset(self) -> None:
        """Clear all recorded dispatch entries."""
        with self._lock:
            self._records.clear()

    def summary(self) -> DispatchSummary:
        """Return an immutable snapshot of all recorded dispatch telemetry."""
        with self._lock:
            snapshot = tuple(self._records)

        total_calls = len(snapshot)
        aiter_calls = 0
        fallback_calls = 0
        other_calls = 0
        backend_counts: dict[str, int] = {}
        fallback_ops: list[str] = []

        for rec in snapshot:
            backend_counts[rec.backend] = backend_counts.get(rec.backend, 0) + 1
            if rec.is_aiter:
                aiter_calls += 1
            elif rec.is_fallback:
                fallback_calls += 1
                fallback_ops.append(rec.op_name)
            else:
                other_calls += 1

        aiter_kernel_pct = (
            round((aiter_calls / total_calls) * 100.0, 2) if total_calls > 0 else 0.0
        )

        return DispatchSummary(
            total_calls=total_calls,
            aiter_calls=aiter_calls,
            fallback_calls=fallback_calls,
            other_calls=other_calls,
            aiter_kernel_pct=aiter_kernel_pct,
            backend_counts=backend_counts,
            fallback_ops=tuple(fallback_ops),
            records=snapshot,
        )

    def verify(
        self,
        min_aiter_pct: float = 80.0,
        strict: bool = False,
    ) -> DispatchSummary:
        """Verify positive AITER confirmation and optionally reject any fallback call."""
        report = self.summary()
        if report.total_calls == 0:
            raise SilentFallbackError(
                "Zero kernel dispatches recorded; positive AITER confirmation failed "
                "(vacuous pass blocked)."
            )
        if strict and report.fallback_calls > 0:
            unique_ops = ", ".join(sorted(set(report.fallback_ops)))
            raise SilentFallbackError(
                f"Strict dispatch verification failed: detected {report.fallback_calls} "
                f"silent fallback call(s) on op(s): {unique_ops}."
            )
        if report.aiter_kernel_pct < min_aiter_pct:
            raise SilentFallbackError(
                f"AITER kernel dispatch share {report.aiter_kernel_pct:.2f}% is below "
                f"required minimum {min_aiter_pct:.2f}% "
                f"({report.aiter_calls}/{report.total_calls} calls)."
            )
        return report
