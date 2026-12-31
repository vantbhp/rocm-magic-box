# SPDX-License-Identifier: Apache-2.0
"""SGLang / AITER log scanner for silent fallback detection and positive dispatch confirmation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from rocm_box.planner.schema import StrictModel

_MAX_EXCERPT_LEN = 240


class LogFinding(StrictModel):
    """Single fallback or degradation match extracted from an SGLang/ROCm log."""

    rule_id: str
    severity: Literal["WARN", "ERROR"]
    line_no: int
    excerpt: str
    remediation: str


class LogAuditReport(StrictModel):
    """Aggregate audit summary for an SGLang/AITER runtime log."""

    lines_scanned: int
    findings: tuple[LogFinding, ...]
    fallback_count: int
    aiter_confirmed_hits: int
    positive_confirmation_passed: bool

    @property
    def passed(self) -> bool:
        """True iff zero hard fallbacks occurred and positive AITER confirmation passed."""
        return self.fallback_count == 0 and self.positive_confirmation_passed


@dataclass(frozen=True)
class _LogRule:
    rule_id: str
    severity: Literal["WARN", "ERROR"]
    pattern: re.Pattern[str]
    remediation: str


LOG_RULES: tuple[_LogRule, ...] = (
    _LogRule(
        rule_id="AITER_CSV_MISS",
        severity="ERROR",
        pattern=re.compile(r"not found tuned config in", re.IGNORECASE),
        remediation=(
            "Run AITER gradlib offline tuning on untuned GEMM/FMoE shapes and merge results "
            "into configs/aiter_csv/*.csv before serving."
        ),
    ),
    _LogRule(
        rule_id="AITER_TORCH_FALLBACK",
        severity="ERROR",
        pattern=re.compile(r"""libtype\s*=\s*["']?torch["']?""", re.IGNORECASE),
        remediation=(
            "Replace libtype=torch entries with tuned asm/ck AITER kernels for the target "
            "batch sizes and hidden dimensions."
        ),
    ),
    _LogRule(
        rule_id="SGLANG_TRITON_FALLBACK",
        severity="ERROR",
        pattern=re.compile(
            r"falling back to triton|using triton attention backend",
            re.IGNORECASE,
        ),
        remediation=(
            "Verify --attention-backend aiter, SGLANG_USE_AITER=1, page_size in {1, 16}, "
            "and heads_per_gpu % 16 == 0."
        ),
    ),
    _LogRule(
        rule_id="AITER_DISABLED",
        severity="ERROR",
        pattern=re.compile(r"SGLANG_USE_AITER\s*=\s*0", re.IGNORECASE),
        remediation="Set SGLANG_USE_AITER=1 in the island launch environment.",
    ),
    _LogRule(
        rule_id="OS_NUMA_BALANCING",
        severity="WARN",
        pattern=re.compile(r"NUMA balancing is enabled", re.IGNORECASE),
        remediation="Disable Linux automatic NUMA balancing: sudo sysctl -w kernel.numa_balancing=0.",
    ),
    _LogRule(
        rule_id="GPU_LOW_POWER",
        severity="WARN",
        pattern=re.compile(r"AMD GPU device\(s\).*low-power state", re.IGNORECASE),
        remediation="Lock AMD Instinct DPM clock/power profile to high performance via amd-smi.",
    ),
    _LogRule(
        rule_id="FP8_FORMAT_MISMATCH",
        severity="ERROR",
        pattern=re.compile(
            r"float8_e4m3fnuz.*float8_e4m3fn|float8_e4m3fn.*float8_e4m3fnuz|fp8.*fnuz.*mismatch",
            re.IGNORECASE,
        ),
        remediation=(
            "Align FP8 checkpoint format with GPU architecture: fnuz_e4m3 on gfx942 (CDNA3) "
            "and ocp_e4m3 on gfx950 (CDNA4)."
        ),
    ),
    _LogRule(
        rule_id="HIP_GRAPH_FALLBACK",
        severity="ERROR",
        pattern=re.compile(
            r"hipErrorStreamCapture|disable.*cuda graph|falling back to eager",
            re.IGNORECASE,
        ),
        remediation=(
            "Verify HIP Graph capture invariants: eager JIT pre-load, explicit HIP stream, "
            "pre-allocated output buffers, and zero Python tensor branching."
        ),
    ),
)

POSITIVE_AITER_PATTERN: re.Pattern[str] = re.compile(
    r"""(?<!not\s)(?:using\s+aiter|AiterAttnBackend|aiter_fused_moe|libtype\s*=\s*["']?(?:asm|ck|aiter)["']?)""",
    re.IGNORECASE,
)


def scan_sglang_log(log_text: str, min_aiter_hits: int = 0) -> LogAuditReport:
    """Scan SGLang/ROCm log text for silent fallbacks and positive AITER dispatches."""
    if min_aiter_hits < 0:
        raise ValueError("min_aiter_hits must be >= 0.")

    lines = log_text.splitlines()
    findings: list[LogFinding] = []
    aiter_confirmed_hits = 0

    for line_no, raw_line in enumerate(lines, start=1):
        line_had_negative = False
        trimmed = raw_line.strip()
        excerpt = (
            trimmed if len(trimmed) <= _MAX_EXCERPT_LEN else f"{trimmed[: _MAX_EXCERPT_LEN - 3]}..."
        )

        for rule in LOG_RULES:
            if rule.pattern.search(raw_line):
                line_had_negative = True
                findings.append(
                    LogFinding(
                        rule_id=rule.rule_id,
                        severity=rule.severity,
                        line_no=line_no,
                        excerpt=excerpt,
                        remediation=rule.remediation,
                    )
                )

        if not line_had_negative and POSITIVE_AITER_PATTERN.search(raw_line):
            aiter_confirmed_hits += 1

    fallback_count = sum(1 for item in findings if item.severity == "ERROR")
    positive_confirmation_passed = aiter_confirmed_hits >= min_aiter_hits

    return LogAuditReport(
        lines_scanned=len(lines),
        findings=tuple(findings),
        fallback_count=fallback_count,
        aiter_confirmed_hits=aiter_confirmed_hits,
        positive_confirmation_passed=positive_confirmation_passed,
    )


def scan_sglang_log_file(log_path: Path, min_aiter_hits: int = 0) -> LogAuditReport:
    """Read a log file from disk and run scan_sglang_log on its contents."""
    content = log_path.read_text(encoding="utf-8", errors="replace")
    return scan_sglang_log(content, min_aiter_hits=min_aiter_hits)
