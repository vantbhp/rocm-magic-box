# SPDX-License-Identifier: Apache-2.0
"""AITER silent fallback auditing, log scanning, and positive dispatch verification."""

from rocm_box.fallback.csv_auditor import (
    A4W4_GEMM_CSV,
    A8W8_GEMM_CSV,
    AWQ_GEMM_CSV,
    BF16_GEMM_CSV,
    TUNED_FMOE_CSV,
    CsvAuditReport,
    ShapeAuditEntry,
    audit_stack_shapes,
)
from rocm_box.fallback.log_scanner import (
    LOG_RULES,
    POSITIVE_AITER_PATTERN,
    LogAuditReport,
    LogFinding,
    scan_sglang_log,
    scan_sglang_log_file,
)
from rocm_box.fallback.spy import (
    DispatchRecord,
    DispatchSpy,
    DispatchSummary,
    SilentFallbackError,
)

__all__ = [
    "A4W4_GEMM_CSV",
    "A8W8_GEMM_CSV",
    "AWQ_GEMM_CSV",
    "BF16_GEMM_CSV",
    "LOG_RULES",
    "POSITIVE_AITER_PATTERN",
    "TUNED_FMOE_CSV",
    "CsvAuditReport",
    "DispatchRecord",
    "DispatchSpy",
    "DispatchSummary",
    "LogAuditReport",
    "LogFinding",
    "ShapeAuditEntry",
    "SilentFallbackError",
    "audit_stack_shapes",
    "scan_sglang_log",
    "scan_sglang_log_file",
]
