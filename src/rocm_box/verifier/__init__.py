# SPDX-License-Identifier: Apache-2.0
"""Gate-1 static AMDGPU ISA auditor and host CPU numerical parity bridge."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rocm_box.verifier.isa_auditor import (
        HsacoAuditReport,
        IsaRuleResult,
        KernelIsaAudit,
        OpcodeStats,
        analyze_disassembly_lines,
        audit_hsaco,
        audit_kernel_artifacts,
        extract_amdhsa_yaml,
        split_disassembly_by_kernel,
    )
    from rocm_box.verifier.parity_bridge import (
        DtypeMode,
        GateMode,
        ParityBridge,
        ShardMode,
        build_parity_library,
        detect_cxx_compiler,
        get_parity_bridge,
    )

_ISA_EXPORTS = frozenset(
    {
        "HsacoAuditReport",
        "IsaRuleResult",
        "KernelIsaAudit",
        "OpcodeStats",
        "analyze_disassembly_lines",
        "audit_hsaco",
        "audit_kernel_artifacts",
        "extract_amdhsa_yaml",
        "split_disassembly_by_kernel",
    }
)
_PARITY_EXPORTS = frozenset(
    {
        "DtypeMode",
        "GateMode",
        "ParityBridge",
        "ShardMode",
        "build_parity_library",
        "detect_cxx_compiler",
        "get_parity_bridge",
    }
)

__all__ = [
    "DtypeMode",
    "GateMode",
    "HsacoAuditReport",
    "IsaRuleResult",
    "KernelIsaAudit",
    "OpcodeStats",
    "ParityBridge",
    "ShardMode",
    "analyze_disassembly_lines",
    "audit_hsaco",
    "audit_kernel_artifacts",
    "build_parity_library",
    "detect_cxx_compiler",
    "extract_amdhsa_yaml",
    "get_parity_bridge",
    "split_disassembly_by_kernel",
]


def __getattr__(name: str) -> Any:
    if name in _ISA_EXPORTS:
        return getattr(import_module("rocm_box.verifier.isa_auditor"), name)
    if name in _PARITY_EXPORTS:
        return getattr(import_module("rocm_box.verifier.parity_bridge"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
