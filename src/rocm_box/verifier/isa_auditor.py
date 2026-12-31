# SPDX-License-Identifier: Apache-2.0
"""Gate-1 Static AMDGPU ISA Auditor for AMD Instinct CDNA3 (gfx942) & CDNA4 (gfx950).

Parses COV5 AMDHSA metadata from `llvm-readobj --notes` and per-kernel AMDGCN
disassembly from `llvm-objdump -d --mcpu=<arch>` to enforce six hard hardware gates:

- ISA-01: Wave64 execution only (`.wavefront_size == 64`).
- ISA-02: Zero register spills (`private_segment_fixed_size == 0`, no dynamic stack,
          `vgpr_spill_count == 0`, `sgpr_spill_count == 0`, zero `scratch_*` /
          scratch-targeted `buffer_*` ops).
- ISA-03: Unified VGPR/AGPR & SGPR occupancy (`.vgpr_count` already accounts for
          unified VGPR+AGPR footprint on gfx942/gfx950 — never summed with `.agpr_count`).
- ISA-04: Architecture LDS budget (`65536 B` on gfx942, `163840 B` on gfx950).
- ISA-05: 128-bit vectorized global loads (`global_load_dwordx4` / `buffer_load_dwordx4` /
          `global_load_b128`) and zero `flat_load_*` / `flat_store_*` address-space fallback.
- ISA-06: Native `gfx950` MXFP4 conversion (`v_cvt_scalef32_*_fp4`, `mxfp4_cvt_ops > 0`)
          enforced on CDNA4 MXFP4 kernels.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from rocm_box.hardware.profiles import HARDWARE_PROFILES, HardwareProfile
from rocm_box.planner.schema import AcceleratorSKU, GfxArch

_ARCH_PROFILE_MAP: dict[GfxArch, HardwareProfile] = {
    GfxArch.GFX942: HARDWARE_PROFILES[AcceleratorSKU.MI300X],
    GfxArch.GFX950: HARDWARE_PROFILES[AcceleratorSKU.MI355X],
}

_OBJDUMP_SYM_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
_ASM_LABEL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.$@]*):\s*$")
_PC_PREFIX_RE = re.compile(r"^[0-9a-fA-F]+:\s*")
_COMMENT_RE = re.compile(r"(?://|;).*$")

_VEC_GLOBAL_LOAD_RE = re.compile(
    r"^(?:global_load_dwordx4|buffer_load_dwordx4|global_load_b128)\b"
)
_VEC_GLOBAL_STORE_RE = re.compile(
    r"^(?:global_store_dwordx4|buffer_store_dwordx4|global_store_b128)\b"
)
_FLAT_MEM_RE = re.compile(r"^flat_(?:load|store)_[a-z0-9_]+\b")
_SCRATCH_MEM_RE = re.compile(r"^scratch_(?:load|store)_[a-z0-9_]+\b")
_BUFFER_SCRATCH_RE = re.compile(r"^buffer_(?:load|store)_[a-z0-9_]+\b.*\bscratch\b")
_WAITCNT_GFX950_RE = re.compile(r"^s_wait_(?:loadcnt|dscnt|storecnt|kmcnt|tensorcnt)\b")
_WAITCNT_LEGACY_RE = re.compile(r"^s_waitcnt(?:_[a-z0-9_]+)?\b")
_MXFP4_CVT_RE = re.compile(r"^v_cvt_scalef32_[a-z0-9_]*fp4[a-z0-9_]*\b")
_INSTR_MNEMONIC_RE = re.compile(r"^[a-z][a-z0-9_.]*\b")

_YAML_START_RE = re.compile(r"^(?:.*AMDGPU Metadata:\s*)?---\s*$")
_YAML_END_RE = re.compile(r"^\.\.\.\s*$")


class StrictAuditorModel(BaseModel):
    """Frozen, extra-forbidding Pydantic v2 base for ISA audit artifacts."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class OpcodeStats(StrictAuditorModel):
    """Per-kernel instruction counts extracted from AMDGCN disassembly."""

    vector_global_loads: int = Field(ge=0)
    vector_global_stores: int = Field(ge=0)
    flat_mem_ops: int = Field(ge=0)
    scratch_mem_ops: int = Field(ge=0)
    waitcnt_legacy_ops: int = Field(ge=0)
    waitcnt_gfx950_ops: int = Field(ge=0)
    mxfp4_cvt_ops: int = Field(ge=0)
    total_instructions: int = Field(ge=0)


class IsaRuleResult(StrictAuditorModel):
    """Single deterministic ISA audit rule verdict."""

    rule_id: str
    passed: bool
    observed: str
    threshold: str
    detail: str


class KernelIsaAudit(StrictAuditorModel):
    """Full static ISA audit report for a single kernel symbol."""

    kernel_name: str
    symbol_name: str
    arch: GfxArch
    wavefront_size: int
    vgpr_count: int
    agpr_count: int
    sgpr_count: int
    vgpr_spill_count: int
    sgpr_spill_count: int
    private_segment_fixed_size: int
    group_segment_fixed_size: int
    uses_dynamic_stack: bool
    max_flat_workgroup_size: int
    total_vec_regs_allocated: int
    estimated_waves_per_simd: int
    opcode_stats: OpcodeStats
    rules: tuple[IsaRuleResult, ...]
    passed: bool
    failed_rule_ids: tuple[str, ...]


class HsacoAuditReport(StrictAuditorModel):
    """Top-level Gate-1 static ISA audit report for an `.hsaco` code object."""

    hsaco_path: str
    arch: GfxArch
    passed: bool
    kernels: tuple[KernelIsaAudit, ...]
    failed_rule_ids: tuple[str, ...]


def _align_up(value: int, granule: int) -> int:
    if value <= 0:
        return 0
    return ((value + granule - 1) // granule) * granule


def _resolve_arch(arch: GfxArch | str) -> GfxArch:
    if isinstance(arch, GfxArch):
        return arch
    return GfxArch(arch.lower())


def _resolve_llvm_tool(tool_name: str, explicit_path: str | None = None) -> str:
    if explicit_path:
        return explicit_path

    env_bin = os.environ.get("ROCM_LLVM_BIN")
    if env_bin:
        candidate = Path(env_bin) / tool_name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)

    rocm_candidate = Path("/opt/rocm/lib/llvm/bin") / tool_name
    if rocm_candidate.is_file() and os.access(rocm_candidate, os.X_OK):
        return str(rocm_candidate)

    found = shutil.which(tool_name)
    if found:
        return found

    raise FileNotFoundError(
        f"Unable to locate `{tool_name}` (checked ROCM_LLVM_BIN, "
        f"/opt/rocm/lib/llvm/bin/{tool_name}, and PATH)."
    )


def extract_amdhsa_yaml(notes_text: str) -> dict[str, Any]:
    """Extract and parse the AMDHSA COV5 YAML metadata block from `llvm-readobj --notes`."""
    lines = notes_text.splitlines()
    collecting = False
    yaml_lines: list[str] = []

    for line in lines:
        if not collecting:
            if _YAML_START_RE.match(line):
                collecting = True
                yaml_lines = ["---"]
            continue

        if _YAML_END_RE.match(line):
            yaml_lines.append("...")
            break
        yaml_lines.append(line)

    if len(yaml_lines) <= 1:
        raise ValueError("No AMDHSA YAML metadata block (`---` ... `...`) found in notes output.")

    body = textwrap.dedent("\n".join(yaml_lines[1:]))
    doc_text = "---\n" + body
    parsed = yaml.safe_load(doc_text)
    if not isinstance(parsed, dict) or "amdhsa.kernels" not in parsed:
        raise ValueError("Parsed AMDHSA metadata YAML does not contain `amdhsa.kernels`.")

    kernels = parsed.get("amdhsa.kernels")
    if not isinstance(kernels, list) or len(kernels) == 0:
        raise ValueError("`amdhsa.kernels` in AMDHSA metadata is empty or malformed.")

    return parsed


def split_disassembly_by_kernel(disasm_text: str) -> dict[str, list[str]]:
    """Split `llvm-objdump -d` output into per-kernel instruction line lists."""
    kernels: dict[str, list[str]] = {}
    current_symbol: str | None = None

    for raw_line in disasm_text.splitlines():
        sym_match = _OBJDUMP_SYM_RE.match(raw_line)
        if sym_match:
            current_symbol = sym_match.group(1)
            kernels.setdefault(current_symbol, [])
            continue

        if not raw_line.startswith((" ", "\t")):
            label_match = _ASM_LABEL_RE.match(raw_line)
            if label_match:
                label = label_match.group(1)
                if not label.startswith("."):
                    current_symbol = label
                    kernels.setdefault(current_symbol, [])
                continue

        if current_symbol is not None:
            kernels[current_symbol].append(raw_line)

    return kernels


def _normalize_instruction_line(raw_line: str) -> str:
    stripped = _COMMENT_RE.sub("", raw_line).strip()
    if not stripped:
        return ""
    stripped = _PC_PREFIX_RE.sub("", stripped).strip()
    if not stripped or stripped.endswith(":") or stripped.startswith("."):
        return ""
    return stripped.lower()


def analyze_disassembly_lines(lines: Sequence[str]) -> OpcodeStats:
    """Count key AMDGCN vector/flat/scratch/waitcnt/FP4 instructions in a kernel body."""
    vec_loads = 0
    vec_stores = 0
    flat_ops = 0
    scratch_ops = 0
    wait_legacy = 0
    wait_gfx950 = 0
    mxfp4_ops = 0
    total_instr = 0

    for raw_line in lines:
        instr = _normalize_instruction_line(raw_line)
        if not instr or not _INSTR_MNEMONIC_RE.match(instr):
            continue

        total_instr += 1
        if _VEC_GLOBAL_LOAD_RE.match(instr):
            vec_loads += 1
        elif _VEC_GLOBAL_STORE_RE.match(instr):
            vec_stores += 1

        if _FLAT_MEM_RE.match(instr):
            flat_ops += 1

        if _SCRATCH_MEM_RE.match(instr) or _BUFFER_SCRATCH_RE.match(instr):
            scratch_ops += 1

        if _WAITCNT_GFX950_RE.match(instr):
            wait_gfx950 += 1
        elif _WAITCNT_LEGACY_RE.match(instr):
            wait_legacy += 1

        if _MXFP4_CVT_RE.match(instr):
            mxfp4_ops += 1

    return OpcodeStats(
        vector_global_loads=vec_loads,
        vector_global_stores=vec_stores,
        flat_mem_ops=flat_ops,
        scratch_mem_ops=scratch_ops,
        waitcnt_legacy_ops=wait_legacy,
        waitcnt_gfx950_ops=wait_gfx950,
        mxfp4_cvt_ops=mxfp4_ops,
        total_instructions=total_instr,
    )


def _lookup_kernel_disasm(
    disasm_by_symbol: Mapping[str, list[str]],
    kernel_name: str,
    symbol_name: str,
) -> list[str]:
    for candidate in (kernel_name, symbol_name, symbol_name.removesuffix(".kd")):
        if candidate in disasm_by_symbol:
            return disasm_by_symbol[candidate]
    return []


def _as_int(meta: Mapping[str, Any], key: str, default: int = 0) -> int:
    val = meta.get(key, default)
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int):
        return val
    return int(str(val))


def _as_bool(meta: Mapping[str, Any], key: str, default: bool = False) -> bool:
    val = meta.get(key, default)
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val != 0
    return str(val).strip().lower() in {"1", "true", "yes"}


def _audit_single_kernel(
    meta: Mapping[str, Any],
    disasm_by_symbol: Mapping[str, list[str]],
    arch: GfxArch,
    *,
    max_vgprs: int,
    min_waves_per_simd: int,
    require_vector_load: bool,
    require_mxfp4_cvt: bool | None = None,
) -> KernelIsaAudit:
    profile = _ARCH_PROFILE_MAP[arch]

    kernel_name = str(meta.get(".name", "<unnamed>"))
    symbol_name = str(meta.get(".symbol", kernel_name))
    wavefront_size = _as_int(meta, ".wavefront_size", 0)
    vgpr_count = _as_int(meta, ".vgpr_count", 0)
    agpr_count = _as_int(meta, ".agpr_count", 0)
    sgpr_count = _as_int(meta, ".sgpr_count", 0)
    vgpr_spill_count = _as_int(meta, ".vgpr_spill_count", 0)
    sgpr_spill_count = _as_int(meta, ".sgpr_spill_count", 0)
    private_seg = _as_int(meta, ".private_segment_fixed_size", 0)
    lds_bytes = _as_int(meta, ".group_segment_fixed_size", 0)
    uses_dynamic_stack = _as_bool(meta, ".uses_dynamic_stack", False)
    max_flat_wg = _as_int(meta, ".max_flat_workgroup_size", 256)

    disasm_lines = _lookup_kernel_disasm(disasm_by_symbol, kernel_name, symbol_name)
    opcode_stats = analyze_disassembly_lines(disasm_lines)

    # ISA-01: Wave64 execution only
    isa01_pass = wavefront_size == profile.wavefront_size
    rule_isa01 = IsaRuleResult(
        rule_id="ISA-01",
        passed=isa01_pass,
        observed=f"wavefront_size={wavefront_size}",
        threshold=f"== {profile.wavefront_size}",
        detail="CDNA3/CDNA4 requires native Wave64 execution."
        if isa01_pass
        else f"Expected Wave64, observed wavefront_size={wavefront_size}.",
    )

    # ISA-02: Zero register / stack spills (VGPR + SGPR + private scratch + asm scratch ops)
    isa02_pass = (
        private_seg == 0
        and not uses_dynamic_stack
        and vgpr_spill_count == 0
        and sgpr_spill_count == 0
        and opcode_stats.scratch_mem_ops == 0
    )
    rule_isa02 = IsaRuleResult(
        rule_id="ISA-02",
        passed=isa02_pass,
        observed=(
            f"private_seg={private_seg}B, dynamic_stack={uses_dynamic_stack}, "
            f"vgpr_spill={vgpr_spill_count}, sgpr_spill={sgpr_spill_count}, "
            f"scratch_ops={opcode_stats.scratch_mem_ops}"
        ),
        threshold=(
            "private_seg==0, dynamic_stack==False, vgpr_spill==0, "
            "sgpr_spill==0, scratch_ops==0"
        ),
        detail="Zero private scratch memory and zero VGPR/SGPR spill instructions."
        if isa02_pass
        else "Detected VGPR/SGPR register spill or private scratch memory usage.",
    )

    # ISA-03: Unified VGPR/AGPR & SGPR occupancy (never double-count .vgpr_count + .agpr_count!)
    total_vec_regs = _align_up(max(8, vgpr_count), 8)
    sgpr_alloc = _align_up(max(16, sgpr_count), 16)
    waves_vec = profile.unified_vec_regs_per_simd // total_vec_regs
    waves_sgpr = profile.sgprs_per_simd // sgpr_alloc

    if lds_bytes <= 0:
        waves_lds = 8
    else:
        lds_alloc = _align_up(lds_bytes, profile.lds_alloc_granule_bytes)
        if lds_alloc > profile.lds_bytes_per_cu:
            waves_lds = 0
        else:
            max_wg_per_cu = profile.lds_bytes_per_cu // lds_alloc
            waves_per_wg = max(1, (max(64, max_flat_wg) + 63) // 64)
            # When at least 1 workgroup fits in CU LDS, at least 1 wave can reside on a SIMD
            # (avoid floor-division bug `(1 * 1) // 4 == 0` when max_wg_per_cu >= 1).
            waves_lds = min(8, max(1, (max_wg_per_cu * waves_per_wg) // 4)) if max_wg_per_cu >= 1 else 0

    waves_simd = min(8, waves_vec, waves_sgpr, waves_lds)
    effective_vgpr_limit = min(profile.max_vgprs_per_lane, max_vgprs)
    isa03_pass = (
        vgpr_count <= effective_vgpr_limit
        and agpr_count <= profile.max_agprs_per_lane
        and sgpr_count <= profile.max_sgprs_per_wave
        and waves_simd >= min_waves_per_simd
    )
    rule_isa03 = IsaRuleResult(
        rule_id="ISA-03",
        passed=isa03_pass,
        observed=(
            f"vgpr={vgpr_count} (unified_alloc={total_vec_regs}), agpr={agpr_count}, "
            f"sgpr={sgpr_count}, waves_per_simd={waves_simd}"
        ),
        threshold=(
            f"vgpr<={effective_vgpr_limit}, agpr<={profile.max_agprs_per_lane}, "
            f"sgpr<={profile.max_sgprs_per_wave}, waves_per_simd>={min_waves_per_simd}"
        ),
        detail="Unified VGPR/AGPR and SGPR budgets meet occupancy target."
        if isa03_pass
        else "Register pressure or LDS footprint violates occupancy/register limits.",
    )

    # ISA-04: Architecture LDS budget
    max_lds = profile.lds_bytes_per_cu
    isa04_pass = lds_bytes <= max_lds
    rule_isa04 = IsaRuleResult(
        rule_id="ISA-04",
        passed=isa04_pass,
        observed=f"lds_bytes={lds_bytes}B",
        threshold=f"<= {max_lds}B ({arch.value}, granule={profile.lds_alloc_granule_bytes}B)",
        detail=f"Static LDS usage within {arch.value} CU limit."
        if isa04_pass
        else f"Static LDS ({lds_bytes}B) exceeds {arch.value} CU limit ({max_lds}B).",
    )

    # ISA-05: 128-bit vectorized global loads & zero flat_load/flat_store overhead
    if require_vector_load:
        isa05_pass = opcode_stats.vector_global_loads >= 1 and opcode_stats.flat_mem_ops == 0
        isa05_threshold = "vector_global_loads>=1 and flat_mem_ops==0"
    else:
        isa05_pass = opcode_stats.flat_mem_ops == 0
        isa05_threshold = "flat_mem_ops==0 (vector_global_loads optional)"

    rule_isa05 = IsaRuleResult(
        rule_id="ISA-05",
        passed=isa05_pass,
        observed=(
            f"vector_global_loads={opcode_stats.vector_global_loads}, "
            f"vector_global_stores={opcode_stats.vector_global_stores}, "
            f"flat_mem_ops={opcode_stats.flat_mem_ops}"
        ),
        threshold=isa05_threshold,
        detail="128-bit global vector loads verified with zero flat address-space ops."
        if isa05_pass
        else "Missing 128-bit global vector load or detected forbidden flat_load/flat_store ops.",
    )

    # ISA-06: Native CDNA4 (gfx950) MXFP4 scaled conversion instruction verification
    is_mxfp4_kernel = "mxfp4" in kernel_name.lower() or "mxfp4" in symbol_name.lower()
    enforce_mxfp4 = (
        require_mxfp4_cvt
        if require_mxfp4_cvt is not None
        else (arch == GfxArch.GFX950 and is_mxfp4_kernel)
    )
    if enforce_mxfp4:
        isa06_pass = opcode_stats.mxfp4_cvt_ops > 0
        rule_isa06 = IsaRuleResult(
            rule_id="ISA-06",
            passed=isa06_pass,
            observed=f"mxfp4_cvt_ops={opcode_stats.mxfp4_cvt_ops}",
            threshold="mxfp4_cvt_ops>=1 (v_cvt_scalef32_*_fp4 on gfx950)",
            detail="Native gfx950 v_cvt_scalef32_*_fp4 hardware conversion verified."
            if isa06_pass
            else "Expected native gfx950 v_cvt_scalef32_*_fp4 instruction(s) in MXFP4 kernel; observed 0 (silent ALU fallback).",
        )
        rules: tuple[IsaRuleResult, ...] = (
            rule_isa01,
            rule_isa02,
            rule_isa03,
            rule_isa04,
            rule_isa05,
            rule_isa06,
        )
    else:
        rules = (rule_isa01, rule_isa02, rule_isa03, rule_isa04, rule_isa05)

    failed = tuple(r.rule_id for r in rules if not r.passed)

    return KernelIsaAudit(
        kernel_name=kernel_name,
        symbol_name=symbol_name,
        arch=arch,
        wavefront_size=wavefront_size,
        vgpr_count=vgpr_count,
        agpr_count=agpr_count,
        sgpr_count=sgpr_count,
        vgpr_spill_count=vgpr_spill_count,
        sgpr_spill_count=sgpr_spill_count,
        private_segment_fixed_size=private_seg,
        group_segment_fixed_size=lds_bytes,
        uses_dynamic_stack=uses_dynamic_stack,
        max_flat_workgroup_size=max_flat_wg,
        total_vec_regs_allocated=total_vec_regs,
        estimated_waves_per_simd=waves_simd,
        opcode_stats=opcode_stats,
        rules=rules,
        passed=len(failed) == 0,
        failed_rule_ids=failed,
    )


def audit_kernel_artifacts(
    notes_text: str,
    disasm_text: str,
    arch: GfxArch | str,
    hsaco_path: str = "<memory>",
    *,
    max_vgprs: int = 128,
    min_waves_per_simd: int = 4,
    require_vector_load: bool = True,
    require_mxfp4_cvt: bool | None = None,
) -> HsacoAuditReport:
    """Audit pre-extracted `llvm-readobj --notes` and `llvm-objdump -d` outputs."""
    resolved_arch = _resolve_arch(arch)
    metadata = extract_amdhsa_yaml(notes_text)
    disasm_by_symbol = split_disassembly_by_kernel(disasm_text)

    kernel_entries: list[Mapping[str, Any]] = metadata["amdhsa.kernels"]
    audits = tuple(
        _audit_single_kernel(
            entry,
            disasm_by_symbol,
            resolved_arch,
            max_vgprs=max_vgprs,
            min_waves_per_simd=min_waves_per_simd,
            require_vector_load=require_vector_load,
            require_mxfp4_cvt=require_mxfp4_cvt,
        )
        for entry in kernel_entries
    )

    seen_failed: list[str] = []
    for k in audits:
        for rule_id in k.failed_rule_ids:
            if rule_id not in seen_failed:
                seen_failed.append(rule_id)

    return HsacoAuditReport(
        hsaco_path=hsaco_path,
        arch=resolved_arch,
        passed=all(k.passed for k in audits),
        kernels=audits,
        failed_rule_ids=tuple(seen_failed),
    )


def audit_hsaco(
    hsaco_path: Path | str,
    arch: GfxArch | str,
    *,
    max_vgprs: int = 128,
    min_waves_per_simd: int = 4,
    require_vector_load: bool = True,
    require_mxfp4_cvt: bool | None = None,
    llvm_readobj: str | None = None,
    llvm_objdump: str | None = None,
) -> HsacoAuditReport:
    """Run `llvm-readobj --notes` and `llvm-objdump -d` on an `.hsaco` and audit all kernels."""
    path = Path(hsaco_path)
    if not path.is_file():
        raise FileNotFoundError(f"HSACO file not found: {path}")

    resolved_arch = _resolve_arch(arch)
    readobj_bin = _resolve_llvm_tool("llvm-readobj", llvm_readobj)
    objdump_bin = _resolve_llvm_tool("llvm-objdump", llvm_objdump)

    notes_proc = subprocess.run(
        [readobj_bin, "--notes", str(path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    disasm_proc = subprocess.run(
        [objdump_bin, "-d", f"--mcpu={resolved_arch.value}", str(path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )

    return audit_kernel_artifacts(
        notes_proc.stdout,
        disasm_proc.stdout,
        resolved_arch,
        hsaco_path=str(path),
        max_vgprs=max_vgprs,
        min_waves_per_simd=min_waves_per_simd,
        require_vector_load=require_vector_load,
        require_mxfp4_cvt=require_mxfp4_cvt,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rocm_box.verifier.isa_auditor",
        description="Gate-1 Static AMDGPU ISA Auditor for gfx942 / gfx950 HSACO binaries.",
    )
    parser.add_argument("hsaco", type=Path, help="Path to compiled AMDGPU .hsaco file.")
    parser.add_argument(
        "--arch",
        required=True,
        choices=[GfxArch.GFX942.value, GfxArch.GFX950.value],
        help="Target AMDGPU architecture.",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        type=Path,
        default=None,
        help="Optional output path to write structured JSON audit report.",
    )
    parser.add_argument(
        "--allow-no-vec",
        action="store_true",
        help="Allow kernels without 128-bit vector global loads (still forbids flat_load/store).",
    )
    parser.add_argument(
        "--max-vgprs",
        type=int,
        default=128,
        help="Maximum unified VGPR count per lane (default: 128).",
    )
    parser.add_argument(
        "--min-waves",
        type=int,
        default=4,
        help="Minimum estimated Wave64 occupancy per SIMD (default: 4).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Gate-1 static ISA auditing."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        report = audit_hsaco(
            args.hsaco,
            args.arch,
            max_vgprs=args.max_vgprs,
            min_waves_per_simd=args.min_waves,
            require_vector_load=not args.allow_no_vec,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    status = "PASS" if report.passed else "FAIL"
    print(f"[{status}] {report.hsaco_path} ({report.arch.value})")
    for k in report.kernels:
        k_status = "PASS" if k.passed else f"FAIL ({', '.join(k.failed_rule_ids)})"
        print(
            f"  - {k.kernel_name}: {k_status} | wave={k.wavefront_size} "
            f"vgpr={k.vgpr_count} agpr={k.agpr_count} sgpr={k.sgpr_count} "
            f"lds={k.group_segment_fixed_size}B priv={k.private_segment_fixed_size}B "
            f"waves/simd={k.estimated_waves_per_simd} "
            f"vec_ld={k.opcode_stats.vector_global_loads} "
            f"flat={k.opcode_stats.flat_mem_ops} scratch={k.opcode_stats.scratch_mem_ops} "
            f"mxfp4_cvt={k.opcode_stats.mxfp4_cvt_ops}"
        )
        for rule in k.rules:
            if not rule.passed:
                print(
                    f"      FAIL [{rule.rule_id}]: observed({rule.observed}) "
                    f"expected({rule.threshold}) -- {rule.detail}",
                    file=sys.stderr,
                )

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
