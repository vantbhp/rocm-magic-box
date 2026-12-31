# SPDX-License-Identifier: Apache-2.0
"""Unit and offline ROCm Docker integration tests for Gate-1 Static ISA Auditor."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from rocm_box.planner.schema import GfxArch
from rocm_box.verifier.isa_auditor import (
    analyze_disassembly_lines,
    audit_hsaco,
    audit_kernel_artifacts,
    extract_amdhsa_yaml,
    main,
    split_disassembly_by_kernel,
)


def _make_cov5_notes(
    *,
    arch: str = "gfx942",
    kernels: list[dict[str, object]],
) -> str:
    """Render realistic `llvm-readobj --notes` COV5 AMDHSA metadata."""
    lines = [
        f"File: build/sample.{arch}.hsaco",
        "Format: elf64-amdgpu",
        "Arch: amdgcn",
        "AddressSize: 64bit",
        "",
        "Notes [",
        "  NoteSection {",
        "    Name: .note",
        "    Note {",
        "      Owner: AMDGPU",
        "      Type: NT_AMDGPU_METADATA (AMDGPU Metadata)",
        "      AMDGPU Metadata: ---",
        "amdhsa.kernels:",
    ]
    for k in kernels:
        name = k.get("name", "sample_kernel")
        symbol = k.get("symbol", f"{name}.kd")
        lines.extend(
            [
                f"  - .agpr_count:     {k.get('agpr_count', 0)}",
                f"    .group_segment_fixed_size: {k.get('lds', 0)}",
                "    .kernarg_segment_align: 8",
                "    .kernarg_segment_size: 96",
                f"    .max_flat_workgroup_size: {k.get('max_wg', 256)}",
                f"    .name:           {name}",
                f"    .private_segment_fixed_size: {k.get('private_seg', 0)}",
                f"    .sgpr_count:     {k.get('sgpr_count', 32)}",
                f"    .sgpr_spill_count: {k.get('sgpr_spill_count', 0)}",
                f"    .symbol:         {symbol}",
                f"    .uses_dynamic_stack: {'true' if k.get('dynamic_stack', False) else 'false'}",
                f"    .vgpr_count:     {k.get('vgpr_count', 48)}",
                f"    .vgpr_spill_count: {k.get('vgpr_spill_count', 0)}",
                f"    .wavefront_size: {k.get('wavefront_size', 64)}",
            ]
        )
    lines.extend(
        [
            f"amdhsa.target:   amdgcn-amd-amdhsa--{arch}",
            "amdhsa.version:",
            "  - 1",
            "  - 2",
            "...",
            "    }",
            "  }",
            "]",
        ]
    )
    return "\n".join(lines) + "\n"


def _make_disasm(symbol: str, instructions: list[str]) -> str:
    body = "\n".join(f"\t{instr}" for instr in instructions)
    return (
        "build/sample.hsaco:\tfile format elf64-amdgpu\n\n"
        "Disassembly of section .text:\n\n"
        f"0000000000001000 <{symbol}>:\n"
        f"{body}\n"
    )


def test_clean_gfx942_and_gfx950_pass_all_five_rules() -> None:
    notes_942 = _make_cov5_notes(
        arch="gfx942",
        kernels=[{"name": "engram_hbm_gather", "vgpr_count": 48, "sgpr_count": 32, "lds": 0}],
    )
    disasm_942 = _make_disasm(
        "engram_hbm_gather",
        [
            "s_load_dwordx4 s[4:7], s[0:1], 0x0                  // 00001000: C00A0100",
            "s_waitcnt lgkmcnt(0)",
            "global_load_dwordx4 v[4:7], v[0:1], off             // 00001008: DC5C8000",
            "s_waitcnt vmcnt(0)",
            "global_store_dwordx4 v[2:3], v[4:7], off            // 00001014: DC748000",
            "s_endpgm",
        ],
    )
    rep_942 = audit_kernel_artifacts(notes_942, disasm_942, GfxArch.GFX942)
    assert rep_942.passed
    assert rep_942.failed_rule_ids == ()
    assert len(rep_942.kernels) == 1
    k942 = rep_942.kernels[0]
    assert k942.wavefront_size == 64
    assert k942.total_vec_regs_allocated == 48
    assert k942.estimated_waves_per_simd == 8
    assert k942.opcode_stats.vector_global_loads == 1
    assert k942.opcode_stats.vector_global_stores == 1
    assert k942.opcode_stats.flat_mem_ops == 0
    assert k942.opcode_stats.scratch_mem_ops == 0
    assert k942.opcode_stats.waitcnt_legacy_ops == 2

    # gfx950 with extended waitcnt opcodes + native MXFP4 conversion + 16B LDS
    notes_950 = _make_cov5_notes(
        arch="gfx950",
        kernels=[
            {"name": "glm_loop_fused_pass_bf16", "vgpr_count": 56, "sgpr_count": 40, "lds": 16},
            {"name": "glm_loop_fused_pass_mxfp4", "vgpr_count": 64, "sgpr_count": 44, "lds": 16},
        ],
    )
    disasm_950 = (
        _make_disasm(
            "glm_loop_fused_pass_bf16",
            [
                "global_load_b128 v[4:7], v[0:1], off",
                "s_wait_loadcnt 0x0",
                "ds_write_b32 v8, v9",
                "s_wait_dscnt 0x0",
                "global_store_b128 v[2:3], v[4:7], off",
                "s_wait_storecnt 0x0",
                "s_endpgm",
            ],
        )
        + "\n0000000000002000 <glm_loop_fused_pass_mxfp4>:\n"
        + "\tglobal_load_dwordx4 v[4:7], v[0:1], off\n"
        + "\ts_wait_loadcnt 0x0\n"
        + "\tv_cvt_scalef32_pk_f32_fp4 v[8:9], v4, s12\n"
        + "\ts_wait_kmcnt 0x0\n"
        + "\ts_wait_tensorcnt 0x0\n"
        + "\tglobal_store_dwordx4 v[2:3], v[8:11], off\n"
        + "\ts_endpgm\n"
    )
    rep_950 = audit_kernel_artifacts(notes_950, disasm_950, GfxArch.GFX950)
    assert rep_950.passed
    assert len(rep_950.kernels) == 2
    assert rep_950.kernels[0].opcode_stats.waitcnt_gfx950_ops == 3
    assert rep_950.kernels[1].opcode_stats.waitcnt_gfx950_ops == 3
    assert rep_950.kernels[1].opcode_stats.mxfp4_cvt_ops == 1


def test_isa01_wave32_rejection() -> None:
    notes = _make_cov5_notes(
        arch="gfx942",
        kernels=[{"name": "bad_wave32", "wavefront_size": 32}],
    )
    disasm = _make_disasm("bad_wave32", ["global_load_dwordx4 v[0:3], v[4:5], off", "s_endpgm"])
    report = audit_kernel_artifacts(notes, disasm, GfxArch.GFX942)
    assert not report.passed
    assert report.failed_rule_ids == ("ISA-01",)


def test_isa02_spill_rejection_metadata_and_disassembly() -> None:
    # 1) Metadata private_segment_fixed_size > 0
    notes_priv = _make_cov5_notes(
        arch="gfx942",
        kernels=[{"name": "spill_meta", "private_seg": 1024}],
    )
    disasm_clean = _make_disasm(
        "spill_meta", ["global_load_dwordx4 v[0:3], v[4:5], off", "s_endpgm"]
    )
    rep_priv = audit_kernel_artifacts(notes_priv, disasm_clean, GfxArch.GFX942)
    assert not rep_priv.passed
    assert "ISA-02" in rep_priv.failed_rule_ids

    # 2) Disassembly scratch_store_dword even when metadata says private_seg=0
    notes_zero = _make_cov5_notes(
        arch="gfx950",
        kernels=[{"name": "spill_asm", "private_seg": 0}],
    )
    disasm_scratch = _make_disasm(
        "spill_asm",
        [
            "global_load_dwordx4 v[0:3], v[4:5], off",
            "scratch_store_dword off, v0, s32 offset:16",
            "scratch_load_dword v1, off, s32 offset:16",
            "s_endpgm",
        ],
    )
    rep_asm = audit_kernel_artifacts(notes_zero, disasm_scratch, GfxArch.GFX950)
    assert not rep_asm.passed
    assert rep_asm.failed_rule_ids == ("ISA-02",)
    assert rep_asm.kernels[0].opcode_stats.scratch_mem_ops == 2

    # 3) Legacy MUBUF buffer_store_dword targeting scratch
    disasm_buf_scratch = _make_disasm(
        "spill_asm",
        [
            "global_load_dwordx4 v[0:3], v[4:5], off",
            "buffer_store_dword v0, v1, s[0:3], s32 offen ; scratch write",
            "buffer_load_dword v2, v1, s[0:3], scratch offen",
            "s_endpgm",
        ],
    )
    rep_buf = audit_kernel_artifacts(notes_zero, disasm_buf_scratch, GfxArch.GFX942)
    assert not rep_buf.passed
    assert rep_buf.failed_rule_ids == ("ISA-02",)
    # Comment-only `; scratch write` must NOT count; real operand `scratch` MUST count
    assert rep_buf.kernels[0].opcode_stats.scratch_mem_ops == 1

    # 4) Dynamic stack or vgpr_spill_count > 0
    notes_dyn = _make_cov5_notes(
        arch="gfx942",
        kernels=[{"name": "spill_dyn", "dynamic_stack": True, "vgpr_spill_count": 4}],
    )
    disasm_dyn = _make_disasm("spill_dyn", ["global_load_dwordx4 v[0:3], v[4:5], off", "s_endpgm"])
    rep_dyn = audit_kernel_artifacts(notes_dyn, disasm_dyn, GfxArch.GFX942)
    assert not rep_dyn.passed
    assert rep_dyn.failed_rule_ids == ("ISA-02",)


def test_isa03_unified_vgpr_agpr_no_double_counting_and_high_reg_fail() -> None:
    # CRITICAL /hoi-dong fix: on gfx942/gfx950, .vgpr_count already includes unified AGPR footprint.
    # vgpr_count=64, agpr_count=32 => total_vec_regs MUST be 64 (NOT 96!), giving 512//64 = 8 waves/SIMD.
    notes_unified = _make_cov5_notes(
        arch="gfx942",
        kernels=[{"name": "mfma_unified", "vgpr_count": 64, "agpr_count": 32, "sgpr_count": 48}],
    )
    disasm = _make_disasm("mfma_unified", ["global_load_dwordx4 v[0:3], v[4:5], off", "s_endpgm"])
    rep_unified = audit_kernel_artifacts(notes_unified, disasm, GfxArch.GFX942)
    assert rep_unified.passed
    k = rep_unified.kernels[0]
    assert k.total_vec_regs_allocated == 64
    assert k.estimated_waves_per_simd == 8

    # High VGPR count (160) fails ISA-03 (exceeds default max_vgprs=128 and drops waves/SIMD to 3 < 4)
    notes_high = _make_cov5_notes(
        arch="gfx950",
        kernels=[{"name": "vgpr_heavy", "vgpr_count": 160, "agpr_count": 0, "sgpr_count": 48}],
    )
    disasm_high = _make_disasm("vgpr_heavy", ["global_load_dwordx4 v[0:3], v[4:5], off", "s_endpgm"])
    rep_high = audit_kernel_artifacts(notes_high, disasm_high, GfxArch.GFX950)
    assert not rep_high.passed
    assert rep_high.failed_rule_ids == ("ISA-03",)
    assert rep_high.kernels[0].estimated_waves_per_simd == 3


def test_isa04_lds_boundaries_gfx942_vs_gfx950() -> None:
    disasm = _make_disasm("lds_kernel", ["global_load_dwordx4 v[0:3], v[4:5], off", "s_endpgm"])

    # 65536B passes ISA-04 on gfx942; 65537B fails ISA-04 on gfx942
    rep_942_exact = audit_kernel_artifacts(
        _make_cov5_notes(arch="gfx942", kernels=[{"name": "lds_kernel", "lds": 65536}]),
        disasm,
        GfxArch.GFX942,
        min_waves_per_simd=1,
    )
    assert rep_942_exact.passed

    rep_942_over = audit_kernel_artifacts(
        _make_cov5_notes(arch="gfx942", kernels=[{"name": "lds_kernel", "lds": 65537}]),
        disasm,
        GfxArch.GFX942,
        min_waves_per_simd=0,
    )
    assert not rep_942_over.passed
    assert "ISA-04" in rep_942_over.failed_rule_ids

    # 163840B passes ISA-04 on gfx950; 163841B fails ISA-04 on gfx950
    rep_950_exact = audit_kernel_artifacts(
        _make_cov5_notes(arch="gfx950", kernels=[{"name": "lds_kernel", "lds": 163840}]),
        disasm,
        GfxArch.GFX950,
        min_waves_per_simd=1,
    )
    assert rep_950_exact.passed

    rep_950_over = audit_kernel_artifacts(
        _make_cov5_notes(arch="gfx950", kernels=[{"name": "lds_kernel", "lds": 163841}]),
        disasm,
        GfxArch.GFX950,
        min_waves_per_simd=0,
    )
    assert not rep_950_over.passed
    assert "ISA-04" in rep_950_over.failed_rule_ids


def test_isa05_flat_load_rejection_and_missing_vec_load() -> None:
    notes = _make_cov5_notes(arch="gfx942", kernels=[{"name": "mem_kernel"}])

    # 1) flat_load_dwordx4 rejected even if global_load_dwordx4 is also present
    disasm_flat = _make_disasm(
        "mem_kernel",
        [
            "global_load_dwordx4 v[0:3], v[4:5], off",
            "flat_load_dwordx4 v[8:11], v[6:7]",
            "s_endpgm",
        ],
    )
    rep_flat = audit_kernel_artifacts(notes, disasm_flat, GfxArch.GFX942)
    assert not rep_flat.passed
    assert rep_flat.failed_rule_ids == ("ISA-05",)
    assert rep_flat.kernels[0].opcode_stats.flat_mem_ops == 1

    # 2) Scalar-only global_load_dword fails ISA-05 by default, passes with require_vector_load=False
    disasm_scalar = _make_disasm(
        "mem_kernel",
        [
            "global_load_dword v0, v[4:5], off // comment mentioning flat_load_dwordx4",
            "global_store_dword v[6:7], v0, off",
            "s_endpgm",
        ],
    )
    rep_scalar_strict = audit_kernel_artifacts(notes, disasm_scalar, GfxArch.GFX942)
    assert not rep_scalar_strict.passed
    assert rep_scalar_strict.failed_rule_ids == ("ISA-05",)
    assert rep_scalar_strict.kernels[0].opcode_stats.flat_mem_ops == 0

    rep_scalar_relaxed = audit_kernel_artifacts(
        notes, disasm_scalar, GfxArch.GFX942, require_vector_load=False
    )
    assert rep_scalar_relaxed.passed


def test_parsers_and_cli_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    notes = _make_cov5_notes(arch="gfx942", kernels=[{"name": "cli_test_k"}])
    parsed = extract_amdhsa_yaml(notes)
    assert len(parsed["amdhsa.kernels"]) == 1

    disasm = "cli_test_k:\n\t1000: global_load_dwordx4 v[0:3], v[4:5], off\n\t1008: s_endpgm\n"
    split = split_disassembly_by_kernel(disasm)
    stats = analyze_disassembly_lines(split["cli_test_k"])
    assert stats.vector_global_loads == 1
    assert stats.total_instructions == 2

    dummy_hsaco = tmp_path / "dummy.hsaco"
    dummy_hsaco.write_bytes(b"\x7fELF")
    out_json = tmp_path / "report.json"

    pass_report = audit_kernel_artifacts(notes, disasm, GfxArch.GFX942, hsaco_path=str(dummy_hsaco))
    monkeypatch.setattr(
        "rocm_box.verifier.isa_auditor.audit_hsaco", lambda *_a, **_kw: pass_report
    )
    rc_pass = main([str(dummy_hsaco), "--arch", "gfx942", "--json", str(out_json)])
    assert rc_pass == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["arch"] == "gfx942"

    fail_notes = _make_cov5_notes(
        arch="gfx942", kernels=[{"name": "cli_test_k", "private_seg": 1024}]
    )
    fail_report = audit_kernel_artifacts(
        fail_notes, disasm, GfxArch.GFX942, hsaco_path=str(dummy_hsaco)
    )
    monkeypatch.setattr(
        "rocm_box.verifier.isa_auditor.audit_hsaco", lambda *_a, **_kw: fail_report
    )
    rc_fail = main([str(dummy_hsaco), "--arch", "gfx942"])
    assert rc_fail == 1


@pytest.mark.rocm_offline_docker
@pytest.mark.parametrize("arch", [GfxArch.GFX942, GfxArch.GFX950])
def test_real_hsaco_kernels_and_negative_spill_trap(arch: GfxArch) -> None:
    """Integration test against real compiled `.hsaco` binaries in ROCm Docker CI."""
    build_dir = Path(__file__).resolve().parents[1] / "build"
    engram_hsaco = build_dir / f"engram_hbm_gather_{arch.value}.hsaco"
    glm_hsaco = build_dir / f"glm_loop_fused_pass_{arch.value}.hsaco"
    trap_hsaco = build_dir / f"negative_spill_trap_{arch.value}.hsaco"

    if not (engram_hsaco.is_file() and glm_hsaco.is_file() and trap_hsaco.is_file()):
        if os.environ.get("ROCM_OFFLINE_CONTAINER") == "1":
            pytest.fail(
                f"ROCM_OFFLINE_CONTAINER=1 set but compiled .hsaco artifacts for {arch.value} "
                f"are missing in {build_dir}"
            )
        pytest.skip(
            f"Compiled ROCm .hsaco artifacts for {arch.value} not present in {build_dir}"
        )

    engram_report = audit_hsaco(engram_hsaco, arch)
    assert engram_report.passed, f"engram_hbm_gather failed ISA audit: {engram_report}"
    assert engram_report.kernels[0].group_segment_fixed_size == 0

    glm_report = audit_hsaco(glm_hsaco, arch)
    assert glm_report.passed, f"glm_loop_fused_pass failed ISA audit: {glm_report}"
    assert len(glm_report.kernels) == 2
    for k in glm_report.kernels:
        assert k.group_segment_fixed_size == 16

    trap_report = audit_hsaco(trap_hsaco, arch, require_vector_load=False)
    assert not trap_report.passed
    assert "ISA-02" in trap_report.failed_rule_ids
    assert trap_report.kernels[0].private_segment_fixed_size >= 1024
    assert trap_report.kernels[0].opcode_stats.scratch_mem_ops > 0
