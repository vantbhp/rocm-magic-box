# SPDX-License-Identifier: Apache-2.0
"""Unit tests for AITER CSV auditor, SGLang log scanner, DispatchSpy, and host Doctor."""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import pytest

from rocm_box.doctor import run_doctor
from rocm_box.fallback import (
    A8W8_GEMM_CSV,
    DispatchSpy,
    SilentFallbackError,
    audit_stack_shapes,
    scan_sglang_log,
    scan_sglang_log_file,
)
from rocm_box.planner.schema import (
    AcceleratorSKU,
    ComputePartitionMode,
    Dual750BStackConfig,
    Fp8Format,
    IslandSpec,
    MemoryPartitionMode,
    ModelWorkloadSpec,
    PartitionSpec,
    WeightDType,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_CSV_DIR = REPO_ROOT / "configs" / "aiter_csv"


def _build_dual_750b_config(
    *,
    sku: AcceleratorSKU = AcceleratorSKU.MI355X,
    partition: PartitionSpec | None = None,
    fp8_format: Fp8Format = Fp8Format.OCP_E4M3,
    page_size: int = 16,
    num_heads_a: int = 128,
    num_heads_b: int = 64,
    attention_backend: Literal["aiter", "triton"] = "aiter",
    use_aiter_custom_ar: bool = True,
) -> Dual750BStackConfig:
    return Dual750BStackConfig(
        stack_name="dual-750b-test",
        sku=sku,
        partition=partition or PartitionSpec(),
        use_aiter_custom_ar=use_aiter_custom_ar,
        islands=(
            IslandSpec(
                island_id="island_a",
                name="DeepSeek-V4.1-Flash",
                gpu_indices=(0, 1, 2, 3),
                numa_node=0,
                http_port=30000,
                master_port=29500,
                tp_size=4,
                attention_backend=attention_backend,
                page_size=page_size,
                workload=ModelWorkloadSpec(
                    model_id="deepseek-v4.1-flash",
                    hf_repo="deepseek-ai/DeepSeek-V4.1-Flash",
                    backbone_params_b=560.0,
                    weight_dtype=WeightDType.MXFP4,
                    fp8_format=fp8_format,
                    kv_bytes_per_token=65536.0,
                    hidden_size=5120,
                    moe_intermediate_size=2048,
                    num_attention_heads=num_heads_a,
                    num_experts=384,
                    top_k=6,
                ),
            ),
            IslandSpec(
                island_id="island_b",
                name="GLM-5.4",
                gpu_indices=(4, 5, 6, 7),
                numa_node=1,
                http_port=30001,
                master_port=29501,
                tp_size=4,
                attention_backend=attention_backend,
                page_size=page_size,
                workload=ModelWorkloadSpec(
                    model_id="glm-5.4",
                    hf_repo="zai-org/GLM-5.4",
                    backbone_params_b=744.0,
                    weight_dtype=WeightDType.FP8,
                    fp8_format=fp8_format,
                    kv_bytes_per_token=131072.0,
                    hidden_size=6144,
                    moe_intermediate_size=2048,
                    num_attention_heads=num_heads_b,
                    num_experts=256,
                    top_k=8,
                ),
            ),
        ),
    )


def test_csv_auditor_100pct_hits_on_standard_batch_sizes() -> None:
    cfg = _build_dual_750b_config()
    report = audit_stack_shapes(
        cfg,
        csv_dir=REFERENCE_CSV_DIR,
        batch_sizes=(1, 2, 4, 8, 16, 32, 64, 128),
    )
    # 2 islands * 8 batch sizes * (4 GEMMs + 1 FMoE) = 80 shapes
    assert report.total_shapes == 80
    assert report.matched_shapes == 80
    assert report.missed_shapes == 0
    assert report.hit_rate_pct == 100.0
    assert report.untuned_csv_path is None
    assert all(entry.matched and entry.matched_backend for entry in report.entries)


def test_csv_auditor_detects_untuned_batch_sizes_and_exports_csv(tmp_path: Path) -> None:
    cfg = _build_dual_750b_config()
    out_csv = tmp_path / "gradlib" / "untuned_shapes.csv"
    report = audit_stack_shapes(
        cfg,
        csv_dir=REFERENCE_CSV_DIR,
        batch_sizes=(1, 13, 16, 193),
        emit_untuned_csv=out_csv,
    )
    # 2 islands * 4 batch sizes * 5 ops = 40 total; 2 tuned bs (1,16) => 20 hits, 2 untuned (13,193) => 20 misses
    assert report.total_shapes == 40
    assert report.matched_shapes == 20
    assert report.missed_shapes == 20
    assert report.hit_rate_pct == 50.0
    assert report.untuned_csv_path == str(out_csv)
    assert out_csv.is_file()

    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 20
    exported_ms = {int(row["M"]) for row in rows}
    assert exported_ms == {13, 193}
    assert {"gemm", "fmoe"} == {row["op_kind"] for row in rows}


def test_csv_auditor_rejects_torch_libtype_rows(tmp_path: Path) -> None:
    # Seed a synthetic a8w8 CSV where libtype is 'torch' (must be treated as untuned miss).
    bad_csv = tmp_path / A8W8_GEMM_CSV
    with bad_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["M", "N", "K", "dtype", "libtype"])
        writer.writerow([1, 4608, 6144, "fp8", "torch"])

    cfg = _build_dual_750b_config()
    report = audit_stack_shapes(cfg, csv_dir=tmp_path, batch_sizes=(1,))
    assert report.matched_shapes == 0
    assert report.missed_shapes == report.total_shapes


def test_log_scanner_detects_all_8_rules_and_positive_confirmation(tmp_path: Path) -> None:
    mixed_log = "\n".join(
        [
            "INFO: Initializing AiterAttnBackend for island_a",
            "INFO: Using AITER fused MoE kernel aiter_fused_moe",
            "INFO: GEMM dispatch libtype=asm M=16 N=3840 K=5120",
            "WARN: not found tuned config in a4w4_blockscale_tuned_gemm.csv for M=13",
            "WARN: GEMM fallback libtype='torch' for shape (13, 3840, 5120)",
            "WARN: Attention unsupported page_size=8, falling back to triton",
            "WARN: Environment flag SGLANG_USE_AITER=0 detected",
            "WARN: Host NUMA balancing is enabled; expect latency jitter",
            "WARN: AMD GPU device(s) stuck in low-power state",
            "ERROR: Checkpoint dtype float8_e4m3fnuz incompatible with float8_e4m3fn",
            "ERROR: hipErrorStreamCapture encountered, falling back to eager",
        ]
    )

    report = scan_sglang_log(mixed_log, min_aiter_hits=2)
    rule_ids = {f.rule_id for f in report.findings}
    expected_rules = {
        "AITER_CSV_MISS",
        "AITER_TORCH_FALLBACK",
        "SGLANG_TRITON_FALLBACK",
        "AITER_DISABLED",
        "OS_NUMA_BALANCING",
        "GPU_LOW_POWER",
        "FP8_FORMAT_MISMATCH",
        "HIP_GRAPH_FALLBACK",
    }
    assert rule_ids == expected_rules
    assert report.lines_scanned == 11
    # 6 ERROR fallback rules + 2 WARN host/power rules
    assert report.fallback_count == 6
    assert report.aiter_confirmed_hits == 3
    assert report.positive_confirmation_passed is True
    assert report.passed is False

    # Verify file helper matches string scanner
    log_file = tmp_path / "sglang.log"
    log_file.write_text(mixed_log, encoding="utf-8")
    file_report = scan_sglang_log_file(log_file, min_aiter_hits=2)
    assert file_report == report


def test_log_scanner_blocks_vacuous_zero_fallback_pass() -> None:
    vacuous_log = "INFO: Server listening on 0.0.0.0:30000\nINFO: Ready for requests\n"
    report = scan_sglang_log(vacuous_log, min_aiter_hits=1)
    assert report.fallback_count == 0
    assert report.aiter_confirmed_hits == 0
    assert report.positive_confirmation_passed is False
    assert report.passed is False

    clean_aiter_log = (
        "INFO: Using AiterAttnBackend on gfx950\n"
        "INFO: Dispatching aiter_fused_moe libtype=ck\n"
    )
    ok_report = scan_sglang_log(clean_aiter_log, min_aiter_hits=2)
    assert ok_report.fallback_count == 0
    assert ok_report.aiter_confirmed_hits == 2
    assert ok_report.positive_confirmation_passed is True
    assert ok_report.passed is True


def test_dispatch_spy_positive_confirmation_and_strict_fallback() -> None:
    # Vacuous 0-call failure
    empty_spy = DispatchSpy()
    with pytest.raises(SilentFallbackError, match="Zero kernel dispatches"):
        empty_spy.verify()

    # Healthy 100% AITER dispatches + wrap + thread safety
    spy = DispatchSpy()

    def _dummy_gemm(x: int) -> int:
        return x * 2

    wrapped = spy.wrap(_dummy_gemm, lambda x: "aiter_asm" if x < 32 else "ck", "qkv_proj")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(wrapped, [1, 2, 4, 8, 16, 32, 64, 128]))
    assert results == [2, 4, 8, 16, 32, 64, 128, 256]

    summary = spy.verify(min_aiter_pct=95.0, strict=True)
    assert summary.total_calls == 8
    assert summary.aiter_calls == 8
    assert summary.fallback_calls == 0
    assert summary.aiter_kernel_pct == 100.0

    # Inject a single silent fallback: non-strict at 80% passes (8/9 = 88.89%), strict FAILS!
    spy.record("torch", "down_proj")
    non_strict = spy.verify(min_aiter_pct=80.0, strict=False)
    assert non_strict.fallback_calls == 1
    assert non_strict.fallback_ops == ("down_proj",)

    with pytest.raises(SilentFallbackError, match="Strict dispatch verification failed"):
        spy.verify(min_aiter_pct=80.0, strict=True)

    with pytest.raises(SilentFallbackError, match="below required minimum"):
        spy.verify(min_aiter_pct=95.0, strict=False)

    # Context manager verify_on_exit=True
    with pytest.raises(SilentFallbackError), DispatchSpy(strict=True, verify_on_exit=True) as ctx:
        ctx.record("aiter", "attn")
        ctx.record("triton", "moe")


@pytest.mark.parametrize(
    ("topology", "expected_sku", "expected_arch"),
    [
        ("mi300x", "MI300X", "gfx942"),
        ("mi325x", "MI325X", "gfx942"),
        ("mi350x", "MI350X", "gfx950"),
        ("mi355x", "MI355X", "gfx950"),
    ],
)
def test_doctor_healthy_mock_topologies(
    topology: str,
    expected_sku: str,
    expected_arch: str,
) -> None:
    report = run_doctor(mock_topology=topology)
    assert report.mode == "mock"
    assert report.sku == expected_sku
    assert report.gfx_arch == expected_arch
    assert report.overall_status == "PASS"
    check_ids = [c.check_id for c in report.checks]
    assert check_ids == [f"DOC-0{i}" for i in range(1, 9)]
    assert all(c.status == "PASS" for c in report.checks)


def test_doctor_broken_env_vars_and_config_failures() -> None:
    # Broken debug serialization flag
    rep_dbg = run_doctor(
        mock_topology="mi355x",
        env={"HIP_LAUNCH_BLOCKING": "1", "AMD_SERIALIZE_KERNEL": "3"},
    )
    doc06 = next(c for c in rep_dbg.checks if c.check_id == "DOC-06")
    assert doc06.status == "FAIL"
    assert rep_dbg.overall_status == "FAIL"

    # Mismatched ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES
    rep_vis = run_doctor(
        mock_topology="mi355x",
        env={"ROCR_VISIBLE_DEVICES": "0,1,2,3", "HIP_VISIBLE_DEVICES": "4,5,6,7"},
    )
    doc02 = next(c for c in rep_vis.checks if c.check_id == "DOC-02")
    assert doc02.status == "FAIL"
    assert rep_vis.overall_status == "FAIL"

    # CUDA_VISIBLE_DEVICES present on ROCm host
    rep_cuda = run_doctor(mock_topology="mi355x", env={"CUDA_VISIBLE_DEVICES": "0,1,2,3"})
    assert next(c for c in rep_cuda.checks if c.check_id == "DOC-02").status == "FAIL"

    # Shared /tmp/aiter and missing arch tag in AITER_JIT_DIR
    rep_jit_shared = run_doctor(mock_topology="mi355x", env={"AITER_JIT_DIR": "/tmp/aiter"})
    assert next(c for c in rep_jit_shared.checks if c.check_id == "DOC-04").status == "FAIL"

    rep_jit_noarch = run_doctor(
        mock_topology="mi355x",
        env={"AITER_JIT_DIR": "/var/cache/aiter/island_a"},
    )
    assert next(c for c in rep_jit_noarch.checks if c.check_id == "DOC-04").status == "FAIL"

    rep_jit_ok = run_doctor(
        mock_topology="mi355x",
        env={"AITER_JIT_DIR": "/var/cache/aiter/gfx950/island_a"},
    )
    assert next(c for c in rep_jit_ok.checks if c.check_id == "DOC-04").status == "PASS"

    # FP8 format mismatch: MI325X (gfx942 -> fnuz_e4m3) given ocp_e4m3 stack config
    bad_fp8_cfg = _build_dual_750b_config(
        sku=AcceleratorSKU.MI325X,
        fp8_format=Fp8Format.OCP_E4M3,
    )
    rep_fp8 = run_doctor(mock_topology="mi325x", stack_config=bad_fp8_cfg)
    assert next(c for c in rep_fp8.checks if c.check_id == "DOC-05").status == "FAIL"

    # Unsupported partition mode: NPS2 on MI300X (MI300X only supports NPS1/NPS4)
    bad_part_cfg = _build_dual_750b_config(
        sku=AcceleratorSKU.MI300X,
        partition=PartitionSpec(
            compute_mode=ComputePartitionMode.DPX,
            memory_mode=MemoryPartitionMode.NPS2,
        ),
        fp8_format=Fp8Format.FNUZ_E4M3,
    )
    rep_part = run_doctor(mock_topology="mi300x", stack_config=bad_part_cfg)
    assert next(c for c in rep_part.checks if c.check_id == "DOC-01").status == "FAIL"

    # AITER attention precondition failure (page_size=8, heads_per_gpu not multiple of 16)
    bad_attn_cfg = _build_dual_750b_config(page_size=8, num_heads_b=40)
    rep_attn = run_doctor(mock_topology="mi355x", stack_config=bad_attn_cfg)
    assert next(c for c in rep_attn.checks if c.check_id == "DOC-07").status == "FAIL"

    # NUMA balancing enabled & degraded xGMI links in mock topology
    rep_hw = run_doctor(
        mock_topology="mi355x",
        env={"ROCM_BOX_MOCK_NUMA_BALANCING": "1", "ROCM_BOX_MOCK_XGMI_DEGRADED": "2"},
    )
    assert next(c for c in rep_hw.checks if c.check_id == "DOC-03").status == "FAIL"
    assert next(c for c in rep_hw.checks if c.check_id == "DOC-08").status == "FAIL"


def test_doctor_live_cpu_host_graceful_kfd_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    real_exists = Path.exists

    def _fake_exists(self: Path) -> bool:
        if str(self) == "/dev/kfd":
            return False
        return real_exists(self)

    monkeypatch.setattr(Path, "exists", _fake_exists)
    report = run_doctor(env={})
    assert report.mode == "live"
    assert any(c.check_id == "HOST_KFD_ABSENT" and c.status == "WARN" for c in report.checks)
    assert report.overall_status == "WARN"

    with pytest.raises(ValueError, match="Unsupported mock_topology"):
        run_doctor(mock_topology="h200")
