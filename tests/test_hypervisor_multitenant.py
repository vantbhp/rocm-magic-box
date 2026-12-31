# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit & CLI E2E tests for v0.1.1 GPU Hypervisor (SPX/DPX/QPX/CPX multi-tenant)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from rocm_box.cli import app
from rocm_box.doctor import parse_partition_output, run_doctor
from rocm_box.hardware.profiles import get_hardware_profile
from rocm_box.planner.calculator import load_stack_config, plan_stack
from rocm_box.planner.emitter import emit_stack_artifacts
from rocm_box.planner.schema import (
    AcceleratorSKU,
    AIVMSpec,
    ComputePartitionMode,
    Fp8Format,
    HypervisorStackConfig,
    IslandStatus,
    IsolationMode,
    MemoryPartitionMode,
    ModelWorkloadSpec,
    PartitionSpec,
    WeightDType,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PRESETS_DIR = REPO_ROOT / "configs" / "stacks"
RUNNER = CliRunner()


def test_hardware_xcd_slice_math_across_all_partition_modes() -> None:
    mi300x = get_hardware_profile(AcceleratorSKU.MI300X)
    mi325x = get_hardware_profile(AcceleratorSKU.MI325X)
    mi355x = get_hardware_profile(AcceleratorSKU.MI355X)

    expected_modes: list[tuple[ComputePartitionMode, int, int, float, float, float]] = [
        (ComputePartitionMode.SPX, 1, 8, 192.0, 256.0, 288.0),
        (ComputePartitionMode.DPX, 2, 4, 96.0, 128.0, 144.0),
        (ComputePartitionMode.QPX, 4, 2, 48.0, 64.0, 72.0),
        (ComputePartitionMode.CPX, 8, 1, 24.0, 32.0, 36.0),
    ]
    for mode, logical_per_gpu, xcds_per_slice, h300, h325, h355 in expected_modes:
        assert mi300x.logical_devices_per_gpu(mode) == logical_per_gpu
        assert mi300x.xcds_per_slice(mode) == xcds_per_slice
        assert mi300x.slice_hbm_gib(mode) == pytest.approx(h300)
        assert mi325x.slice_hbm_gib(mode) == pytest.approx(h325)
        assert mi355x.slice_hbm_gib(mode) == pytest.approx(h355)


def test_single_mi300x_cpx_multitenant_preset_plans_cleanly() -> None:
    cfg = load_stack_config(PRESETS_DIR / "single_mi300x_cpx_multitenant.yaml")
    plan = plan_stack(cfg)

    assert plan.feasible is True
    assert plan.has_degraded_compute is False
    assert plan.deployment_topology == "single_gpu_multitenant"
    assert plan.physical_gpus == 1
    assert plan.total_logical_devices == 8
    assert plan.allocated_logical_devices == 6
    assert plan.total_xcds == 8
    assert plan.allocated_xcds == 6
    assert plan.slice_hbm_gib == pytest.approx(24.0)
    assert len(plan.islands) == 3

    by_id = {isl.island_id: isl for isl in plan.islands}
    assert by_id["vm_llm_fp8"].weight_dtype == WeightDType.FP8_FNUZ
    assert by_id["vm_llm_fp8"].total_hbm_gib == pytest.approx(96.0)
    assert by_id["vm_llm_fp8"].available_kv_gib > 14.0
    assert by_id["vm_llm_fp8"].status == IslandStatus.FEASIBLE

    assert by_id["vm_embed_bf16"].weight_dtype == WeightDType.BF16
    assert by_id["vm_embed_bf16"].total_hbm_gib == pytest.approx(24.0)
    assert by_id["vm_embed_bf16"].status == IslandStatus.OPTIMAL
    assert "--is-embedding" in by_id["vm_embed_bf16"].launch_command

    assert by_id["vm_guard_fp8"].weight_dtype == WeightDType.FP8_FNUZ
    assert by_id["vm_guard_fp8"].total_hbm_gib == pytest.approx(24.0)
    assert by_id["vm_guard_fp8"].status == IslandStatus.OPTIMAL
    assert not any(d.code == "NUMA_MISMATCH" for d in plan.diagnostics)


def test_single_mi355x_cpx_multitenant_preset_plans_all_optimal() -> None:
    cfg = load_stack_config(PRESETS_DIR / "single_mi355x_cpx_multitenant.yaml")
    plan = plan_stack(cfg)

    assert plan.feasible is True
    assert plan.has_degraded_compute is False
    assert plan.deployment_topology == "single_gpu_multitenant"
    assert plan.slice_hbm_gib == pytest.approx(36.0)
    assert plan.allocated_xcds == 6
    assert len(plan.islands) == 3

    by_id = {isl.island_id: isl for isl in plan.islands}
    assert by_id["vm_llm_mxfp4"].weight_dtype == WeightDType.MXFP4
    assert by_id["vm_llm_mxfp4"].total_hbm_gib == pytest.approx(144.0)
    assert by_id["vm_llm_mxfp4"].available_kv_gib > 70.0
    assert by_id["vm_llm_mxfp4"].status == IslandStatus.OPTIMAL
    assert "--quantization" in by_id["vm_llm_mxfp4"].launch_command

    assert by_id["vm_embed_bf16"].weight_dtype == WeightDType.BF16
    assert by_id["vm_embed_bf16"].status == IslandStatus.OPTIMAL

    assert by_id["vm_guard_fp8"].weight_dtype == WeightDType.FP8_OCP
    assert by_id["vm_guard_fp8"].status == IslandStatus.OPTIMAL


def test_native_quant_conflict_blocks_mxfp4_and_fp8_ocp_on_gfx942_and_fnuz_on_gfx950() -> None:
    # Overriding single_mi355x_cpx_multitenant (require_native_quant=True for MXFP4 & FP8-OCP)
    # onto MI300X (gfx942) MUST hard-fail both incompatible VMs.
    mi355x_cfg = load_stack_config(PRESETS_DIR / "single_mi355x_cpx_multitenant.yaml")
    blocked_on_mi300x = plan_stack(mi355x_cfg, sku_override=AcceleratorSKU.MI300X)
    assert blocked_on_mi300x.feasible is False
    codes = {d.code for d in blocked_on_mi300x.diagnostics}
    assert "QUANT_INCOMPATIBLE_MXFP4" in codes
    assert "QUANT_INCOMPATIBLE_FP8" in codes
    by_id = {isl.island_id: isl for isl in blocked_on_mi300x.islands}
    assert by_id["vm_llm_mxfp4"].status == IslandStatus.INCOMPATIBLE
    assert by_id["vm_guard_fp8"].status == IslandStatus.INCOMPATIBLE

    # Conversely, overriding single_mi300x_cpx_multitenant (require_native_quant=True FP8-FNUZ)
    # onto MI355X (gfx950) MUST hard-fail with QUANT_INCOMPATIBLE_FP8.
    mi300x_cfg = load_stack_config(PRESETS_DIR / "single_mi300x_cpx_multitenant.yaml")
    blocked_on_mi355x = plan_stack(mi300x_cfg, sku_override=AcceleratorSKU.MI355X)
    assert blocked_on_mi355x.feasible is False
    assert any(d.code == "QUANT_INCOMPATIBLE_FP8" for d in blocked_on_mi355x.diagnostics)


def test_dpx_qpx_slice_oom_boundary_and_awq_support() -> None:
    # 1x MI300X in QPX+NPS4 => 4 logical slices x 48.0 GiB each.
    # Model with 46 GiB weights + 4 GiB overhead => 50 GiB > 48 GiB slice -> exact HBM_OOM (-2.0 GiB),
    # while on MI355X QPX (72 GiB/slice) it fits cleanly!
    qpx_cfg = HypervisorStackConfig(
        stack_name="qpx_boundary_check",
        sku=AcceleratorSKU.MI300X,
        physical_gpus=1,
        partition=PartitionSpec(
            compute_mode=ComputePartitionMode.QPX,
            memory_mode=MemoryPartitionMode.NPS4,
        ),
        islands=(
            AIVMSpec(
                island_id="vm_tight_awq",
                name="70B AWQ Tight Test",
                role="llm",
                gpu_indices=(0,),
                numa_node=0,
                http_port=31000,
                master_port=29600,
                tp_size=1,
                runtime_overhead_gib_per_gpu=2.0,
                hip_graph_workspace_gib_per_gpu=1.0,
                activation_workspace_gib_per_gpu=1.0,
                min_kv_headroom_gib=4.0,
                workload=ModelWorkloadSpec(
                    model_id="test-awq-tight",
                    hf_repo="example/model-awq",
                    backbone_params_b=80.0,
                    checkpoint_size_gb_override=49.392123904,  # exactly 46.0 GiB
                    weight_dtype=WeightDType.AWQ,
                    kv_bytes_per_token=65536.0,
                ),
            ),
            AIVMSpec(
                island_id="vm_dpx_awq_ok",
                name="14B AWQ Helper",
                role="guardrail",
                gpu_indices=(1,),
                numa_node=0,
                http_port=31001,
                master_port=29601,
                tp_size=1,
                runtime_overhead_gib_per_gpu=1.5,
                hip_graph_workspace_gib_per_gpu=0.5,
                activation_workspace_gib_per_gpu=0.5,
                min_kv_headroom_gib=4.0,
                workload=ModelWorkloadSpec(
                    model_id="test-14b-awq",
                    hf_repo="example/model-14b-awq",
                    backbone_params_b=14.0,
                    weight_dtype=WeightDType.AWQ,
                    kv_bytes_per_token=32768.0,
                ),
            ),
        ),
    )
    mi300x_plan = plan_stack(qpx_cfg)
    assert mi300x_plan.feasible is False
    vm0 = mi300x_plan.islands[0]
    assert vm0.status == IslandStatus.OOM
    assert vm0.available_kv_gib == pytest.approx(-2.0, abs=0.05)
    assert any(d.code == "HBM_OOM" and "deficit" in d.message for d in vm0.diagnostics)

    # Same QPX stack on MI355X (72.0 GiB/slice) fits cleanly with ~22 GiB KV!
    mi355x_plan = plan_stack(qpx_cfg, sku_override=AcceleratorSKU.MI355X)
    assert mi355x_plan.feasible is True
    assert mi355x_plan.islands[0].status == IslandStatus.OPTIMAL
    assert mi355x_plan.islands[0].available_kv_gib == pytest.approx(22.0, abs=0.05)
    assert "--quantization" in mi355x_plan.islands[0].launch_command
    assert "awq" in mi355x_plan.islands[0].launch_command

    # DPX+NPS2 on MI355X (2 logical slices x 144 GiB) passes cleanly
    dpx_cfg = qpx_cfg.model_copy(
        update={
            "sku": AcceleratorSKU.MI355X,
            "partition": PartitionSpec(
                compute_mode=ComputePartitionMode.DPX,
                memory_mode=MemoryPartitionMode.NPS2,
            ),
        }
    )
    dpx_plan = plan_stack(dpx_cfg)
    assert dpx_plan.feasible is True
    assert dpx_plan.slice_hbm_gib == pytest.approx(144.0)
    assert dpx_plan.total_logical_devices == 2


def test_exceeding_xcd_slice_capacity_rejected_by_schema() -> None:
    # 1x MI300X in QPX has ONLY 4 logical slices (0..3); requesting slice index 4 MUST raise.
    with pytest.raises(ValidationError, match="out of valid range 0..3"):
        HypervisorStackConfig(
            stack_name="overflow_qpx",
            sku=AcceleratorSKU.MI300X,
            physical_gpus=1,
            partition=PartitionSpec(
                compute_mode=ComputePartitionMode.QPX,
                memory_mode=MemoryPartitionMode.NPS4,
            ),
            islands=(
                AIVMSpec(
                    island_id="vm_overflow",
                    name="Overflow VM",
                    gpu_indices=(0, 1, 2, 3, 4),
                    numa_node=0,
                    http_port=32000,
                    master_port=29700,
                    tp_size=4,
                    workload=ModelWorkloadSpec(
                        model_id="m",
                        hf_repo="example/m",
                        backbone_params_b=8.0,
                        weight_dtype=WeightDType.BF16,
                        kv_bytes_per_token=32768.0,
                    ),
                ),
            ),
        )


def test_emitter_generates_valid_cpx_amd_smi_and_multitenant_compose(tmp_path: Path) -> None:
    cfg = load_stack_config(PRESETS_DIR / "single_mi355x_cpx_multitenant.yaml")
    plan = plan_stack(cfg)
    emitted = emit_stack_artifacts(cfg, plan, tmp_path, fmt="all")
    names = {p.name for p in emitted}

    assert {
        "plan.json",
        "00_partition_amd_smi.sh",
        "99_rollback_partition_spx.sh",
        "docker-compose.yml",
        "launch_vm_llm_mxfp4.sh",
        "launch_vm_embed_bf16.sh",
        "launch_vm_guard_fp8.sh",
    }.issubset(names)

    # Validate bash syntax of all emitted scripts
    for script_name in (
        "00_partition_amd_smi.sh",
        "99_rollback_partition_spx.sh",
        "launch_vm_llm_mxfp4.sh",
        "launch_vm_embed_bf16.sh",
        "launch_vm_guard_fp8.sh",
    ):
        proc = subprocess.run(
            ["bash", "-n", str(tmp_path / script_name)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{script_name} failed bash -n: {proc.stderr}"

    part_script = (tmp_path / "00_partition_amd_smi.sh").read_text(encoding="utf-8")
    assert "--compute-partition" in part_script
    assert 'TARGET_COMPUTE="CPX"' in part_script
    assert 'TARGET_MEMORY="NPS4"' in part_script
    assert "amd-smi process" in part_script
    assert "Host root privileges" in part_script

    compose: dict[str, Any] = yaml.safe_load(
        (tmp_path / "docker-compose.yml").read_text(encoding="utf-8")
    )
    services = compose["services"]
    assert set(services.keys()) == {"vm_llm_mxfp4", "vm_embed_bf16", "vm_guard_fp8"}

    # Hard isolation maps each container's mounted renderD slices cleanly to 0..N-1
    assert services["vm_llm_mxfp4"]["ipc"] == "private"
    assert services["vm_llm_mxfp4"]["shm_size"] == "16g"
    assert "IPC_LOCK" in services["vm_llm_mxfp4"]["cap_add"]
    assert services["vm_llm_mxfp4"]["environment"]["ROCR_VISIBLE_DEVICES"] == "0,1,2,3"
    assert services["vm_llm_mxfp4"]["environment"]["ROCM_BOX_QUANTIZATION"] == "mxfp4"
    assert services["vm_llm_mxfp4"]["ports"] == ["${ROCM_BOX_BIND_HOST:-127.0.0.1}:30000:30000"]
    assert len(services["vm_llm_mxfp4"]["devices"]) == 5  # /dev/kfd + 4 renderD slices

    assert services["vm_embed_bf16"]["environment"]["ROCR_VISIBLE_DEVICES"] == "0"
    assert services["vm_embed_bf16"]["environment"]["ROCM_BOX_QUANTIZATION"] == "bf16"
    assert services["vm_embed_bf16"]["ports"] == ["${ROCM_BOX_BIND_HOST:-127.0.0.1}:30001:30001"]
    assert len(services["vm_embed_bf16"]["devices"]) == 2  # /dev/kfd + 1 renderD slice

    assert services["vm_guard_fp8"]["environment"]["ROCR_VISIBLE_DEVICES"] == "0"
    assert services["vm_guard_fp8"]["environment"]["ROCM_BOX_QUANTIZATION"] == "fp8_ocp"
    assert services["vm_guard_fp8"]["ports"] == ["${ROCM_BOX_BIND_HOST:-127.0.0.1}:30002:30002"]

    # Soft isolation keeps distinct logical device indices across containers
    soft_cfg = cfg.model_copy(update={"isolation_mode": IsolationMode.SOFT})
    soft_plan = plan_stack(soft_cfg)
    soft_dir = tmp_path / "soft"
    emit_stack_artifacts(soft_cfg, soft_plan, soft_dir, fmt="compose")
    soft_compose: dict[str, Any] = yaml.safe_load(
        (soft_dir / "docker-compose.yml").read_text(encoding="utf-8")
    )
    assert soft_compose["services"]["vm_llm_mxfp4"]["environment"]["ROCR_VISIBLE_DEVICES"] == "0,1,2,3"
    assert soft_compose["services"]["vm_embed_bf16"]["environment"]["ROCR_VISIBLE_DEVICES"] == "4"
    assert soft_compose["services"]["vm_guard_fp8"]["environment"]["ROCR_VISIBLE_DEVICES"] == "5"


def test_doctor_detects_xcd_partition_drift_between_host_spx_and_yaml_cpx() -> None:
    cfg = load_stack_config(PRESETS_DIR / "single_mi300x_cpx_multitenant.yaml")

    # Matching host partition CPX+NPS4 => PASS
    ok_report = run_doctor(
        mock_topology="mi300x",
        stack_config=cfg,
        current_partition="CPX+NPS4",
    )
    assert ok_report.overall_status == "PASS"
    doc01_ok = next(c for c in ok_report.checks if c.check_id == "DOC-01")
    assert doc01_ok.status == "PASS"

    # Host stuck in SPX+NPS1 while YAML requires CPX+NPS4 => FAIL with exact amd-smi remediation
    drift_report = run_doctor(
        mock_topology="mi300x",
        stack_config=cfg,
        current_partition="SPX+NPS1",
    )
    assert drift_report.overall_status == "FAIL"
    doc01_fail = next(c for c in drift_report.checks if c.check_id == "DOC-01")
    assert doc01_fail.status == "FAIL"
    assert "SPX+NPS1" in doc01_fail.detail
    assert "CPX+NPS4" in doc01_fail.detail
    assert doc01_fail.remediation is not None
    assert "amd-smi set --gpu 0 --compute-partition CPX" in doc01_fail.remediation

    # Verify amd-smi / rocm-smi output parser handles both JSON and plain-text outputs
    parsed_json = parse_partition_output('[{"gpu": 0, "compute_partition": "CPX", "memory_partition": "NPS4"}]')
    assert parsed_json == PartitionSpec(
        compute_mode=ComputePartitionMode.CPX,
        memory_mode=MemoryPartitionMode.NPS4,
    )
    parsed_text = parse_partition_output("GPU[0]: Current Compute Partition: QPX\nMemory Partition: NPS4")
    assert parsed_text == PartitionSpec(
        compute_mode=ComputePartitionMode.QPX,
        memory_mode=MemoryPartitionMode.NPS4,
    )
    assert Fp8Format.FNUZ_E4M3.value == "fnuz_e4m3"


def test_cli_e2e_plan_emit_doctor_on_new_multitenant_presets(tmp_path: Path) -> None:
    for preset_name, expected_sku in (
        ("single_mi300x_cpx_multitenant.yaml", "MI300X"),
        ("single_mi355x_cpx_multitenant.yaml", "MI355X"),
    ):
        preset_path = PRESETS_DIR / preset_name
        res_plan = RUNNER.invoke(app, ["plan", str(preset_path), "--json", "--strict"])
        assert res_plan.exit_code == 0, res_plan.output
        payload = json.loads(res_plan.output)
        assert payload["sku"] == expected_sku
        assert payload["feasible"] is True
        assert payload["partition"]["compute_mode"] == "CPX"
        assert len(payload["islands"]) == 3

        out_dir = tmp_path / expected_sku.lower()
        res_emit = RUNNER.invoke(
            app, ["emit", str(preset_path), "--out-dir", str(out_dir), "--format", "all"]
        )
        assert res_emit.exit_code == 0, res_emit.output
        assert (out_dir / "docker-compose.yml").is_file()
        assert (out_dir / "00_partition_amd_smi.sh").is_file()

    # CLI doctor catches SPX vs CPX drift with non-zero exit code 1
    res_drift = RUNNER.invoke(
        app,
        [
            "doctor",
            "--mock-topology",
            "mi355x",
            "--stack",
            str(PRESETS_DIR / "single_mi355x_cpx_multitenant.yaml"),
            "--current-partition",
            "SPX+NPS1",
            "--json",
        ],
    )
    assert res_drift.exit_code == 1
    drift_data = json.loads(res_drift.output)
    assert drift_data["overall_status"] == "FAIL"

    # CLI plan refuses MI355X native MXFP4 preset when overridden to MI300X
    res_conflict = RUNNER.invoke(
        app,
        [
            "plan",
            str(PRESETS_DIR / "single_mi355x_cpx_multitenant.yaml"),
            "--sku",
            "MI300X",
        ],
    )
    assert res_conflict.exit_code == 1
