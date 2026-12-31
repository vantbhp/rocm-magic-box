# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Dual-750B XCD Topology Planner, Emitter, and Verified Presets."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from rocm_box.planner.calculator import load_stack_config, plan_stack
from rocm_box.planner.emitter import emit_stack_artifacts
from rocm_box.planner.schema import (
    DEC_GB_TO_GIB,
    AcceleratorSKU,
    ComputePartitionMode,
    Dual750BStackConfig,
    EngramPlacement,
    EngramSpec,
    Fp8Format,
    GfxArch,
    IslandSpec,
    IslandStatus,
    IsolationMode,
    MemoryPartitionMode,
    ModelWorkloadSpec,
    PartitionSpec,
    PlanResult,
    Severity,
    WeightDType,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STACKS_DIR = REPO_ROOT / "configs" / "stacks"


def test_mi355x_preset_both_islands_optimal() -> None:
    cfg = load_stack_config(STACKS_DIR / "dual_750b_mi355x.yaml")
    plan = plan_stack(cfg)

    assert plan.feasible is True
    assert plan.has_degraded_compute is False
    assert plan.sku == AcceleratorSKU.MI355X
    assert plan.gfx_arch == GfxArch.GFX950
    assert plan.rocm_image == "lmsysorg/sglang-rocm:v1.0.1-rocm724-mi35x"
    assert "rocm630" not in plan.rocm_image
    assert len(plan.islands) == 2

    island_a, island_b = plan.islands
    assert island_a.status == IslandStatus.OPTIMAL
    assert island_b.status == IslandStatus.OPTIMAL
    assert island_a.total_hbm_gib == pytest.approx(1152.0)
    assert island_b.total_hbm_gib == pytest.approx(1152.0)
    assert island_a.total_weights_hbm_gib == pytest.approx(510.3 * DEC_GB_TO_GIB, rel=1e-4)
    assert island_a.engram_hbm_gib == pytest.approx(0.0)
    assert any(d.code == "ENGRAM_INCLUDED_IN_CHECKPOINT" for d in island_a.diagnostics)
    assert island_b.total_weights_hbm_gib == pytest.approx(443.0 * DEC_GB_TO_GIB, rel=1e-4)
    assert island_b.physical_layers == 78
    assert island_b.effective_layers == 106
    assert island_a.kv_replication_factor == 4
    assert island_b.kv_replication_factor == 1
    assert island_a.intra_island_xgmi_bidir_gbps_per_gpu == pytest.approx(460.8)
    assert island_a.cross_island_contention_links == 0


def test_mi325x_preset_native_fp8_feasible() -> None:
    cfg = load_stack_config(STACKS_DIR / "dual_750b_mi325x.yaml")
    plan = plan_stack(cfg)

    assert plan.feasible is True
    assert plan.has_degraded_compute is False
    assert plan.sku == AcceleratorSKU.MI325X
    assert plan.gfx_arch == GfxArch.GFX942
    assert plan.rocm_image == "lmsysorg/sglang-rocm:v1.0.1-rocm720-mi30x"

    island_a, island_b = plan.islands
    assert island_a.status in (IslandStatus.FEASIBLE, IslandStatus.OPTIMAL)
    assert island_b.status in (IslandStatus.FEASIBLE, IslandStatus.OPTIMAL)
    assert island_a.total_weights_hbm_gib == pytest.approx(717.19, abs=0.02)
    assert island_a.available_kv_gib == pytest.approx(234.11, abs=0.02)
    assert island_b.total_weights_hbm_gib == pytest.approx(705.01, abs=0.02)
    assert island_b.available_kv_gib == pytest.approx(246.29, abs=0.02)
    assert not any(d.code == "FP8_FORMAT_ADAPTATION" for d in plan.diagnostics)
    assert not any(d.code == "COMPUTE_DEGRADED_MXFP4" for d in plan.diagnostics)


def test_mi300x_preset_degraded_compute_but_feasible() -> None:
    cfg = load_stack_config(STACKS_DIR / "dual_750b_mi300x.yaml")
    plan = plan_stack(cfg)

    assert plan.feasible is True
    assert plan.has_degraded_compute is True
    assert plan.sku == AcceleratorSKU.MI300X
    assert plan.gfx_arch == GfxArch.GFX942
    assert plan.rocm_image == "lmsysorg/sglang-rocm:v1.0.1-rocm720-mi30x"

    island_a, island_b = plan.islands
    assert island_a.status == IslandStatus.DEGRADED_COMPUTE
    assert island_b.status == IslandStatus.DEGRADED_COMPUTE
    assert island_a.available_kv_gib == pytest.approx(220.55, abs=0.05)
    assert island_b.available_kv_gib == pytest.approx(283.23, abs=0.05)

    for isl in plan.islands:
        codes = {d.code for d in isl.diagnostics}
        assert "COMPUTE_DEGRADED_MXFP4" in codes
        # dual_750b_mi300x.yaml now uses fnuz_e4m3 matching MI300X gfx942 hardware, and MXFP4
        # uses E8M0 power-of-2 block scales (not FP8 E4M3), so no false FP8_FORMAT_ADAPTATION fires.
        assert "FP8_FORMAT_ADAPTATION" not in codes


def test_hard_oom_fp8_workloads_on_mi300x() -> None:
    # Override the MI325X native FP8 preset onto MI300X (768 GiB/island) -> both islands OOM!
    mi325x_cfg = load_stack_config(STACKS_DIR / "dual_750b_mi325x.yaml")
    plan = plan_stack(mi325x_cfg, sku_override=AcceleratorSKU.MI300X)

    assert plan.feasible is False
    island_a, island_b = plan.islands

    # Island A: 717.19 GiB weights vs 695.81 GiB static pool (0.906 * 768) -> -21.38 GiB deficit
    assert island_a.status == IslandStatus.OOM
    assert island_a.available_kv_gib == pytest.approx(-21.38, abs=0.02)
    assert island_a.max_kv_tokens == 0
    assert any(d.code == "HBM_OOM" and d.severity == Severity.ERROR for d in island_a.diagnostics)

    # Island B: official zai-org/GLM-5.4-FP8 (757 GB dec -> 705.01 GiB) vs 695.81 GiB -> -9.20 GiB OOM
    assert island_b.status == IslandStatus.OOM
    assert island_b.available_kv_gib == pytest.approx(-9.20, abs=0.02)
    assert island_b.max_kv_tokens == 0
    assert any(d.code == "HBM_OOM" and d.severity == Severity.ERROR for d in island_b.diagnostics)


@pytest.mark.parametrize(
    ("compute_mode", "memory_mode"),
    [
        (ComputePartitionMode.SPX, MemoryPartitionMode.NPS4),
        (ComputePartitionMode.SPX, MemoryPartitionMode.NPS2),
        (ComputePartitionMode.DPX, MemoryPartitionMode.NPS4),
    ],
)
def test_partition_spec_rejects_illegal_ratios(
    compute_mode: ComputePartitionMode,
    memory_mode: MemoryPartitionMode,
) -> None:
    with pytest.raises(ValidationError, match="Invalid AMD partition pairing"):
        PartitionSpec(compute_mode=compute_mode, memory_mode=memory_mode)


def test_nps2_rejected_on_gfx942_but_allowed_on_gfx950() -> None:
    base_cfg = load_stack_config(STACKS_DIR / "dual_750b_mi355x.yaml")
    dpx_nps2_cfg = base_cfg.model_copy(
        update={
            "partition": PartitionSpec(
                compute_mode=ComputePartitionMode.DPX,
                memory_mode=MemoryPartitionMode.NPS2,
            )
        }
    )

    plan_mi355x = plan_stack(dpx_nps2_cfg, sku_override=AcceleratorSKU.MI355X)
    assert plan_mi355x.feasible is True
    assert not any(d.code == "PART_UNSUPPORTED" for d in plan_mi355x.diagnostics)
    assert plan_mi355x.recommended_partition == PartitionSpec(
        compute_mode=ComputePartitionMode.SPX,
        memory_mode=MemoryPartitionMode.NPS1,
    )

    for gfx942_sku in (AcceleratorSKU.MI300X, AcceleratorSKU.MI325X):
        plan_gfx942 = plan_stack(dpx_nps2_cfg, sku_override=gfx942_sku)
        assert plan_gfx942.feasible is False
        assert any(
            d.code == "PART_UNSUPPORTED" and d.severity == Severity.ERROR
            for d in plan_gfx942.diagnostics
        )


def test_cluster_invariants_reject_overlapping_gpus_and_port_collisions() -> None:
    base_cfg = load_stack_config(STACKS_DIR / "dual_750b_mi355x.yaml")
    isl_a, isl_b = base_cfg.islands

    # Overlapping GPU index 3
    bad_gpu_isl_b = isl_b.model_copy(update={"gpu_indices": (3, 4, 5, 6)})
    with pytest.raises(ValidationError, match="Overlapping GPU index"):
        Dual750BStackConfig.model_validate(
            {
                **base_cfg.model_dump(),
                "islands": [isl_a.model_dump(), bad_gpu_isl_b.model_dump()],
            }
        )

    # Port collision on http_port
    bad_port_isl_b = isl_b.model_copy(update={"http_port": isl_a.http_port})
    with pytest.raises(ValidationError, match="Port collision"):
        Dual750BStackConfig.model_validate(
            {
                **base_cfg.model_dump(),
                "islands": [isl_a.model_dump(), bad_port_isl_b.model_dump()],
            }
        )


def test_engram_hybrid_and_host_offload_calculations() -> None:
    base_cfg = load_stack_config(STACKS_DIR / "dual_750b_mi300x.yaml")
    isl_a = base_cfg.islands[0]

    # Included in checkpoint override + hybrid cache -> subtracts raw Engram, adds cache
    hybrid_engram = EngramSpec(
        params_b=196.0,
        dtype=WeightDType.FP8,
        placement=EngramPlacement.HYBRID_HBM_CACHE,
        hbm_cache_gib=32.0,
        included_in_checkpoint_override=True,
    )
    hybrid_isl = isl_a.model_copy(
        update={"workload": isl_a.workload.model_copy(update={"engram": hybrid_engram})}
    )
    hybrid_cfg = base_cfg.model_copy(update={"islands": (hybrid_isl,)})
    hybrid_plan = plan_stack(hybrid_cfg)

    raw_engram_gib = 196.0 * 1.00 * DEC_GB_TO_GIB
    expected_backbone = 510.3 * DEC_GB_TO_GIB - raw_engram_gib
    res_a = hybrid_plan.islands[0]
    assert res_a.backbone_weights_gib == pytest.approx(expected_backbone, rel=1e-4)
    assert res_a.engram_hbm_gib == pytest.approx(32.0)
    assert res_a.engram_host_ram_gib == pytest.approx(raw_engram_gib, rel=1e-4)

    # Included in checkpoint override + host offload -> subtracts raw Engram, 0 HBM
    included_offload_engram = EngramSpec(
        params_b=196.0,
        dtype=WeightDType.FP8,
        placement=EngramPlacement.HOST_OFFLOAD,
        hbm_cache_gib=0.0,
        included_in_checkpoint_override=True,
    )
    inc_off_isl = isl_a.model_copy(
        update={"workload": isl_a.workload.model_copy(update={"engram": included_offload_engram})}
    )
    inc_off_plan = plan_stack(base_cfg.model_copy(update={"islands": (inc_off_isl,)}))
    res_inc_off = inc_off_plan.islands[0]
    assert res_inc_off.backbone_weights_gib == pytest.approx(expected_backbone, rel=1e-4)
    assert res_inc_off.engram_hbm_gib == pytest.approx(0.0)
    assert res_inc_off.engram_host_ram_gib == pytest.approx(raw_engram_gib, rel=1e-4)

    # Not included in checkpoint override + host offload -> 0 HBM, full host RAM
    offload_engram = EngramSpec(
        params_b=196.0,
        dtype=WeightDType.FP8,
        placement=EngramPlacement.HOST_OFFLOAD,
        hbm_cache_gib=0.0,
        included_in_checkpoint_override=False,
    )
    offload_isl = isl_a.model_copy(
        update={
            "workload": isl_a.workload.model_copy(
                update={
                    "checkpoint_size_gb_override": None,
                    "weight_dtype": WeightDType.FP8,
                    "fp8_format": Fp8Format.FNUZ_E4M3,
                    "engram": offload_engram,
                }
            )
        }
    )
    offload_cfg = base_cfg.model_copy(update={"islands": (offload_isl,)})
    offload_plan = plan_stack(offload_cfg)
    res_off = offload_plan.islands[0]
    assert res_off.engram_hbm_gib == pytest.approx(0.0)
    assert res_off.engram_host_ram_gib == pytest.approx(raw_engram_gib, rel=1e-4)
    assert res_off.status in (IslandStatus.OPTIMAL, IslandStatus.FEASIBLE)


def test_hbm_tight_effective_bpp_override_and_dp_ep_flags() -> None:
    workload = ModelWorkloadSpec(
        model_id="tight-dp-ep",
        hf_repo="example-org/tight-dp-ep",
        backbone_params_b=680.0,
        weight_dtype=WeightDType.FP8,
        fp8_format=Fp8Format.FNUZ_E4M3,
        effective_bytes_per_param_override=1.06,
        kv_bytes_per_token=1024.0,
        kv_is_mla_replicated_under_tp=True,
    )
    isl = IslandSpec(
        island_id="island_a",
        name="Tight Island",
        gpu_indices=(0, 1, 2, 3),
        numa_node=0,
        http_port=30000,
        master_port=29500,
        tp_size=4,
        ep_size=4,
        enable_dp_attention=True,
        min_kv_headroom_gib=64.0,
        workload=workload,
    )
    cfg = Dual750BStackConfig(
        stack_name="tight-check",
        sku=AcceleratorSKU.MI300X,
        islands=(isl,),
    )
    plan = plan_stack(cfg)
    res = plan.islands[0]
    assert plan.feasible is True
    assert res.status == IslandStatus.TIGHT
    assert any(d.code == "HBM_TIGHT" and d.severity == Severity.WARN for d in res.diagnostics)
    assert res.kv_replication_factor == 1  # DP attention avoids TP KV replication
    assert "--enable-dp-attention" in res.launch_command
    assert "--ep-size" in res.launch_command
    assert res.launch_command[res.launch_command.index("--ep-size") + 1] == "4"


def test_numa_mismatch_and_aiter_head_alignment_diagnostics() -> None:
    workload = ModelWorkloadSpec(
        model_id="misaligned-test",
        hf_repo="example-org/misaligned-test",
        backbone_params_b=200.0,
        weight_dtype=WeightDType.FP8,
        fp8_format=Fp8Format.OCP_E4M3,
        kv_bytes_per_token=1024.0,
        num_attention_heads=40,  # 40 / 4 = 10 heads/GPU -> not divisible by 16
    )
    isl = IslandSpec(
        island_id="island_a",
        name="Misaligned Island",
        gpu_indices=(0, 1, 2, 3),
        numa_node=1,  # Wrong NUMA node for GPUs 0..3
        http_port=30000,
        master_port=29500,
        tp_size=4,
        attention_backend="aiter",
        workload=workload,
    )
    cfg = Dual750BStackConfig(
        stack_name="diag-check",
        sku=AcceleratorSKU.MI355X,
        islands=(isl,),
    )
    plan = plan_stack(cfg)
    codes = {d.code for d in plan.islands[0].diagnostics}
    assert "NUMA_MISMATCH" in codes
    assert "AITER_MLA_HEAD_ALIGN" in codes


def test_hard_vs_soft_docker_isolation_env_and_compose(tmp_path: Path) -> None:
    hard_cfg = load_stack_config(STACKS_DIR / "dual_750b_mi355x.yaml")
    hard_plan = plan_stack(hard_cfg)

    # HARD isolation: BOTH Island A and Island B MUST see 0,1,2,3 inside container
    assert hard_plan.islands[0].env_vars["ROCR_VISIBLE_DEVICES"] == "0,1,2,3"
    assert hard_plan.islands[0].env_vars["HIP_VISIBLE_DEVICES"] == "0,1,2,3"
    assert hard_plan.islands[1].env_vars["ROCR_VISIBLE_DEVICES"] == "0,1,2,3"
    assert hard_plan.islands[1].env_vars["HIP_VISIBLE_DEVICES"] == "0,1,2,3"

    hard_dir = tmp_path / "hard"
    emit_stack_artifacts(hard_cfg, hard_plan, hard_dir, fmt="all")
    hard_compose: dict[str, Any] = yaml.safe_load(
        (hard_dir / "docker-compose.yml").read_text(encoding="utf-8")
    )
    svc_a = hard_compose["services"]["island_a"]
    svc_b = hard_compose["services"]["island_b"]

    assert svc_a["environment"]["ROCR_VISIBLE_DEVICES"] == "0,1,2,3"
    assert svc_b["environment"]["ROCR_VISIBLE_DEVICES"] == "0,1,2,3"
    assert svc_a["environment"]["CUDA_VISIBLE_DEVICES"] == ""
    assert svc_b["environment"]["CUDA_VISIBLE_DEVICES"] == ""
    assert "rocm630" not in svc_a["image"]
    assert svc_a["image"] == "lmsysorg/sglang-rocm:v1.0.1-rocm724-mi35x"
    assert "/dev/kfd" in svc_a["devices"]
    assert any("ISLAND_A_RENDER_DEV_0" in dev for dev in svc_a["devices"])
    assert any("ISLAND_B_RENDER_DEV_0" in dev for dev in svc_b["devices"])
    assert len(svc_a["devices"]) == 5
    assert len(svc_b["devices"]) == 5

    # SOFT isolation: Island A uses 0,1,2,3 and Island B uses 4,5,6,7 with full /dev/dri
    soft_cfg = hard_cfg.model_copy(update={"isolation_mode": IsolationMode.SOFT})
    soft_plan = plan_stack(soft_cfg)
    assert soft_plan.islands[0].env_vars["ROCR_VISIBLE_DEVICES"] == "0,1,2,3"
    assert soft_plan.islands[0].env_vars["HIP_VISIBLE_DEVICES"] == "0,1,2,3"
    assert soft_plan.islands[1].env_vars["ROCR_VISIBLE_DEVICES"] == "4,5,6,7"
    assert soft_plan.islands[1].env_vars["HIP_VISIBLE_DEVICES"] == "4,5,6,7"

    soft_dir = tmp_path / "soft"
    emit_stack_artifacts(soft_cfg, soft_plan, soft_dir, fmt="compose")
    soft_compose: dict[str, Any] = yaml.safe_load(
        (soft_dir / "docker-compose.yml").read_text(encoding="utf-8")
    )
    assert soft_compose["services"]["island_a"]["devices"] == ["/dev/kfd", "/dev/dri"]
    assert soft_compose["services"]["island_b"]["devices"] == ["/dev/kfd", "/dev/dri"]
    assert soft_compose["services"]["island_b"]["environment"]["ROCR_VISIBLE_DEVICES"] == "4,5,6,7"


def test_emitter_refuses_oom_and_strict_degraded_and_writes_valid_artifacts(
    tmp_path: Path,
) -> None:
    # 1. Refuse OOM plan
    mi325x_cfg = load_stack_config(STACKS_DIR / "dual_750b_mi325x.yaml")
    oom_plan = plan_stack(mi325x_cfg, sku_override=AcceleratorSKU.MI300X)
    with pytest.raises(ValueError, match="infeasible"):
        emit_stack_artifacts(mi325x_cfg, oom_plan, tmp_path / "oom_out")
    assert not (tmp_path / "oom_out").exists()

    # 2. Refuse degraded compute when allow_degraded=False, allow when True
    mi300x_cfg = load_stack_config(STACKS_DIR / "dual_750b_mi300x.yaml")
    degraded_plan = plan_stack(mi300x_cfg)
    with pytest.raises(ValueError, match="degraded"):
        emit_stack_artifacts(
            mi300x_cfg,
            degraded_plan,
            tmp_path / "degraded_blocked",
            allow_degraded=False,
        )

    out_dir = tmp_path / "mi300x_out"
    emitted = emit_stack_artifacts(mi300x_cfg, degraded_plan, out_dir, fmt="all", allow_degraded=True)
    emitted_names = {p.name for p in emitted}
    assert emitted_names == {
        "plan.json",
        "00_partition_amd_smi.sh",
        "99_rollback_partition_spx.sh",
        "docker-compose.yml",
        "launch_island_a.sh",
        "launch_island_b.sh",
    }

    # Validate plan.json round-trips cleanly through Pydantic and carries schema_version + vms
    raw_plan_json = json.loads((out_dir / "plan.json").read_text(encoding="utf-8"))
    assert raw_plan_json["schema_version"] == "magic-box/v1"
    assert len(raw_plan_json["vms"]) == 2
    parsed_plan = PlanResult.model_validate(raw_plan_json)
    assert parsed_plan == degraded_plan

    # Validate compose YAML parses cleanly and enforces hardening (no shm_size with ipc:host, IPC_LOCK, HF_HOME, healthcheck, loopback bind)
    compose_data: dict[str, Any] = yaml.safe_load(
        (out_dir / "docker-compose.yml").read_text(encoding="utf-8")
    )
    assert set(compose_data["services"].keys()) == {"island_a", "island_b"}
    for svc_name, port in (("island_a", 30000), ("island_b", 30001)):
        svc = compose_data["services"][svc_name]
        assert svc["ipc"] == "host"
        assert "shm_size" not in svc
        assert "IPC_LOCK" in svc["cap_add"]
        assert "SYS_PTRACE" in svc["cap_add"]
        assert svc["ports"] == [f"${{ROCM_BOX_BIND_HOST:-127.0.0.1}}:{port}:{port}"]
        assert any("/var/cache/huggingface" in vol for vol in svc["volumes"])
        assert "HF_TOKEN" in svc["environment"]
        assert "healthcheck" in svc

    # Validate scripts are executable, contain required guards, and pass `bash -n`
    for script_name in (
        "00_partition_amd_smi.sh",
        "99_rollback_partition_spx.sh",
        "launch_island_a.sh",
        "launch_island_b.sh",
    ):
        script_path = out_dir / script_name
        mode = os.stat(script_path).st_mode
        assert bool(mode & stat.S_IXUSR), f"{script_name} must be executable"
        res = subprocess.run(
            ["bash", "-n", str(script_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"bash -n failed for {script_name}: {res.stderr}"

    part_text = (out_dir / "00_partition_amd_smi.sh").read_text(encoding="utf-8")
    assert "drm_render_minor" in part_text
    assert "simd_count" in part_text
    assert "kernel.numa_balancing" in part_text
    assert "RENDER_GID" in part_text

    launch_a_text = (out_dir / "launch_island_a.sh").read_text(encoding="utf-8")
    launch_b_text = (out_dir / "launch_island_b.sh").read_text(encoding="utf-8")
    assert "unset CUDA_VISIBLE_DEVICES" in launch_a_text
    assert "export ROCR_VISIBLE_DEVICES=0,1,2,3" in launch_a_text
    assert "export HIP_VISIBLE_DEVICES=0,1,2,3" in launch_a_text
    # Bare-metal collision fix: Island B MUST export host GPUs 4,5,6,7 (never 0,1,2,3!)
    assert "export ROCR_VISIBLE_DEVICES=4,5,6,7" in launch_b_text
    assert "export HIP_VISIBLE_DEVICES=4,5,6,7" in launch_b_text
    assert "numactl --cpunodebind=0 --membind=0" in launch_a_text
    assert "numactl --cpunodebind=1 --membind=1" in launch_b_text
    assert "sglang.launch_server" in launch_a_text
    assert "sglang.launch_server" in launch_b_text
    assert "--enable-metrics" in launch_a_text
    assert "--served-model-name" in launch_a_text
