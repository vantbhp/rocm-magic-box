# SPDX-License-Identifier: Apache-2.0
"""Comprehensive Wave 1-3 regression, shell integration, doctor, CSV, ISA, patch, and mesh export tests."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from rocm_box.cli import app
from rocm_box.doctor import (
    parse_gpu_partitions,
    parse_partition_output,
    parse_xgmi_metrics_output,
    run_doctor,
)
from rocm_box.fallback.csv_auditor import AWQ_GEMM_CSV, BF16_GEMM_CSV, audit_stack_shapes
from rocm_box.patch.registry import PatchRegistry, PatchSpec, compute_callable_sha256
from rocm_box.planner.calculator import (
    _FP8_SCALE_DTYPES,
    BACKBONE_BYTES_PER_PARAM,
    ENGRAM_BYTES_PER_PARAM,
    load_stack_config,
    plan_stack,
)
from rocm_box.planner.emitter import emit_stack_artifacts
from rocm_box.planner.mesh_export import build_mesh_export_payload
from rocm_box.planner.schema import (
    AcceleratorSKU,
    AiVmSpec,
    ComputePartitionMode,
    Fp8Format,
    GfxArch,
    HypervisorStackConfig,
    MemoryPartitionMode,
    ModelWorkloadSpec,
    PartitionSpec,
    QuantFormat,
    VmStatus,
)
from rocm_box.verifier.isa_auditor import audit_kernel_artifacts
from rocm_box.verifier.parity_bridge import DtypeMode, GateMode, get_parity_bridge

REPO_ROOT = Path(__file__).resolve().parents[1]
STACKS_DIR = REPO_ROOT / "configs" / "stacks"
AITER_CSV_DIR = REPO_ROOT / "configs" / "aiter_csv"
RUNNER = CliRunner()


# ---------------------------------------------------------------------------
# Helpers for mocked amd-smi + KFD topology shell integration tests
# ---------------------------------------------------------------------------


def _write_kfd_nodes(kfd_dir: Path, gpu_count: int, *, start_minor: int = 128) -> None:
    """Create a synthetic /sys/class/kfd/kfd/topology/nodes tree with 1 CPU node + N GPU nodes."""
    if kfd_dir.exists():
        for child in sorted(kfd_dir.rglob("*"), reverse=True):
            if child.is_file():
                child.unlink()
            elif child.is_dir():
                child.rmdir()
    kfd_dir.mkdir(parents=True, exist_ok=True)
    # Node 0: CPU node (simd_count == 0, must be skipped)
    cpu_node = kfd_dir / "0"
    cpu_node.mkdir(parents=True, exist_ok=True)
    (cpu_node / "properties").write_text("simd_count 0\ndrm_render_minor 0\n", encoding="utf-8")
    # Nodes 1..gpu_count: logical GPU nodes
    for idx in range(gpu_count):
        node_dir = kfd_dir / str(idx + 1)
        node_dir.mkdir(parents=True, exist_ok=True)
        (node_dir / "properties").write_text(
            f"simd_count 38\ndrm_render_minor {start_minor + idx}\n",
            encoding="utf-8",
        )


def _write_mock_amd_smi(
    bin_path: Path,
    state_file: Path,
    log_file: Path,
    kfd_dir: Path,
    *,
    process_json: str,
    fail_partition: bool = False,
    fail_process: bool = False,
    enforce_amd_ordering: bool = True,
    update_kfd_on_set: bool = True,
) -> None:
    """Create a realistic stateful mock `amd-smi` executable enforcing real AMD KFD ordering rules."""
    script = f"""#!/usr/bin/env python3
import json
import sys
from pathlib import Path

STATE_FILE = Path({str(state_file)!r})
LOG_FILE = Path({str(log_file)!r})
KFD_DIR = Path({str(kfd_dir)!r})
PROCESS_JSON = {process_json!r}
FAIL_PARTITION = {fail_partition!r}
FAIL_PROCESS = {fail_process!r}
ENFORCE_ORDER = {enforce_amd_ordering!r}
UPDATE_KFD = {update_kfd_on_set!r}

COMPUTE_PARTS = {{"SPX": 1, "DPX": 2, "QPX": 4, "CPX": 8}}
MEMORY_PARTS = {{"NPS1": 1, "NPS2": 2, "NPS4": 4}}

args = sys.argv[1:]
with LOG_FILE.open("a", encoding="utf-8") as fh:
    fh.write(" ".join(args) + "\\n")

if not args:
    sys.exit(1)

if args[0] == "partition":
    if FAIL_PARTITION:
        sys.stderr.write("amd-smi partition error\\n")
        sys.exit(1)
    print(STATE_FILE.read_text(encoding="utf-8"))
    sys.exit(0)

if args[0] == "process":
    if FAIL_PROCESS:
        sys.stderr.write("amd-smi process error\\n")
        sys.exit(1)
    print(PROCESS_JSON)
    sys.exit(0)

if args[0] == "set":
    state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    gpu_arg = "all"
    new_comp = None
    new_mem = None
    i = 1
    while i < len(args):
        if args[i] == "--gpu" and i + 1 < len(args):
            gpu_arg = args[i + 1]
            i += 2
        elif args[i] == "--compute-partition" and i + 1 < len(args):
            new_comp = args[i + 1].upper()
            i += 2
        elif args[i] == "--memory-partition" and i + 1 < len(args):
            new_mem = args[i + 1].upper()
            i += 2
        else:
            i += 1

    for entry in state:
        if gpu_arg != "all" and str(entry["gpu"]) != str(gpu_arg):
            continue
        comp = new_comp if new_comp is not None else entry["compute_partition"]
        mem = new_mem if new_mem is not None else entry["memory_partition"]
        if ENFORCE_ORDER and MEMORY_PARTS[mem] > COMPUTE_PARTS[comp]:
            sys.stderr.write(
                f"KFD_ERROR: illegal intermediate pairing {{comp}}+{{mem}} on GPU {{entry['gpu']}}\\n"
            )
            sys.exit(2)
        entry["compute_partition"] = comp
        entry["memory_partition"] = mem

    STATE_FILE.write_text(json.dumps(state), encoding="utf-8")

    if UPDATE_KFD:
        total_logical = sum(COMPUTE_PARTS[e["compute_partition"]] for e in state)
        if KFD_DIR.exists():
            for child in sorted(KFD_DIR.rglob("*"), reverse=True):
                if child.is_file():
                    child.unlink()
                elif child.is_dir():
                    child.rmdir()
        KFD_DIR.mkdir(parents=True, exist_ok=True)
        (KFD_DIR / "0").mkdir(parents=True, exist_ok=True)
        (KFD_DIR / "0" / "properties").write_text("simd_count 0\\ndrm_render_minor 0\\n", encoding="utf-8")
        for idx in range(total_logical):
            nd = KFD_DIR / str(idx + 1)
            nd.mkdir(parents=True, exist_ok=True)
            (nd / "properties").write_text(
                f"simd_count 38\\ndrm_render_minor {{128 + idx}}\\n",
                encoding="utf-8",
            )
    sys.exit(0)

if args[0] == "topo":
    print("GPU0: OK")
    sys.exit(0)

sys.exit(0)
"""
    bin_path.write_text(script, encoding="utf-8")
    os.chmod(bin_path, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)


# ---------------------------------------------------------------------------
# 1. Shell Integration Tests for 00_partition_amd_smi.sh & 99_rollback_partition_spx.sh
# ---------------------------------------------------------------------------


def test_shell_partition_idle_gpu_cpx_order_and_script_dir_env(tmp_path: Path) -> None:
    """Idle GPU: transitions SPX+NPS1 -> CPX+NPS4 (compute BEFORE memory), writes SCRIPT_DIR/.env.rocm_box."""
    cfg = load_stack_config(STACKS_DIR / "single_mi300x_cpx_multitenant.yaml")
    plan = plan_stack(cfg)
    out_dir = tmp_path / "deploy_cpx"
    emit_stack_artifacts(cfg, plan, out_dir, fmt="all")

    state_file = tmp_path / "smi_state.json"
    log_file = tmp_path / "smi_calls.log"
    kfd_dir = tmp_path / "kfd_nodes"
    mock_smi = tmp_path / "mock-amd-smi"

    state_file.write_text(
        json.dumps([{"gpu": 0, "compute_partition": "SPX", "memory_partition": "NPS1"}]),
        encoding="utf-8",
    )
    _write_kfd_nodes(kfd_dir, gpu_count=1)
    # Include empty process list and idle string (old `grep -qiE 'pid|...'` would false-positive!)
    _write_mock_amd_smi(
        mock_smi,
        state_file,
        log_file,
        kfd_dir,
        process_json=json.dumps(
            [{"gpu": 0, "process_list": ["No running processes detected"], "header": "PID"}]
        ),
    )

    other_cwd = tmp_path / "unrelated_cwd"
    other_cwd.mkdir()
    env = {
        **os.environ,
        "AMD_SMI_BIN": str(mock_smi),
        "ROCM_BOX_NO_SUDO": "1",
        "ROCM_BOX_KFD_TOPOLOGY_DIR": str(kfd_dir),
        "ROCM_BOX_KFD_POLL_TIMEOUT_SEC": "2",
    }
    proc = subprocess.run(
        ["bash", str(out_dir / "00_partition_amd_smi.sh")],
        cwd=str(other_cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    # Verify compute-partition CPX ran STRICTLY BEFORE memory-partition NPS4
    set_calls = [
        line for line in log_file.read_text(encoding="utf-8").splitlines() if line.startswith("set ")
    ]
    assert len(set_calls) == 2
    assert "--compute-partition CPX" in set_calls[0]
    assert "--memory-partition NPS4" in set_calls[1]

    # Verify .env.rocm_box was written relative to SCRIPT_DIR, NOT cwd!
    env_file = out_dir / ".env.rocm_box"
    assert env_file.is_file()
    assert not (other_cwd / ".env.rocm_box").exists()
    env_text = env_file.read_text(encoding="utf-8")
    assert "VM_LLM_FP8_RENDER_DEV_0=/dev/dri/renderD128" in env_text
    assert "VM_EMBED_BF16_RENDER_DEV_0=/dev/dri/renderD132" in env_text
    assert "VM_GUARD_FP8_RENDER_DEV_0=/dev/dri/renderD133" in env_text


def test_shell_partition_aborts_on_busy_gpu_and_fails_closed_on_smi_error(tmp_path: Path) -> None:
    """Busy GPU aborts with 0 `amd-smi set` calls; `amd-smi` error fails closed."""
    cfg = load_stack_config(STACKS_DIR / "single_mi300x_cpx_multitenant.yaml")
    plan = plan_stack(cfg)
    out_dir = tmp_path / "deploy_busy"
    emit_stack_artifacts(cfg, plan, out_dir, fmt="all")

    state_file = tmp_path / "smi_state.json"
    log_file = tmp_path / "smi_calls.log"
    kfd_dir = tmp_path / "kfd_nodes"
    mock_smi = tmp_path / "mock-amd-smi"

    state_file.write_text(
        json.dumps([{"gpu": 0, "compute_partition": "SPX", "memory_partition": "NPS1"}]),
        encoding="utf-8",
    )
    _write_kfd_nodes(kfd_dir, gpu_count=1)
    _write_mock_amd_smi(
        mock_smi,
        state_file,
        log_file,
        kfd_dir,
        process_json=json.dumps(
            [{"gpu": 0, "process_list": [{"pid": 4242, "name": "python3 sglang.launch_server"}]}]
        ),
    )

    env = {
        **os.environ,
        "AMD_SMI_BIN": str(mock_smi),
        "ROCM_BOX_NO_SUDO": "1",
        "ROCM_BOX_KFD_TOPOLOGY_DIR": str(kfd_dir),
        "ROCM_BOX_KFD_POLL_TIMEOUT_SEC": "2",
    }
    proc = subprocess.run(
        ["bash", str(out_dir / "00_partition_amd_smi.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "4242" in proc.stderr
    set_calls = [
        line for line in log_file.read_text(encoding="utf-8").splitlines() if line.startswith("set ")
    ]
    assert set_calls == []

    # Fail-closed when `amd-smi process --json` exits non-zero (NO `|| true`!)
    log_file.unlink()
    _write_mock_amd_smi(
        mock_smi,
        state_file,
        log_file,
        kfd_dir,
        process_json="[]",
        fail_process=True,
    )
    proc_err = subprocess.run(
        ["bash", str(out_dir / "00_partition_amd_smi.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_err.returncode != 0
    assert "fail-closed" in proc_err.stderr


def test_shell_partition_partial_multi_gpu_drift_remediates_drifted_gpu_decreasing(
    tmp_path: Path,
) -> None:
    """8-GPU node where GPUs 0..6 are SPX+NPS1 and GPU 7 drifted to CPX+NPS4 remediates GPU 7 NPS1 -> SPX."""
    cfg = load_stack_config(STACKS_DIR / "dual_750b_mi355x.yaml")
    plan = plan_stack(cfg)
    out_dir = tmp_path / "deploy_8gpu"
    emit_stack_artifacts(cfg, plan, out_dir, fmt="all")

    state_file = tmp_path / "smi_state.json"
    log_file = tmp_path / "smi_calls.log"
    kfd_dir = tmp_path / "kfd_nodes"
    mock_smi = tmp_path / "mock-amd-smi"

    initial_state = [
        {"gpu": i, "compute_partition": "SPX", "memory_partition": "NPS1"} for i in range(7)
    ] + [{"gpu": 7, "compute_partition": "CPX", "memory_partition": "NPS4"}]
    state_file.write_text(json.dumps(initial_state), encoding="utf-8")
    _write_kfd_nodes(kfd_dir, gpu_count=15)
    _write_mock_amd_smi(
        mock_smi,
        state_file,
        log_file,
        kfd_dir,
        process_json=json.dumps([{"gpu": i, "process_list": []} for i in range(8)]),
    )

    env = {
        **os.environ,
        "AMD_SMI_BIN": str(mock_smi),
        "ROCM_BOX_NO_SUDO": "1",
        "ROCM_BOX_KFD_TOPOLOGY_DIR": str(kfd_dir),
        "ROCM_BOX_KFD_POLL_TIMEOUT_SEC": "2",
    }
    proc = subprocess.run(
        ["bash", str(out_dir / "00_partition_amd_smi.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    set_calls = [
        line for line in log_file.read_text(encoding="utf-8").splitlines() if line.startswith("set ")
    ]
    assert set_calls == [
        "set --gpu 7 --memory-partition NPS1",
        "set --gpu 7 --compute-partition SPX",
    ]
    env_text = (out_dir / ".env.rocm_box").read_text(encoding="utf-8")
    assert "ISLAND_B_RENDER_DEV_3=/dev/dri/renderD135" in env_text


def test_shell_rollback_cpx_nps4_to_spx_nps1_safe_order_and_kfd_mismatch_fail(
    tmp_path: Path,
) -> None:
    """99_rollback_partition_spx.sh applies NPS1 BEFORE SPX; KFD mismatch fails loudly."""
    cfg = load_stack_config(STACKS_DIR / "single_mi355x_cpx_multitenant.yaml")
    plan = plan_stack(cfg)
    out_dir = tmp_path / "deploy_rollback"
    emit_stack_artifacts(cfg, plan, out_dir, fmt="all")

    state_file = tmp_path / "smi_state.json"
    log_file = tmp_path / "smi_calls.log"
    kfd_dir = tmp_path / "kfd_nodes"
    mock_smi = tmp_path / "mock-amd-smi"

    state_file.write_text(
        json.dumps([{"gpu": 0, "compute_partition": "CPX", "memory_partition": "NPS4"}]),
        encoding="utf-8",
    )
    _write_kfd_nodes(kfd_dir, gpu_count=8)
    _write_mock_amd_smi(
        mock_smi,
        state_file,
        log_file,
        kfd_dir,
        process_json=json.dumps([{"gpu": 0, "process_list": []}]),
    )

    env = {
        **os.environ,
        "AMD_SMI_BIN": str(mock_smi),
        "ROCM_BOX_NO_SUDO": "1",
        "ROCM_BOX_KFD_TOPOLOGY_DIR": str(kfd_dir),
        "ROCM_BOX_KFD_POLL_TIMEOUT_SEC": "2",
    }
    proc = subprocess.run(
        ["bash", str(out_dir / "99_rollback_partition_spx.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    set_calls = [
        line for line in log_file.read_text(encoding="utf-8").splitlines() if line.startswith("set ")
    ]
    assert set_calls == [
        "set --gpu 0 --memory-partition NPS1",
        "set --gpu 0 --compute-partition SPX",
    ]

    # Verify KFD topology mismatch in 00_partition_amd_smi.sh fails loudly (no silent renderD128+N fallback!)
    state_file.write_text(
        json.dumps([{"gpu": 0, "compute_partition": "CPX", "memory_partition": "NPS4"}]),
        encoding="utf-8",
    )
    _write_kfd_nodes(kfd_dir, gpu_count=2)  # Expected 8 for CPX, only 2 present!
    _write_mock_amd_smi(
        mock_smi,
        state_file,
        log_file,
        kfd_dir,
        process_json=json.dumps([{"gpu": 0, "process_list": []}]),
        update_kfd_on_set=False,
    )
    proc_kfd_fail = subprocess.run(
        ["bash", str(out_dir / "00_partition_amd_smi.sh")],
        env={**env, "ROCM_BOX_KFD_POLL_TIMEOUT_SEC": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_kfd_fail.returncode != 0
    assert "expected 8" in proc_kfd_fail.stderr


# ---------------------------------------------------------------------------
# 2. Wave 1 Planner, Schema, AWQ 0.5625, Static Pool Alignment & Context Validation
# ---------------------------------------------------------------------------


def test_awq_05625_alignment_and_canonical_schema_aliases() -> None:
    assert BACKBONE_BYTES_PER_PARAM[QuantFormat.AWQ_INT4] == pytest.approx(0.5625)
    assert BACKBONE_BYTES_PER_PARAM[QuantFormat.AWQ] == pytest.approx(0.5625)
    assert ENGRAM_BYTES_PER_PARAM[QuantFormat.AWQ_INT4] == pytest.approx(0.5625)
    assert QuantFormat.MXFP4 not in _FP8_SCALE_DTYPES

    # Both canonical "awq_int4" and legacy alias "awq" parse to QuantFormat.AWQ_INT4
    w_canonical = ModelWorkloadSpec(
        model_id="m-awq-canon",
        hf_repo="org/m-awq",
        backbone_params_b=32.0,
        weight_dtype="awq_int4",  # type: ignore[arg-type]
        kv_bytes_per_token=32768.0,
    )
    w_legacy = ModelWorkloadSpec(
        model_id="m-awq-legacy",
        hf_repo="org/m-awq",
        backbone_params_b=32.0,
        weight_dtype="awq",  # type: ignore[arg-type]
        kv_bytes_per_token=32768.0,
    )
    assert w_canonical.weight_dtype == QuantFormat.AWQ_INT4
    assert w_legacy.weight_dtype == QuantFormat.AWQ_INT4

    # Pure MXFP4 (no FP8 Engram) does NOT emit FP8_FORMAT_ADAPTATION, whereas real FP8 mismatch DOES
    mxfp4_only_cfg = HypervisorStackConfig(
        stack_name="mxfp4-no-fp8-scale",
        sku=AcceleratorSKU.MI300X,
        physical_gpus=1,
        partition=PartitionSpec(
            compute_mode=ComputePartitionMode.SPX,
            memory_mode=MemoryPartitionMode.NPS1,
        ),
        vms=(
            AiVmSpec(
                vm_id="vm_mxfp4",
                name="Pure MXFP4",
                gpu_indices=(0,),
                numa_node=0,
                http_port=30060,
                master_port=29560,
                tp_size=1,
                workload=ModelWorkloadSpec(
                    model_id="pure-mxfp4",
                    hf_repo="org/pure-mxfp4",
                    backbone_params_b=70.0,
                    weight_dtype=QuantFormat.MXFP4,
                    fp8_format=Fp8Format.OCP_E4M3,
                    kv_bytes_per_token=65536.0,
                ),
            ),
        ),
    )
    mxfp4_plan = plan_stack(mxfp4_only_cfg)
    assert any(d.code == "COMPUTE_DEGRADED_MXFP4" for d in mxfp4_plan.vms[0].diagnostics)
    assert not any(d.code == "FP8_FORMAT_ADAPTATION" for d in mxfp4_plan.vms[0].diagnostics)

    fp8_mismatch_cfg = mxfp4_only_cfg.model_copy(
        update={
            "vms": (
                mxfp4_only_cfg.vms[0].model_copy(
                    update={
                        "workload": mxfp4_only_cfg.vms[0].workload.model_copy(
                            update={
                                "weight_dtype": QuantFormat.FP8,
                                "fp8_format": Fp8Format.OCP_E4M3,
                            }
                        )
                    }
                ),
            )
        }
    )
    fp8_plan = plan_stack(fp8_mismatch_cfg)
    assert any(d.code == "FP8_FORMAT_ADAPTATION" for d in fp8_plan.vms[0].diagnostics)


def test_static_pool_kv_alignment_and_target_context_validation() -> None:
    # 1. All 5 shipped presets have ZERO phantom KV beyond recommended_mem_fraction_static * total_hbm_gib
    for yaml_name in (
        "dual_750b_mi300x.yaml",
        "dual_750b_mi325x.yaml",
        "dual_750b_mi355x.yaml",
        "single_mi300x_cpx_multitenant.yaml",
        "single_mi355x_cpx_multitenant.yaml",
    ):
        cfg = load_stack_config(STACKS_DIR / yaml_name)
        plan = plan_stack(cfg)
        assert plan.schema_version == "magic-box/v1"
        for vm in plan.vms:
            static_kv_cap = vm.recommended_mem_fraction_static * vm.total_hbm_gib - vm.total_weights_hbm_gib
            assert vm.available_kv_gib <= static_kv_cap + 1e-6
            assert "--enable-metrics" in vm.launch_command
            assert "--served-model-name" in vm.launch_command
            idx = vm.launch_command.index("--served-model-name")
            assert vm.launch_command[idx + 1] == next(
                spec.workload.model_id for spec in cfg.vms if spec.vm_id == vm.vm_id
            )

    # 2. Explicit mem_fraction_static below weights triggers HBM_OOM (never phantom KV)
    base = load_stack_config(STACKS_DIR / "dual_750b_mi355x.yaml")
    tight_vm = base.vms[0].model_copy(update={"mem_fraction_static": 0.40})
    oom_plan = plan_stack(base.model_copy(update={"vms": (tight_vm,)}))
    assert oom_plan.feasible is False
    assert oom_plan.vms[0].status == VmStatus.OOM
    assert oom_plan.vms[0].available_kv_gib < 0.0

    # 3. target_context_tokens exceeding max_kv_tokens emits KV_CONTEXT_INSUFFICIENT & marks TIGHT
    huge_ctx_vm = base.vms[1].model_copy(
        update={
            "workload": base.vms[1].workload.model_copy(
                update={"target_context_tokens": 100_000_000}
            )
        }
    )
    ctx_plan = plan_stack(base.model_copy(update={"vms": (huge_ctx_vm,)}))
    assert ctx_plan.vms[0].status == VmStatus.TIGHT
    assert any(d.code == "KV_CONTEXT_INSUFFICIENT" for d in ctx_plan.vms[0].diagnostics)


def test_numa_node_0_to_7_and_ep_tp_validation() -> None:
    workload = ModelWorkloadSpec(
        model_id="epyc-nps4-llm",
        hf_repo="org/epyc-nps4-llm",
        backbone_params_b=70.0,
        weight_dtype=QuantFormat.FP8_OCP,
        kv_bytes_per_token=65536.0,
    )
    # Valid 8-NUMA EPYC Genoa/Turin NPS4 node (numa_node=6 for GPUs 4..7)
    cfg_ok = HypervisorStackConfig(
        stack_name="epyc-nps4-ok",
        sku=AcceleratorSKU.MI355X,
        vms=(
            AiVmSpec(
                vm_id="vm_numa6",
                name="Socket 1 NUMA 6 VM",
                gpu_indices=(4, 5, 6, 7),
                numa_node=6,
                http_port=30010,
                master_port=29510,
                tp_size=4,
                ep_size=4,
                workload=workload,
            ),
        ),
    )
    plan_ok = plan_stack(cfg_ok)
    assert plan_ok.feasible is True
    assert not any(d.code == "NUMA_MISMATCH" for d in plan_ok.diagnostics)

    # Reject ep_size > len(gpu_indices)
    with pytest.raises(ValidationError, match="ep_size"):
        HypervisorStackConfig(
            stack_name="bad-ep",
            sku=AcceleratorSKU.MI355X,
            vms=(
                AiVmSpec(
                    vm_id="vm_bad_ep",
                    name="Bad EP",
                    gpu_indices=(0, 1),
                    numa_node=0,
                    http_port=30011,
                    master_port=29511,
                    tp_size=2,
                    ep_size=4,
                    workload=workload,
                ),
            ),
        )

    # Reject tp_size < len(gpu_indices) when enable_dp_attention=False
    with pytest.raises(ValidationError, match="enable_dp_attention"):
        HypervisorStackConfig(
            stack_name="bad-tp",
            sku=AcceleratorSKU.MI355X,
            vms=(
                AiVmSpec(
                    vm_id="vm_bad_tp",
                    name="Bad TP",
                    gpu_indices=(0, 1, 2, 3),
                    numa_node=0,
                    http_port=30012,
                    master_port=29512,
                    tp_size=2,
                    ep_size=2,
                    enable_dp_attention=False,
                    workload=workload,
                ),
            ),
        )


# ---------------------------------------------------------------------------
# 3. Doctor, CSV Auditor & ISA Auditor Regression Tests
# ---------------------------------------------------------------------------


def test_doctor_runbook_dual_750b_mi300x_exits_zero_and_xgmi_json_parsing() -> None:
    # Previously failing Gate-2 runbook command MUST exit 0 cleanly!
    res = RUNNER.invoke(
        app,
        [
            "doctor",
            "--mock-topology",
            "mi300x",
            "--stack",
            str(STACKS_DIR / "dual_750b_mi300x.yaml"),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["overall_status"] == "PASS"

    # DOC-08 JSON parser: healthy vs down link vs CRC errors vs malformed
    ok_valid, ok_gpus, ok_issues = parse_xgmi_metrics_output(
        json.dumps([{"gpu": 0, "link_status": ["UP", "UP"], "crc_errors": 0}])
    )
    assert ok_valid and ok_gpus == 1 and ok_issues == []

    bad_valid, bad_gpus, bad_issues = parse_xgmi_metrics_output(
        json.dumps([{"gpu": 3, "link_status": ["UP", "DOWN"], "crc_errors": 4}])
    )
    assert bad_valid and bad_gpus == 1 and len(bad_issues) == 2

    invalid_json, _, _ = parse_xgmi_metrics_output("not-json")
    assert invalid_json is False

    # Partial multi-GPU partition drift detection across ALL GPUs
    drift_json = json.dumps(
        [
            {"gpu": 0, "compute_partition": "SPX", "memory_partition": "NPS1"},
            {"gpu": 1, "compute_partition": "CPX", "memory_partition": "NPS4"},
        ]
    )
    per_gpu = parse_gpu_partitions(drift_json)
    assert len(per_gpu) == 2
    assert parse_partition_output(drift_json) is None

    # DOC-02 allows up to 64 logical CPX devices when --stack is omitted
    rep_cpx64 = run_doctor(
        mock_topology="mi355x",
        env={"ROCR_VISIBLE_DEVICES": "42", "HIP_VISIBLE_DEVICES": "42"},
    )
    assert next(c for c in rep_cpx64.checks if c.check_id == "DOC-02").status == "PASS"

    # DOC-06 allows SGLANG_USE_AITER=0 when stack selects triton
    triton_cfg = HypervisorStackConfig(
        stack_name="triton-only",
        sku=AcceleratorSKU.MI300X,
        physical_gpus=1,
        partition=PartitionSpec(
            compute_mode=ComputePartitionMode.SPX,
            memory_mode=MemoryPartitionMode.NPS1,
        ),
        vms=(
            AiVmSpec(
                vm_id="vm_triton",
                name="Triton Test",
                role="embedding",
                gpu_indices=(0,),
                numa_node=0,
                http_port=30050,
                master_port=29550,
                tp_size=1,
                attention_backend="triton",
                moe_runner_backend="triton",
                workload=ModelWorkloadSpec(
                    model_id="bge-m3-bf16",
                    hf_repo="BAAI/bge-m3",
                    backbone_params_b=0.568,
                    weight_dtype=QuantFormat.BF16,
                    kv_bytes_per_token=16384.0,
                    num_attention_heads=12,  # non-multiple of 16, valid on encoder/embedding
                ),
            ),
        ),
    )
    rep_triton = run_doctor(
        mock_topology="mi300x",
        stack_config=triton_cfg,
        env={"SGLANG_USE_AITER": "0"},
    )
    assert next(c for c in rep_triton.checks if c.check_id == "DOC-06").status == "PASS"
    assert next(c for c in rep_triton.checks if c.check_id == "DOC-07").status == "PASS"


def test_check_fallback_cpx_presets_100pct_and_gqa_awq_bf16_routing() -> None:
    for preset in (
        "single_mi300x_cpx_multitenant.yaml",
        "single_mi355x_cpx_multitenant.yaml",
    ):
        res = RUNNER.invoke(
            app,
            [
                "check-fallback",
                "--stack",
                str(STACKS_DIR / preset),
                "--aiter-csv-dir",
                str(AITER_CSV_DIR),
                "--strict",
                "--json",
            ],
        )
        assert res.exit_code == 0, res.output
        payload = json.loads(res.stdout)
        assert payload["csv_audit"]["missed_shapes"] == 0
        assert payload["csv_audit"]["hit_rate_pct"] == 100.0
        assert payload["passed"] is True

    # Verify GQA qkv_proj shape math & AWQ/BF16 CSV routing directly
    awq_bf16_cfg = HypervisorStackConfig(
        stack_name="awq-bf16-audit",
        sku=AcceleratorSKU.MI300X,
        physical_gpus=1,
        partition=PartitionSpec(
            compute_mode=ComputePartitionMode.CPX,
            memory_mode=MemoryPartitionMode.NPS4,
        ),
        vms=(
            AiVmSpec(
                vm_id="vm_awq",
                name="Qwen2.5-32B AWQ",
                gpu_indices=(0,),
                numa_node=0,
                http_port=30100,
                master_port=29600,
                tp_size=1,
                workload=ModelWorkloadSpec(
                    model_id="qwen2.5-32b-awq",
                    hf_repo="Qwen/Qwen2.5-32B-Instruct-AWQ",
                    backbone_params_b=32.0,
                    weight_dtype=QuantFormat.AWQ_INT4,
                    kv_bytes_per_token=65536.0,
                    hidden_size=5120,
                    intermediate_size=27648,
                    num_attention_heads=40,
                    num_key_value_heads=8,
                ),
            ),
            AiVmSpec(
                vm_id="vm_bf16",
                name="BGE-M3 BF16",
                role="embedding",
                gpu_indices=(1,),
                numa_node=0,
                http_port=30101,
                master_port=29601,
                tp_size=1,
                workload=ModelWorkloadSpec(
                    model_id="bge-m3-bf16",
                    hf_repo="BAAI/bge-m3",
                    backbone_params_b=0.568,
                    weight_dtype=QuantFormat.BF16,
                    kv_bytes_per_token=16384.0,
                    hidden_size=1024,
                    intermediate_size=4096,
                    num_attention_heads=16,
                    num_key_value_heads=16,
                ),
            ),
        ),
    )
    report = audit_stack_shapes(awq_bf16_cfg, AITER_CSV_DIR, batch_sizes=(1, 16))
    assert report.missed_shapes == 0
    assert report.hit_rate_pct == 100.0
    awq_qkv = next(
        e for e in report.entries if e.island_id == "vm_awq" and e.op_name == "qkv_proj"
    )
    # GQA: (40 + 2*8) * (5120 // 40) = 56 * 128 = 7168
    assert awq_qkv.n == 7168
    assert awq_qkv.csv_file == AWQ_GEMM_CSV
    bf16_entry = next(e for e in report.entries if e.island_id == "vm_bf16")
    assert bf16_entry.csv_file == BF16_GEMM_CSV


def test_isa_auditor_sgpr_spill_mxfp4_cvt_and_lds_occupancy_floor() -> None:
    def _notes(name: str, *, sgpr_spill: int = 0, lds: int = 0, max_wg: int = 256) -> str:
        return (
            "AMDGPU Metadata: ---\n"
            "amdhsa.kernels:\n"
            "  - .agpr_count: 0\n"
            f"    .group_segment_fixed_size: {lds}\n"
            f"    .max_flat_workgroup_size: {max_wg}\n"
            f"    .name: {name}\n"
            "    .private_segment_fixed_size: 0\n"
            "    .sgpr_count: 32\n"
            f"    .sgpr_spill_count: {sgpr_spill}\n"
            f"    .symbol: {name}.kd\n"
            "    .uses_dynamic_stack: false\n"
            "    .vgpr_count: 48\n"
            "    .vgpr_spill_count: 0\n"
            "    .wavefront_size: 64\n"
            "...\n"
        )

    clean_disasm = "0000000000001000 <k_test>:\n\tglobal_load_dwordx4 v[0:3], v[4:5], off\n\ts_endpgm\n"

    # 1. sgpr_spill_count > 0 MUST fail ISA-02
    rep_sgpr = audit_kernel_artifacts(_notes("k_test", sgpr_spill=2), clean_disasm, GfxArch.GFX942)
    assert not rep_sgpr.passed
    assert "ISA-02" in rep_sgpr.failed_rule_ids

    # 2. gfx950 MXFP4 kernel missing v_cvt_scalef32_*_fp4 MUST fail ISA-06
    mxfp4_no_cvt_disasm = (
        "0000000000001000 <glm_loop_fused_pass_mxfp4>:\n"
        "\tglobal_load_dwordx4 v[0:3], v[4:5], off\n"
        "\ts_endpgm\n"
    )
    rep_no_cvt = audit_kernel_artifacts(
        _notes("glm_loop_fused_pass_mxfp4"), mxfp4_no_cvt_disasm, GfxArch.GFX950
    )
    assert not rep_no_cvt.passed
    assert "ISA-06" in rep_no_cvt.failed_rule_ids

    # With v_cvt_scalef32_pk_f32_fp4, ISA-06 PASSES
    mxfp4_ok_disasm = (
        "0000000000001000 <glm_loop_fused_pass_mxfp4>:\n"
        "\tglobal_load_dwordx4 v[0:3], v[4:5], off\n"
        "\tv_cvt_scalef32_pk_f32_fp4 v[8:9], v0, s4\n"
        "\ts_endpgm\n"
    )
    rep_cvt_ok = audit_kernel_artifacts(
        _notes("glm_loop_fused_pass_mxfp4"), mxfp4_ok_disasm, GfxArch.GFX950
    )
    assert rep_cvt_ok.passed

    # 3. LDS occupancy floor bug: max_wg=64 (1 wave/WG) + 65536B LDS (1 WG/CU) => waves/SIMD == 1 (NOT 0!)
    rep_lds = audit_kernel_artifacts(
        _notes("k_test", lds=65536, max_wg=64),
        clean_disasm,
        GfxArch.GFX942,
        min_waves_per_simd=1,
    )
    assert rep_lds.passed
    assert rep_lds.kernels[0].estimated_waves_per_simd == 1


# ---------------------------------------------------------------------------
# 4. Parameterized num_xcds Parity & Fail-Closed PatchSpec Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_xcds", [1, 2, 4, 8])
def test_parity_bridge_parameterized_num_xcds(num_xcds: int) -> None:
    bridge = get_parity_bridge()
    rng = np.random.default_rng(2026 + num_xcds)
    num_tokens, hidden_dim = 11, 64

    table = rng.integers(0, 127, size=(16, hidden_dim * 2), dtype=np.uint8)
    keys = rng.integers(0, 1 << 40, size=(num_tokens, 2), dtype=np.uint64)
    out_default = bridge.engram_hbm_gather(
        table,
        keys,
        hidden_dim=hidden_dim,
        global_table_rows=16,
        dtype_mode=DtypeMode.BF16,
        gate_mode=GateMode.NONE,
        num_xcds=8,
    )
    out_xcd = bridge.engram_hbm_gather(
        table,
        keys,
        hidden_dim=hidden_dim,
        global_table_rows=16,
        dtype_mode=DtypeMode.BF16,
        gate_mode=GateMode.NONE,
        num_xcds=num_xcds,
    )
    # Swizzling is a bijection over tokens -> exact identical outputs regardless of XCD partition count!
    assert np.array_equal(out_xcd, out_default)

    h1 = rng.integers(0x3F00, 0x4000, size=(num_tokens, hidden_dim), dtype=np.uint16)
    h2 = rng.integers(0x3F00, 0x4000, size=(num_tokens, hidden_dim), dtype=np.uint16)
    gate = np.full((num_tokens, hidden_dim), 0x3F00, dtype=np.uint16)
    weight = np.full((hidden_dim,), 0x3F80, dtype=np.uint16)
    norm_def, _ = bridge.glm_loop_fused_pass_bf16(h1, h2, gate, weight, num_xcds=8)
    norm_xcd, _ = bridge.glm_loop_fused_pass_bf16(h1, h2, gate, weight, num_xcds=num_xcds)
    assert np.array_equal(norm_xcd, norm_def)


def test_patch_registry_fail_closed_constraints_and_reconciled_active_state() -> None:
    def target_op(x: int, y: int) -> int:
        return x + y

    expected_sha = compute_callable_sha256(target_op)

    # 1. Fail-closed version mismatch (nonexistent package / out-of-bounds range)
    mod_ver = SimpleNamespace(op=target_op)
    reg_ver = PatchRegistry()
    reg_ver.register(
        PatchSpec(
            name="ver_bad",
            target_module=mod_ver,
            target_attr="op",
            patched_fn=lambda x, y: x * y,
            expected_package="nonexistent-sglang-pkg-xyz",
            min_version="1.0.0",
        )
    )
    handles_ver = reg_ver.apply(env={"ROCM_BOX_USE_PATCH": "1"})
    assert handles_ver[0].status == "version_mismatch"
    assert handles_ver[0].active is False
    assert mod_ver.op is target_op

    # 2. Fail-closed signature mismatch
    mod_sig = SimpleNamespace(op=target_op)
    reg_sig = PatchRegistry()
    reg_sig.register(
        PatchSpec(
            name="sig_bad",
            target_module=mod_sig,
            target_attr="op",
            patched_fn=lambda x, y: x * y,
            expected_params=("x", "y", "missing_param"),
        )
    )
    handles_sig = reg_sig.apply(env={"ROCM_BOX_USE_PATCH": "1"})
    assert handles_sig[0].status == "signature_mismatch"
    assert handles_sig[0].active is False

    # 3. Fail-closed SHA-256 mismatch
    mod_sha = SimpleNamespace(op=target_op)
    reg_sha = PatchRegistry()
    reg_sha.register(
        PatchSpec(
            name="sha_bad",
            target_module=mod_sha,
            target_attr="op",
            patched_fn=lambda x, y: x * y,
            target_sha256="0" * 64,
        )
    )
    handles_sha = reg_sha.apply(env={"ROCM_BOX_USE_PATCH": "1"})
    assert handles_sha[0].status == "checksum_mismatch"
    assert handles_sha[0].active is False

    # 4. Exact version + params + SHA-256 match succeeds AND second registry reconciles `active=True` for revert()
    mod_ok = SimpleNamespace(op=target_op)
    reg_1 = PatchRegistry()
    spec_ok = PatchSpec(
        name="verified_patch",
        target_module=mod_ok,
        target_attr="op",
        patched_fn=lambda x, y: x * y,
        expected_package="pydantic",
        min_version="2.0.0",
        max_version="3.0.0",
        expected_params=("x", "y"),
        target_sha256=expected_sha,
    )
    reg_1.register(spec_ok)
    h1 = reg_1.apply(env={"ROCM_BOX_USE_PATCH": "1"})
    assert h1[0].status == "applied"
    assert h1[0].active is True
    assert mod_ok.op(3, 4) == 12

    reg_2 = PatchRegistry()
    reg_2.register(spec_ok)
    h2 = reg_2.apply(env={"ROCM_BOX_USE_PATCH": "1"})
    assert h2[0].active is True
    assert h2[0].original_fn is target_op
    reg_2.revert()
    assert mod_ok.op is target_op
    assert mod_ok.op(3, 4) == 7


# ---------------------------------------------------------------------------
# 5. Wave 2 `rocm-box export-mesh` CLI & Wire Schema Contract Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stack_file", "expected_sku", "expected_arch", "expected_hbm", "expected_ic", "expected_kind"),
    [
        ("dual_750b_mi300x.yaml", "MI300X", "gfx942", 192.0, "xgmi_k4", "amd_spx"),
        ("dual_750b_mi325x.yaml", "MI325X", "gfx942", 256.0, "xgmi_k4", "amd_spx"),
        ("dual_750b_mi355x.yaml", "MI355X", "gfx950", 288.0, "xgmi_k4", "amd_spx"),
        ("single_mi300x_cpx_multitenant.yaml", "MI300X", "gfx942", 192.0, "local_pcie", "amd_cpx"),
        ("single_mi355x_cpx_multitenant.yaml", "MI355X", "gfx950", 288.0, "local_pcie", "amd_cpx"),
    ],
)
def test_export_mesh_cli_standalone_and_fragment_all_shipped_stacks(
    tmp_path: Path,
    stack_file: str,
    expected_sku: str,
    expected_arch: str,
    expected_hbm: float,
    expected_ic: str,
    expected_kind: str,
) -> None:
    stack_path = STACKS_DIR / stack_file
    out_yaml = tmp_path / f"mesh_{stack_file}"

    # Standalone magic-box-mesh/v1 MeshConfig
    res_full = RUNNER.invoke(
        app,
        [
            "export-mesh",
            str(stack_path),
            "--tailscale-ip",
            "100.64.20.1",
            "--cost-tier",
            "workhorse",
            "--output",
            str(out_yaml),
        ],
    )
    assert res_full.exit_code == 0, res_full.output
    assert out_yaml.is_file()
    doc: dict[str, Any] = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert doc["apiVersion"] == "magic-box-mesh/v1"
    assert doc["kind"] == "MeshConfig"
    assert doc["fabric_domains"][0]["interconnect_kind"] == expected_ic
    assert doc["fabric_domains"][0]["collective_stack"] == "rccl"
    node = doc["nodes"][0]
    assert node["vendor"] == "amd"
    assert node["sku"] == expected_sku
    assert node["arch"] == expected_arch
    assert node["hbm_gib_per_device"] == pytest.approx(expected_hbm)
    assert node["hypervisor"]["kind"] == "rocm-magic-box"

    for pool in doc["pools"]:
        assert pool["patch_env_var"] == "ROCM_BOX_USE_PATCH"
        assert pool["engine"] == "sglang"
        # MI300X MXFP4 is non-native -> require_native_quant MUST be False
        if expected_sku == "MI300X" and pool["weight_dtype"] == "mxfp4":
            assert pool["require_native_quant"] is False
        for sl in pool["slices"]:
            assert sl["telemetry_adapter"] == "sglang_prometheus"
            assert sl["health_path"] == "/health"
            assert sl["metrics_path"] == "/metrics"
            assert sl["hardware_slice"]["kind"] == expected_kind
            if expected_kind == "amd_cpx":
                assert sl["hardware_slice"]["gpu_indices"] == [0]
                assert len(sl["hardware_slice"]["xcd_slice_indices"]) >= 1

    # Fragment magic-box-node/v1
    res_frag = RUNNER.invoke(
        app,
        ["export-mesh", str(stack_path), "--node-id", "amd-custom-01", "--fragment"],
    )
    assert res_frag.exit_code == 0, res_frag.output
    frag: dict[str, Any] = yaml.safe_load(res_frag.stdout)
    assert frag["schema_version"] == "magic-box-node/v1"
    assert "apiVersion" not in frag
    assert frag["nodes"][0]["node_id"] == "amd-custom-01"


def test_export_mesh_rejects_public_ip_and_awq_sets_require_native_false() -> None:
    cfg = load_stack_config(STACKS_DIR / "single_mi300x_cpx_multitenant.yaml")
    awq_vm = cfg.vms[2].model_copy(
        update={
            "workload": cfg.vms[2].workload.model_copy(
                update={"weight_dtype": QuantFormat.AWQ_INT4}
            )
        }
    )
    awq_cfg = cfg.model_copy(update={"vms": (cfg.vms[0], cfg.vms[1], awq_vm)})
    payload = build_mesh_export_payload(awq_cfg, tailscale_ip="127.0.0.1", cost_tier="economy")
    assert payload["network"]["mode"] == "loopback_mock"
    guard_pool = next(p for p in payload["pools"] if "vm-guard-fp8" in p["pool_id"])
    assert guard_pool["weight_dtype"] == "awq_int4"
    assert guard_pool["require_native_quant"] is False

    # Reject public IP
    with pytest.raises(ValueError, match="non-private"):
        build_mesh_export_payload(cfg, tailscale_ip="8.8.8.8")
