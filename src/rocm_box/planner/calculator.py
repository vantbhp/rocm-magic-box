# SPDX-License-Identifier: Apache-2.0
"""Deterministic HBM, KV headroom, xGMI topology, and launch planner for Dual-750B stacks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from rocm_box.hardware.profiles import HardwareProfile, get_hardware_profile
from rocm_box.planner.schema import (
    BYTES_PER_GIB,
    DEC_GB_TO_GIB,
    AcceleratorSKU,
    ComputePartitionMode,
    Diagnostic,
    Dual750BStackConfig,
    EngramPlacement,
    IslandPlanResult,
    IslandSpec,
    IslandStatus,
    IsolationMode,
    MemoryPartitionMode,
    PartitionSpec,
    PlanResult,
    Severity,
    WeightDType,
)

BACKBONE_BYTES_PER_PARAM: dict[WeightDType, float] = {
    WeightDType.BF16: 2.00,
    WeightDType.FP8: 1.04,
    WeightDType.MXFP8: 1.04,
    WeightDType.INT4: 0.53125,
    WeightDType.MXFP4: 0.53125,
}

ENGRAM_BYTES_PER_PARAM: dict[WeightDType, float] = {
    WeightDType.BF16: 2.00,
    WeightDType.FP8: 1.00,
    WeightDType.MXFP8: 1.00,
    WeightDType.INT4: 0.53125,
    WeightDType.MXFP4: 0.53125,
}

_FP8_SCALE_DTYPES: frozenset[WeightDType] = frozenset(
    {WeightDType.FP8, WeightDType.MXFP8, WeightDType.MXFP4}
)

RECOMMENDED_750B_PARTITION = PartitionSpec(
    compute_mode=ComputePartitionMode.SPX,
    memory_mode=MemoryPartitionMode.NPS1,
)


def load_stack_config(path: Path) -> Dual750BStackConfig:
    """Load and strictly validate a Dual-750B stack configuration YAML file."""
    raw_text = path.read_text(encoding="utf-8")
    loaded: Any = yaml.safe_load(raw_text)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping at top level of {path}, got {type(loaded).__name__}")
    return Dual750BStackConfig.model_validate(loaded)


def _compute_weights_gib(
    island: IslandSpec,
    diagnostics: list[Diagnostic],
) -> tuple[float, float, float]:
    """Return (backbone_weights_gib, engram_hbm_gib, engram_host_ram_gib)."""
    workload = island.workload
    if workload.checkpoint_size_gb_override is not None:
        backbone_weights_gib = workload.checkpoint_size_gb_override * DEC_GB_TO_GIB
    else:
        backbone_bpp = (
            workload.effective_bytes_per_param_override
            if workload.effective_bytes_per_param_override is not None
            else BACKBONE_BYTES_PER_PARAM[workload.weight_dtype]
        )
        backbone_weights_gib = workload.backbone_params_b * backbone_bpp * DEC_GB_TO_GIB

    engram = workload.engram
    if engram is None:
        return backbone_weights_gib, 0.0, 0.0

    engram_bpp = ENGRAM_BYTES_PER_PARAM[engram.dtype]
    raw_engram_gib = engram.params_b * engram_bpp * DEC_GB_TO_GIB

    if engram.included_in_checkpoint_override and workload.checkpoint_size_gb_override is not None:
        if engram.placement == EngramPlacement.HBM_FULL:
            diagnostics.append(
                Diagnostic(
                    code="ENGRAM_INCLUDED_IN_CHECKPOINT",
                    severity=Severity.INFO,
                    island_id=island.island_id,
                    message=(
                        f"Engram table ({engram.params_b:.1f}B, {engram.dtype.value}) is already "
                        f"included in checkpoint_size_gb_override "
                        f"({workload.checkpoint_size_gb_override:.1f} GB dec); "
                        "skipping duplicate HBM addition."
                    ),
                )
            )
            return backbone_weights_gib, 0.0, 0.0
        if engram.placement == EngramPlacement.HYBRID_HBM_CACHE:
            adjusted_backbone = max(0.0, backbone_weights_gib - raw_engram_gib)
            return adjusted_backbone, engram.hbm_cache_gib, raw_engram_gib
        # EngramPlacement.HOST_OFFLOAD
        adjusted_backbone = max(0.0, backbone_weights_gib - raw_engram_gib)
        return adjusted_backbone, 0.0, raw_engram_gib

    if engram.placement == EngramPlacement.HBM_FULL:
        return backbone_weights_gib, raw_engram_gib, 0.0
    if engram.placement == EngramPlacement.HYBRID_HBM_CACHE:
        return backbone_weights_gib, engram.hbm_cache_gib, raw_engram_gib
    # EngramPlacement.HOST_OFFLOAD
    return backbone_weights_gib, 0.0, raw_engram_gib


def _build_env_vars(
    config: Dual750BStackConfig,
    island: IslandSpec,
    profile: HardwareProfile,
) -> dict[str, str]:
    """Build deterministic ROCm/SGLang/AITER environment variables for an island."""
    if config.isolation_mode == IsolationMode.HARD:
        # Selective /dev/dri/renderD* mounting re-indexes visible GPUs to 0..N-1 inside
        # each isolated container; passing physical 4,5,6,7 would double-remap and fail.
        visible_devices = ",".join(str(idx) for idx in range(len(island.gpu_indices)))
    else:
        visible_devices = ",".join(str(gpu) for gpu in island.gpu_indices)

    uses_aiter = island.attention_backend == "aiter" or island.moe_runner_backend == "aiter"
    aiter_jit_dir = f"{config.aiter_jit_root}/{profile.gfx_arch.value}_rocm724/{island.island_id}"

    return {
        "ROCR_VISIBLE_DEVICES": visible_devices,
        "HIP_VISIBLE_DEVICES": visible_devices,
        "AITER_JIT_DIR": aiter_jit_dir,
        "SGLANG_USE_AITER": "1" if uses_aiter else "0",
        "SGLANG_USE_AITER_UNIFIED_ATTN": "1" if island.attention_backend == "aiter" else "0",
        "SGLANG_USE_AITER_AR": "1" if config.use_aiter_custom_ar else "0",
        "HSA_NO_SCRATCH_RECLAIM": "1" if config.hsa_no_scratch_reclaim else "0",
        "RCCL_MSCCL_ENABLE": "1" if config.rccl_msccl_enable else "0",
        "GPU_MAX_HW_QUEUES": str(config.gpu_max_hw_queues),
        "TORCH_NCCL_HIGH_PRIORITY": "1",
        "ROCM_BOX_USE_PATCH": "1" if island.use_patch else "0",
        "ROCM_BOX_FP8_FORMAT": profile.native_fp8_format.value,
    }


def _build_launch_command(
    island: IslandSpec,
    recommended_mem_fraction_static: float,
) -> tuple[str, ...]:
    """Build deterministic SGLang launch command arguments for an island."""
    cmd: list[str] = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        island.workload.hf_repo,
        "--host",
        "0.0.0.0",
        "--port",
        str(island.http_port),
        "--dist-init-addr",
        f"127.0.0.1:{island.master_port}",
        "--tp-size",
        str(island.tp_size),
        "--attention-backend",
        island.attention_backend,
        "--moe-runner-backend",
        island.moe_runner_backend,
        "--page-size",
        str(island.page_size),
        "--mem-fraction-static",
        f"{recommended_mem_fraction_static:.3f}",
        "--cuda-graph-max-bs",
        str(island.cuda_graph_max_bs),
    ]
    if island.enable_dp_attention:
        cmd.append("--enable-dp-attention")
    if island.ep_size > 1:
        cmd.extend(["--ep-size", str(island.ep_size)])
    return tuple(cmd)


def _plan_island(
    config: Dual750BStackConfig,
    island: IslandSpec,
    profile: HardwareProfile,
) -> IslandPlanResult:
    """Compute exact HBM budget, KV headroom, diagnostics, and launch plan for one island."""
    diagnostics: list[Diagnostic] = []
    workload = island.workload
    num_gpus = len(island.gpu_indices)

    backbone_weights_gib, engram_hbm_gib, engram_host_ram_gib = _compute_weights_gib(
        island, diagnostics
    )
    total_weights_hbm_gib = backbone_weights_gib + engram_hbm_gib
    total_weights_gb_dec = total_weights_hbm_gib / DEC_GB_TO_GIB

    per_gpu_overhead = (
        island.runtime_overhead_gib_per_gpu
        + island.hip_graph_workspace_gib_per_gpu
        + island.activation_workspace_gib_per_gpu
    )
    fixed_overhead_gib = float(num_gpus) * per_gpu_overhead
    total_hbm_gib = float(num_gpus) * profile.hbm_gib_per_gpu
    available_kv_gib = total_hbm_gib - total_weights_hbm_gib - fixed_overhead_gib
    pre_kv_utilization_pct = round(
        ((total_weights_hbm_gib + fixed_overhead_gib) / total_hbm_gib) * 100.0,
        2,
    )

    if island.mem_fraction_static is not None:
        recommended_mem_fraction_static = round(island.mem_fraction_static, 3)
    else:
        raw_frac = (total_hbm_gib - fixed_overhead_gib) / total_hbm_gib
        recommended_mem_fraction_static = round(min(0.88, max(0.50, raw_frac)), 3)

    kv_replication_factor = (
        island.tp_size
        if (workload.kv_is_mla_replicated_under_tp and not island.enable_dp_attention)
        else 1
    )
    max_kv_tokens = max(
        0,
        int(
            (available_kv_gib * float(BYTES_PER_GIB))
            // (workload.kv_bytes_per_token * float(kv_replication_factor))
        ),
    )

    # Diagnostics evaluation
    is_oom = available_kv_gib <= 0.0
    if is_oom:
        diagnostics.append(
            Diagnostic(
                code="HBM_OOM",
                severity=Severity.ERROR,
                island_id=island.island_id,
                message=(
                    f"Island {island.island_id} ({workload.model_id}) overflows {profile.sku.value} "
                    f"HBM: weights ({total_weights_hbm_gib:.2f} GiB) + overhead "
                    f"({fixed_overhead_gib:.2f} GiB) exceed {total_hbm_gib:.2f} GiB "
                    f"(deficit {available_kv_gib:.2f} GiB)."
                ),
                remediation=(
                    "Switch to INT4/MXFP4 weights, enable hybrid/host Engram offload, or "
                    "target MI325X (256 GiB/GPU) / MI355X (288 GiB/GPU)."
                ),
            )
        )

    is_degraded_mxfp4 = workload.weight_dtype == WeightDType.MXFP4 and not profile.native_mxfp4
    if is_degraded_mxfp4:
        diagnostics.append(
            Diagnostic(
                code="COMPUTE_DEGRADED_MXFP4",
                severity=Severity.WARN,
                island_id=island.island_id,
                message=(
                    f"{profile.sku.value} ({profile.gfx_arch.value}) lacks native MXFP4 MFMA "
                    "instructions; weights require software W4A8/W4A16 dequantization."
                ),
                remediation=(
                    "Deploy on MI350X/MI355X (gfx950) for native MXFP4 MFMA throughput, "
                    "or use native FP8 checkpoints on MI325X."
                ),
            )
        )

    uses_fp8_family = workload.weight_dtype in _FP8_SCALE_DTYPES or (
        workload.engram is not None and workload.engram.dtype in _FP8_SCALE_DTYPES
    )
    if uses_fp8_family and workload.fp8_format != profile.native_fp8_format:
        diagnostics.append(
            Diagnostic(
                code="FP8_FORMAT_ADAPTATION",
                severity=Severity.WARN,
                island_id=island.island_id,
                message=(
                    f"Workload FP8 format ({workload.fp8_format.value}) differs from "
                    f"{profile.sku.value} ({profile.gfx_arch.value}) native format "
                    f"({profile.native_fp8_format.value}): CDNA3 gfx942 uses FNUZ "
                    "(bias=8, max=240.0) whereas CDNA4 gfx950 uses OCP (bias=7, max=448.0), "
                    "requiring 2x scale adaptation."
                ),
                remediation=(
                    "Enable runtime FP8 scale conversion (2x scale factor) or load a "
                    f"checkpoint quantized for {profile.native_fp8_format.value}."
                ),
            )
        )

    expected_numa_nodes = {0 if gpu < 4 else 1 for gpu in island.gpu_indices}
    if expected_numa_nodes != {island.numa_node}:
        diagnostics.append(
            Diagnostic(
                code="NUMA_MISMATCH",
                severity=Severity.WARN,
                island_id=island.island_id,
                message=(
                    f"Island {island.island_id} assigns GPUs {island.gpu_indices} to "
                    f"NUMA node {island.numa_node}, but 8-GPU OAM topology maps GPUs 0..3 "
                    "to NUMA 0 and GPUs 4..7 to NUMA 1."
                ),
                remediation="Align GPUs 0..3 with numa_node=0 and GPUs 4..7 with numa_node=1.",
            )
        )

    is_tight = not is_oom and (
        pre_kv_utilization_pct > 88.0 or available_kv_gib < island.min_kv_headroom_gib
    )
    if is_tight:
        diagnostics.append(
            Diagnostic(
                code="HBM_TIGHT",
                severity=Severity.WARN,
                island_id=island.island_id,
                message=(
                    f"Island {island.island_id} has tight HBM headroom: pre-KV utilization "
                    f"{pre_kv_utilization_pct:.2f}%, available KV {available_kv_gib:.2f} GiB "
                    f"(minimum target {island.min_kv_headroom_gib:.2f} GiB)."
                ),
                remediation=(
                    "Reduce cuda_graph_max_bs, offload Engram tables, or use a higher-HBM SKU."
                ),
            )
        )

    if workload.num_attention_heads is not None and island.attention_backend == "aiter":
        divisible_by_tp = (workload.num_attention_heads % island.tp_size) == 0
        heads_per_gpu = workload.num_attention_heads // island.tp_size
        if not divisible_by_tp or (heads_per_gpu % 16) != 0:
            diagnostics.append(
                Diagnostic(
                    code="AITER_MLA_HEAD_ALIGN",
                    severity=Severity.WARN,
                    island_id=island.island_id,
                    message=(
                        f"Island {island.island_id} has {workload.num_attention_heads} attention "
                        f"heads across tp_size={island.tp_size} ({heads_per_gpu} heads/GPU), "
                        "which is not a multiple of 16 required for optimal AITER MLA kernels."
                    ),
                    remediation=(
                        "Adjust tp_size so heads_per_gpu is divisible by 16 or fall back to "
                        "attention_backend='triton'."
                    ),
                )
            )

    if is_oom:
        status = IslandStatus.OOM
    elif is_tight:
        status = IslandStatus.TIGHT
    elif is_degraded_mxfp4:
        status = IslandStatus.DEGRADED_COMPUTE
    elif pre_kv_utilization_pct <= 75.0:
        status = IslandStatus.OPTIMAL
    else:
        status = IslandStatus.FEASIBLE

    intra_links = min(max(0, num_gpus - 1), profile.xgmi_links_per_gpu)
    intra_island_xgmi_bidir_gbps_per_gpu = float(intra_links) * profile.xgmi_bidir_gbps_per_link

    physical_layers = workload.loop_spec.physical_layers if workload.loop_spec is not None else None
    effective_layers = (
        workload.loop_spec.effective_layers if workload.loop_spec is not None else None
    )

    env_vars = _build_env_vars(config, island, profile)
    launch_command = _build_launch_command(island, recommended_mem_fraction_static)

    return IslandPlanResult(
        island_id=island.island_id,
        name=island.name,
        gpu_indices=island.gpu_indices,
        numa_node=island.numa_node,
        total_hbm_gib=total_hbm_gib,
        backbone_weights_gib=backbone_weights_gib,
        engram_hbm_gib=engram_hbm_gib,
        engram_host_ram_gib=engram_host_ram_gib,
        total_weights_hbm_gib=total_weights_hbm_gib,
        total_weights_gb_dec=total_weights_gb_dec,
        fixed_overhead_gib=fixed_overhead_gib,
        available_kv_gib=available_kv_gib,
        pre_kv_utilization_pct=pre_kv_utilization_pct,
        recommended_mem_fraction_static=recommended_mem_fraction_static,
        kv_replication_factor=kv_replication_factor,
        max_kv_tokens=max_kv_tokens,
        intra_island_xgmi_bidir_gbps_per_gpu=intra_island_xgmi_bidir_gbps_per_gpu,
        cross_island_contention_links=0,
        physical_layers=physical_layers,
        effective_layers=effective_layers,
        status=status,
        env_vars=env_vars,
        launch_command=launch_command,
        diagnostics=tuple(diagnostics),
    )


def plan_stack(
    config: Dual750BStackConfig,
    sku_override: AcceleratorSKU | str | None = None,
) -> PlanResult:
    """Compute a complete deterministic HBM, partition, and launch plan for a node stack."""
    effective_sku = (
        config.sku
        if sku_override is None
        else (
            sku_override
            if isinstance(sku_override, AcceleratorSKU)
            else AcceleratorSKU(sku_override.upper())
        )
    )
    profile = get_hardware_profile(effective_sku)

    node_diagnostics: list[Diagnostic] = []
    compute_supported = config.partition.compute_mode in profile.supported_compute_modes
    memory_supported = config.partition.memory_mode in profile.supported_memory_modes
    if not compute_supported or not memory_supported:
        supported_mem = ", ".join(m.value for m in profile.supported_memory_modes)
        supported_comp = ", ".join(c.value for c in profile.supported_compute_modes)
        node_diagnostics.append(
            Diagnostic(
                code="PART_UNSUPPORTED",
                severity=Severity.ERROR,
                island_id=None,
                message=(
                    f"Partition {config.partition.compute_mode.value}+"
                    f"{config.partition.memory_mode.value} is not supported on "
                    f"{profile.sku.value} ({profile.gfx_arch.value}); supported compute="
                    f"[{supported_comp}], memory=[{supported_mem}]."
                ),
                remediation=(
                    "Use SPX+NPS1 (recommended for 750B islands) or select a SKU that "
                    "supports this memory partition mode (e.g. NPS2 requires gfx950)."
                ),
            )
        )
    elif config.partition != RECOMMENDED_750B_PARTITION:
        node_diagnostics.append(
            Diagnostic(
                code="PART_NON_RECOMMENDED",
                severity=Severity.INFO,
                island_id=None,
                message=(
                    f"Configured partition {config.partition.compute_mode.value}+"
                    f"{config.partition.memory_mode.value} differs from recommended "
                    "SPX+NPS1 for 4-GPU Dual-750B islands."
                ),
                remediation="Use SPX+NPS1 to maximize unified HBM capacity and xGMI locality.",
            )
        )

    island_results = tuple(_plan_island(config, isl, profile) for isl in config.islands)

    all_diagnostics: list[Diagnostic] = list(node_diagnostics)
    for isl_res in island_results:
        all_diagnostics.extend(isl_res.diagnostics)

    has_error = any(d.severity == Severity.ERROR for d in all_diagnostics)
    feasible = (not has_error) and all(isl.status != IslandStatus.OOM for isl in island_results)
    has_degraded_compute = any(
        isl.status == IslandStatus.DEGRADED_COMPUTE
        or any(d.code == "COMPUTE_DEGRADED_MXFP4" for d in isl.diagnostics)
        for isl in island_results
    )

    rocm_image = config.rocm_image or profile.default_sglang_image
    amd_smi_commands = (
        f"sudo amd-smi set --gpu all --compute-partition {config.partition.compute_mode.value}",
        f"sudo amd-smi set --gpu all --memory-partition {config.partition.memory_mode.value}",
        "amd-smi topo --showall",
    )

    return PlanResult(
        stack_name=config.stack_name,
        sku=profile.sku,
        gfx_arch=profile.gfx_arch,
        rocm_image=rocm_image,
        isolation_mode=config.isolation_mode,
        partition=config.partition,
        recommended_partition=RECOMMENDED_750B_PARTITION,
        amd_smi_commands=amd_smi_commands,
        islands=island_results,
        feasible=feasible,
        has_degraded_compute=has_degraded_compute,
        diagnostics=tuple(all_diagnostics),
    )
