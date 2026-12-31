# SPDX-License-Identifier: Apache-2.0
"""Deterministic AMD Instinct GPU Hypervisor planner for SPX / DPX / QPX / CPX topologies.

Supports both Scale-Out Node Dual-750B (SPX/NPS1 4+4) and Single-GPU / Multi-GPU
Multi-Tenant XCD Partitioning (DPX / QPX / CPX) with mixed-quantization AI VMs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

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
    Fp8Format,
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
    WeightDType.FP8_FNUZ: 1.04,
    WeightDType.FP8_OCP: 1.04,
    WeightDType.MXFP8: 1.04,
    WeightDType.INT4: 0.53125,
    WeightDType.MXFP4: 0.53125,
    WeightDType.AWQ: 0.55,
}

ENGRAM_BYTES_PER_PARAM: dict[WeightDType, float] = {
    WeightDType.BF16: 2.00,
    WeightDType.FP8: 1.00,
    WeightDType.FP8_FNUZ: 1.00,
    WeightDType.FP8_OCP: 1.00,
    WeightDType.MXFP8: 1.00,
    WeightDType.INT4: 0.53125,
    WeightDType.MXFP4: 0.53125,
    WeightDType.AWQ: 0.55,
}

_FP8_SCALE_DTYPES: frozenset[WeightDType] = frozenset(
    {
        WeightDType.FP8,
        WeightDType.FP8_FNUZ,
        WeightDType.FP8_OCP,
        WeightDType.MXFP8,
        WeightDType.MXFP4,
    }
)

RECOMMENDED_750B_PARTITION = PartitionSpec(
    compute_mode=ComputePartitionMode.SPX,
    memory_mode=MemoryPartitionMode.NPS1,
)


def load_stack_config(path: Path) -> Dual750BStackConfig:
    """Load and strictly validate a GPU Hypervisor or Dual-750B stack YAML file."""
    raw_text = path.read_text(encoding="utf-8")
    loaded: Any = yaml.safe_load(raw_text)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping at top level of {path}, got {type(loaded).__name__}")
    return Dual750BStackConfig.model_validate(loaded)


def _classify_topology(
    config: Dual750BStackConfig,
) -> Literal["scale_out_node", "single_gpu_multitenant", "multi_gpu_partitioned"]:
    """Classify the stack into scale-out SPX node, single-GPU multi-tenant, or partitioned multi-GPU."""
    if config.physical_gpus == 1:
        return "single_gpu_multitenant"
    if config.partition.compute_mode == ComputePartitionMode.SPX:
        return "scale_out_node"
    return "multi_gpu_partitioned"


def _effective_workload_fp8_format(island: IslandSpec) -> Fp8Format:
    """Resolve effective FP8 format from explicit weight_dtype or fp8_format field."""
    if island.workload.weight_dtype == WeightDType.FP8_FNUZ:
        return Fp8Format.FNUZ_E4M3
    if island.workload.weight_dtype == WeightDType.FP8_OCP:
        return Fp8Format.OCP_E4M3
    return island.workload.fp8_format


def _is_native_quant_required(config: Dual750BStackConfig, island: IslandSpec) -> bool:
    """Return True if software quantization fallback is forbidden for this AI VM."""
    if island.require_native_quant:
        return True
    if island.quant_fallback_allowed is False:
        return True
    return not config.allow_software_mxfp4_fallback


def _sglang_quantization_flag(dtype: WeightDType) -> str | None:
    """Map planner WeightDType to the SGLang `--quantization` CLI argument."""
    mapping: dict[WeightDType, str | None] = {
        WeightDType.BF16: None,
        WeightDType.FP8: "fp8",
        WeightDType.FP8_FNUZ: "fp8",
        WeightDType.FP8_OCP: "fp8",
        WeightDType.MXFP8: "fp8",
        WeightDType.MXFP4: "mxfp4",
        WeightDType.INT4: "awq",
        WeightDType.AWQ: "awq",
    }
    return mapping[dtype]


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
        adjusted_backbone = max(0.0, backbone_weights_gib - raw_engram_gib)
        return adjusted_backbone, 0.0, raw_engram_gib

    if engram.placement == EngramPlacement.HBM_FULL:
        return backbone_weights_gib, raw_engram_gib, 0.0
    if engram.placement == EngramPlacement.HYBRID_HBM_CACHE:
        return backbone_weights_gib, engram.hbm_cache_gib, raw_engram_gib
    return backbone_weights_gib, 0.0, raw_engram_gib


def _build_env_vars(
    config: Dual750BStackConfig,
    island: IslandSpec,
    profile: HardwareProfile,
) -> dict[str, str]:
    """Build deterministic ROCm/SGLang/AITER environment variables for an island or AI VM."""
    if config.isolation_mode == IsolationMode.HARD:
        # Selective /dev/dri/renderD* mounting re-indexes visible logical GPUs/slices
        # to 0..N-1 inside each isolated container; passing host slice indices would double-remap.
        visible_devices = ",".join(str(idx) for idx in range(len(island.gpu_indices)))
    else:
        visible_devices = ",".join(str(gpu) for gpu in island.gpu_indices)

    uses_aiter = island.attention_backend == "aiter" or island.moe_runner_backend == "aiter"
    aiter_jit_dir = f"{config.aiter_jit_root}/{profile.gfx_arch.value}_rocm724/{island.island_id}"
    partition_str = (
        f"{config.partition.compute_mode.value}+{config.partition.memory_mode.value}"
    )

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
        "ROCM_BOX_QUANTIZATION": island.workload.weight_dtype.value,
        "ROCM_BOX_PARTITION": partition_str,
        "ROCM_BOX_VM_ROLE": island.role,
    }


def _build_launch_command(
    island: IslandSpec,
    recommended_mem_fraction_static: float,
) -> tuple[str, ...]:
    """Build deterministic SGLang launch command arguments for an island or AI VM."""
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
    quant_flag = _sglang_quantization_flag(island.workload.weight_dtype)
    if quant_flag is not None:
        cmd.extend(["--quantization", quant_flag])
    if island.role == "embedding":
        cmd.append("--is-embedding")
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
    """Compute exact slice HBM budget, KV headroom, diagnostics, and launch plan for one AI VM/island."""
    diagnostics: list[Diagnostic] = []
    workload = island.workload
    num_slices = len(island.gpu_indices)
    xcds_per_slice = profile.xcds_per_slice(config.partition.compute_mode)
    xcd_slices_allocated = num_slices * xcds_per_slice
    slice_hbm_gib = profile.slice_hbm_gib(config.partition.compute_mode)

    backbone_weights_gib, engram_hbm_gib, engram_host_ram_gib = _compute_weights_gib(
        island, diagnostics
    )
    total_weights_hbm_gib = backbone_weights_gib + engram_hbm_gib
    total_weights_gb_dec = total_weights_hbm_gib / DEC_GB_TO_GIB

    per_slice_overhead = (
        island.runtime_overhead_gib_per_gpu
        + island.hip_graph_workspace_gib_per_gpu
        + island.activation_workspace_gib_per_gpu
    )
    fixed_overhead_gib = float(num_slices) * per_slice_overhead
    total_hbm_gib = float(num_slices) * slice_hbm_gib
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

    # 1. HBM OOM check (exact per-slice binary GiB accounting)
    is_oom = available_kv_gib <= 0.0
    if is_oom:
        diagnostics.append(
            Diagnostic(
                code="HBM_OOM",
                severity=Severity.ERROR,
                island_id=island.island_id,
                message=(
                    f"VM/Island {island.island_id} ({workload.model_id}) overflows "
                    f"{profile.sku.value} {config.partition.compute_mode.value} slice HBM: "
                    f"weights ({total_weights_hbm_gib:.2f} GiB) + overhead "
                    f"({fixed_overhead_gib:.2f} GiB) exceed {total_hbm_gib:.2f} GiB "
                    f"({num_slices}x {slice_hbm_gib:.1f} GiB slices; deficit {available_kv_gib:.2f} GiB)."
                ),
                remediation=(
                    "Assign more XCD slices, switch to a smaller quantization format "
                    "(MXFP4/AWQ/INT4), offload Engram tables, or target MI325X / MI355X."
                ),
            )
        )

    # 2. Quantization hardware compatibility check (MXFP4 & explicit FP8-FNUZ vs FP8-OCP)
    native_required = _is_native_quant_required(config, island)
    is_incompatible_quant = False
    is_degraded_mxfp4 = False

    if workload.weight_dtype == WeightDType.MXFP4 and not profile.native_mxfp4:
        if native_required:
            is_incompatible_quant = True
            diagnostics.append(
                Diagnostic(
                    code="QUANT_INCOMPATIBLE_MXFP4",
                    severity=Severity.ERROR,
                    island_id=island.island_id,
                    message=(
                        f"VM/Island {island.island_id} requires native MXFP4, which is "
                        f"unsupported on {profile.sku.value} ({profile.gfx_arch.value}, CDNA3) "
                        "and software dequant fallback is disabled."
                    ),
                    remediation=(
                        "Deploy on MI350X/MI355X (gfx950) for native MXFP4 MFMA, use "
                        "fp8_fnuz/awq on gfx942, or explicitly enable software fallback."
                    ),
                )
            )
        else:
            is_degraded_mxfp4 = True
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
    effective_fp8_format = _effective_workload_fp8_format(island)
    if uses_fp8_family and effective_fp8_format != profile.native_fp8_format:
        explicit_fp8_dtype = workload.weight_dtype in (WeightDType.FP8_FNUZ, WeightDType.FP8_OCP)
        if explicit_fp8_dtype and native_required:
            is_incompatible_quant = True
            diagnostics.append(
                Diagnostic(
                    code="QUANT_INCOMPATIBLE_FP8",
                    severity=Severity.ERROR,
                    island_id=island.island_id,
                    message=(
                        f"VM/Island {island.island_id} explicitly requires "
                        f"{workload.weight_dtype.value} ({effective_fp8_format.value}), "
                        f"which conflicts with {profile.sku.value} ({profile.gfx_arch.value}) "
                        f"native {profile.native_fp8_format.value}."
                    ),
                    remediation=(
                        f"Use {profile.native_fp8_format.value} weights on {profile.sku.value}, "
                        "or disable require_native_quant to allow 2x runtime scale conversion."
                    ),
                )
            )
        else:
            diagnostics.append(
                Diagnostic(
                    code="FP8_FORMAT_ADAPTATION",
                    severity=Severity.WARN,
                    island_id=island.island_id,
                    message=(
                        f"Workload FP8 format ({effective_fp8_format.value}) differs from "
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

    # 3. NUMA alignment check (8-GPU OAM socket split applies in multi-socket SPX/partitioned nodes)
    if config.physical_gpus > 4:
        devs_per_gpu = profile.logical_devices_per_gpu(config.partition.compute_mode)
        expected_numa_nodes = {0 if (dev // devs_per_gpu) < 4 else 1 for dev in island.gpu_indices}
        if expected_numa_nodes != {island.numa_node}:
            diagnostics.append(
                Diagnostic(
                    code="NUMA_MISMATCH",
                    severity=Severity.WARN,
                    island_id=island.island_id,
                    message=(
                        f"Island {island.island_id} assigns logical devices {island.gpu_indices} "
                        f"to NUMA node {island.numa_node}, but 8-GPU OAM topology maps physical "
                        "GPUs 0..3 to NUMA 0 and GPUs 4..7 to NUMA 1."
                    ),
                    remediation="Align physical GPUs 0..3 with numa_node=0 and GPUs 4..7 with numa_node=1.",
                )
            )

    # 4. Tight HBM headroom warning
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
                    f"VM/Island {island.island_id} has tight HBM headroom: pre-KV utilization "
                    f"{pre_kv_utilization_pct:.2f}%, available KV {available_kv_gib:.2f} GiB "
                    f"(minimum target {island.min_kv_headroom_gib:.2f} GiB)."
                ),
                remediation=(
                    "Reduce cuda_graph_max_bs, assign an additional XCD slice, or use a higher-HBM SKU."
                ),
            )
        )

    # 5. AITER attention head alignment warning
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
                        f"VM/Island {island.island_id} has {workload.num_attention_heads} attention "
                        f"heads across tp_size={island.tp_size} ({heads_per_gpu} heads/slice), "
                        "which is not a multiple of 16 required for optimal AITER MLA kernels."
                    ),
                    remediation=(
                        "Adjust tp_size so heads_per_slice is divisible by 16 or use "
                        "attention_backend='triton'."
                    ),
                )
            )

    if is_oom:
        status = IslandStatus.OOM
    elif is_incompatible_quant:
        status = IslandStatus.INCOMPATIBLE
    elif is_tight:
        status = IslandStatus.TIGHT
    elif is_degraded_mxfp4:
        status = IslandStatus.DEGRADED_COMPUTE
    elif pre_kv_utilization_pct <= 75.0:
        status = IslandStatus.OPTIMAL
    else:
        status = IslandStatus.FEASIBLE

    # Interconnect calculation: intra-card XCD slices communicate over on-package Infinity Fabric;
    # multi-GPU SPX islands communicate over point-to-point xGMI links.
    if config.physical_gpus == 1:
        intra_island_xgmi_bidir_gbps_per_gpu = 0.0
    else:
        devs_per_gpu = profile.logical_devices_per_gpu(config.partition.compute_mode)
        distinct_phys_gpus = len({dev // devs_per_gpu for dev in island.gpu_indices})
        intra_links = min(max(0, distinct_phys_gpus - 1), profile.xgmi_links_per_gpu)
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
        role=island.role,
        weight_dtype=workload.weight_dtype,
        gpu_indices=island.gpu_indices,
        numa_node=island.numa_node,
        logical_devices_allocated=num_slices,
        xcd_slices_allocated=xcd_slices_allocated,
        slice_hbm_gib=slice_hbm_gib,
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


def _select_recommended_partition(
    config: Dual750BStackConfig,
    topology: Literal["scale_out_node", "single_gpu_multitenant", "multi_gpu_partitioned"],
) -> PartitionSpec:
    """Choose the recommended compute+memory partition for the workload class."""
    if topology == "single_gpu_multitenant":
        if config.partition.compute_mode == ComputePartitionMode.CPX:
            return PartitionSpec(
                compute_mode=ComputePartitionMode.CPX,
                memory_mode=MemoryPartitionMode.NPS4,
            )
        if config.partition.compute_mode == ComputePartitionMode.QPX:
            return PartitionSpec(
                compute_mode=ComputePartitionMode.QPX,
                memory_mode=MemoryPartitionMode.NPS4,
            )
        return config.partition
    return RECOMMENDED_750B_PARTITION


def plan_stack(
    config: Dual750BStackConfig,
    sku_override: AcceleratorSKU | str | None = None,
) -> PlanResult:
    """Compute a complete deterministic HBM, XCD partition, and launch plan."""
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
    topology = _classify_topology(config)
    recommended_partition = _select_recommended_partition(config, topology)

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
                    "Use SPX+NPS1 for scale-out Dual-750B or CPX+NPS4 / QPX+NPS4 for "
                    "multi-tenant single-GPU isolation (NPS2 requires gfx950)."
                ),
            )
        )
    elif topology != "single_gpu_multitenant" and config.partition != recommended_partition:
        node_diagnostics.append(
            Diagnostic(
                code="PART_NON_RECOMMENDED",
                severity=Severity.INFO,
                island_id=None,
                message=(
                    f"Configured partition {config.partition.compute_mode.value}+"
                    f"{config.partition.memory_mode.value} differs from recommended "
                    f"{recommended_partition.compute_mode.value}+"
                    f"{recommended_partition.memory_mode.value} for multi-GPU 750B islands."
                ),
                remediation=(
                    "Use SPX+NPS1 for 750B scale-out islands, or set physical_gpus: 1 "
                    "for single-GPU CPX/QPX multi-tenant AI VMs."
                ),
            )
        )

    island_results = tuple(_plan_island(config, isl, profile) for isl in config.islands)

    all_diagnostics: list[Diagnostic] = list(node_diagnostics)
    for isl_res in island_results:
        all_diagnostics.extend(isl_res.diagnostics)

    has_error = any(d.severity == Severity.ERROR for d in all_diagnostics)
    feasible = (not has_error) and all(
        isl.status not in (IslandStatus.OOM, IslandStatus.INCOMPATIBLE) for isl in island_results
    )
    has_degraded_compute = any(
        isl.status == IslandStatus.DEGRADED_COMPUTE
        or any(d.code == "COMPUTE_DEGRADED_MXFP4" for d in isl.diagnostics)
        for isl in island_results
    )

    rocm_image = config.rocm_image or profile.default_sglang_image
    gpu_selector = "0" if config.physical_gpus == 1 else "all"
    amd_smi_commands = (
        f"sudo amd-smi set --gpu {gpu_selector} --compute-partition {config.partition.compute_mode.value}",
        f"sudo amd-smi set --gpu {gpu_selector} --memory-partition {config.partition.memory_mode.value}",
        "amd-smi partition --current",
        "amd-smi topo --showall",
    )

    total_logical_devices = profile.total_logical_devices(
        config.physical_gpus, config.partition.compute_mode
    )
    allocated_logical_devices = sum(isl.logical_devices_allocated for isl in island_results)
    total_xcds = config.physical_gpus * profile.xcd_count
    allocated_xcds = sum(isl.xcd_slices_allocated for isl in island_results)
    slice_hbm_gib = profile.slice_hbm_gib(config.partition.compute_mode)
    node_hbm_gib = float(config.physical_gpus) * profile.hbm_gib_per_gpu

    return PlanResult(
        stack_name=config.stack_name,
        sku=profile.sku,
        gfx_arch=profile.gfx_arch,
        deployment_topology=topology,
        physical_gpus=config.physical_gpus,
        total_logical_devices=total_logical_devices,
        allocated_logical_devices=allocated_logical_devices,
        total_xcds=total_xcds,
        allocated_xcds=allocated_xcds,
        slice_hbm_gib=slice_hbm_gib,
        node_hbm_gib=node_hbm_gib,
        rocm_image=rocm_image,
        isolation_mode=config.isolation_mode,
        partition=config.partition,
        recommended_partition=recommended_partition,
        amd_smi_commands=amd_smi_commands,
        islands=island_results,
        feasible=feasible,
        has_degraded_compute=has_degraded_compute,
        diagnostics=tuple(all_diagnostics),
    )
