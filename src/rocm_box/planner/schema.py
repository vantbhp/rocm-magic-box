# SPDX-License-Identifier: Apache-2.0
"""Strict Pydantic v2 contracts for the AMD Instinct GPU Hypervisor Planner & Emitter.

Supports both Scale-Out Node Dual-750B (SPX/NPS1 4+4) and Single-GPU / Multi-GPU
Multi-Tenant XCD Partitioning (DPX / QPX / CPX) for mixed-quantization AI VMs.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

BYTES_PER_GIB: int = 1024**3
BYTES_PER_GB_DEC: int = 10**9
DEC_GB_TO_GIB: float = float(BYTES_PER_GB_DEC) / float(BYTES_PER_GIB)


class StrictModel(BaseModel):
    """Frozen, extra-forbidding contract base model."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class AcceleratorSKU(StrEnum):
    MI300X = "MI300X"
    MI325X = "MI325X"
    MI350X = "MI350X"
    MI355X = "MI355X"


class GfxArch(StrEnum):
    GFX942 = "gfx942"
    GFX950 = "gfx950"


class Fp8Format(StrEnum):
    OCP_E4M3 = "ocp_e4m3"
    FNUZ_E4M3 = "fnuz_e4m3"


class ComputePartitionMode(StrEnum):
    SPX = "SPX"
    DPX = "DPX"
    QPX = "QPX"
    CPX = "CPX"


class MemoryPartitionMode(StrEnum):
    NPS1 = "NPS1"
    NPS2 = "NPS2"
    NPS4 = "NPS4"


class WeightDType(StrEnum):
    BF16 = "bf16"
    FP8 = "fp8"
    FP8_FNUZ = "fp8_fnuz"
    FP8_OCP = "fp8_ocp"
    MXFP8 = "mxfp8"
    INT4 = "int4"
    MXFP4 = "mxfp4"
    AWQ = "awq"


class EngramPlacement(StrEnum):
    HBM_FULL = "hbm_full"
    HYBRID_HBM_CACHE = "hybrid_hbm_cache"
    HOST_OFFLOAD = "host_offload"


class IsolationMode(StrEnum):
    HARD = "hard"
    SOFT = "soft"


class IslandStatus(StrEnum):
    OPTIMAL = "OPTIMAL"
    FEASIBLE = "FEASIBLE"
    TIGHT = "TIGHT"
    DEGRADED_COMPUTE = "DEGRADED_COMPUTE"
    INCOMPATIBLE = "INCOMPATIBLE"
    OOM = "OOM"


class Severity(StrEnum):
    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"


class PartitionSpec(StrictModel):
    """AMD Instinct compute & memory partitioning configuration."""

    compute_mode: ComputePartitionMode = ComputePartitionMode.SPX
    memory_mode: MemoryPartitionMode = MemoryPartitionMode.NPS1

    @property
    def compute_partitions(self) -> int:
        return {"SPX": 1, "DPX": 2, "QPX": 4, "CPX": 8}[self.compute_mode.value]

    @property
    def memory_partitions(self) -> int:
        return {"NPS1": 1, "NPS2": 2, "NPS4": 4}[self.memory_mode.value]

    @property
    def xcds_per_slice(self) -> int:
        """Number of physical XCDs assigned to each logical GPU slice (8 XCDs/GPU)."""
        return 8 // self.compute_partitions

    @model_validator(mode="after")
    def check_partition_ratio(self) -> PartitionSpec:
        if self.memory_partitions > self.compute_partitions:
            raise ValueError(
                f"Invalid AMD partition pairing {self.compute_mode.value}+{self.memory_mode.value}: "
                f"memory partitions ({self.memory_partitions}) cannot exceed "
                f"compute partitions ({self.compute_partitions})."
            )
        return self


class EngramSpec(StrictModel):
    """DeepSeek Engram conditional memory lookup table configuration."""

    params_b: PositiveFloat = 196.0
    dtype: WeightDType = WeightDType.FP8
    placement: EngramPlacement = EngramPlacement.HBM_FULL
    hbm_cache_gib: float = Field(default=0.0, ge=0.0)
    shard_mode: Literal["column", "row"] = "column"
    ngram_orders: tuple[int, ...] = (2, 3, 4)
    included_in_checkpoint_override: bool = False

    @model_validator(mode="after")
    def check_placement_cache(self) -> EngramSpec:
        if self.placement == EngramPlacement.HYBRID_HBM_CACHE and self.hbm_cache_gib <= 0.0:
            raise ValueError("hybrid_hbm_cache requires hbm_cache_gib > 0")
        if self.placement == EngramPlacement.HBM_FULL and self.hbm_cache_gib > 0.0:
            raise ValueError("hbm_full cannot also specify hbm_cache_gib > 0")
        return self


class LoopTransformerSpec(StrictModel):
    """Looped recursive Transformer specification (e.g., GLM-5.4)."""

    prelude_layers: PositiveInt = 26
    loop_layers: PositiveInt = 28
    loop_iterations: PositiveInt = Field(default=2, ge=1)
    coda_layers: PositiveInt = 24
    reuse_sparse_kv_indices: bool = True
    loop_swa_window_tokens: PositiveInt = 128

    @property
    def physical_layers(self) -> int:
        return self.prelude_layers + self.loop_layers + self.coda_layers

    @property
    def effective_layers(self) -> int:
        return self.prelude_layers + (self.loop_layers * self.loop_iterations) + self.coda_layers


class ModelWorkloadSpec(StrictModel):
    """Model weight, quantization, KV, and layer geometry specification."""

    model_id: str
    hf_repo: str
    checkpoint_provenance: str = "official"
    backbone_params_b: PositiveFloat
    weight_dtype: WeightDType
    fp8_format: Fp8Format = Fp8Format.OCP_E4M3
    checkpoint_size_gb_override: PositiveFloat | None = None
    effective_bytes_per_param_override: PositiveFloat | None = None
    kv_bytes_per_token: PositiveFloat
    kv_is_mla_replicated_under_tp: bool = False
    target_context_tokens: PositiveInt = 131072
    engram: EngramSpec | None = None
    loop_spec: LoopTransformerSpec | None = None
    hidden_size: PositiveInt | None = None
    intermediate_size: PositiveInt | None = None
    moe_intermediate_size: PositiveInt | None = None
    num_attention_heads: PositiveInt | None = None
    num_experts: PositiveInt | None = None
    top_k: PositiveInt | None = None

    @model_validator(mode="after")
    def sync_explicit_fp8_format(self) -> ModelWorkloadSpec:
        """Keep fp8_format aligned when weight_dtype explicitly names fp8_fnuz or fp8_ocp."""
        if self.weight_dtype == WeightDType.FP8_FNUZ and self.fp8_format != Fp8Format.FNUZ_E4M3:
            object.__setattr__(self, "fp8_format", Fp8Format.FNUZ_E4M3)
        elif self.weight_dtype == WeightDType.FP8_OCP and self.fp8_format != Fp8Format.OCP_E4M3:
            object.__setattr__(self, "fp8_format", Fp8Format.OCP_E4M3)
        return self


class IslandSpec(StrictModel):
    """One isolated GPU island or partitioned AI VM inside an AMD Instinct node/card."""

    island_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    name: str
    role: str = "llm"
    gpu_indices: tuple[int, ...] = Field(min_length=1, max_length=64)
    numa_node: int = Field(default=0, ge=0, le=1)
    http_port: int = Field(ge=1024, le=65535)
    master_port: int = Field(ge=1024, le=65535)
    tp_size: PositiveInt = 1
    ep_size: PositiveInt = 1
    enable_dp_attention: bool = False
    attention_backend: Literal["aiter", "triton"] = "aiter"
    moe_runner_backend: Literal["aiter", "triton"] = "aiter"
    page_size: PositiveInt = 16
    cuda_graph_max_bs: PositiveInt = 128
    mem_fraction_static: float | None = Field(default=None, gt=0.1, le=0.95)
    runtime_overhead_gib_per_gpu: float = Field(default=6.0, ge=0.0)
    hip_graph_workspace_gib_per_gpu: float = Field(default=8.0, ge=0.0)
    activation_workspace_gib_per_gpu: float = Field(default=4.0, ge=0.0)
    min_kv_headroom_gib: float = Field(default=32.0, ge=0.0)
    use_patch: bool = False
    require_native_quant: bool = False
    quant_fallback_allowed: bool | None = None
    workload: ModelWorkloadSpec

    @model_validator(mode="before")
    @classmethod
    def accept_vm_field_aliases(cls, data: Any) -> Any:
        """Accept `vm_id` as an ergonomic YAML alias for `island_id` and `slice_indices` for `gpu_indices`."""
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "vm_id" in normalized and "island_id" not in normalized:
            normalized["island_id"] = normalized.pop("vm_id")
        if "slice_indices" in normalized and "gpu_indices" not in normalized:
            normalized["gpu_indices"] = normalized.pop("slice_indices")
        return normalized


AIVMSpec = IslandSpec


class Dual750BStackConfig(StrictModel):
    """Top-level AMD Instinct GPU Hypervisor stack configuration.

    Handles both 8-GPU Scale-Out Node stacks (`SPX+NPS1`, Dual-750B 4+4) and
    Single-GPU / Multi-GPU partitioned multi-tenant AI VM stacks (`DPX`/`QPX`/`CPX`).
    """

    stack_name: str
    sku: AcceleratorSKU
    physical_gpus: int = Field(default=8, ge=1, le=8)
    partition: PartitionSpec = Field(default_factory=PartitionSpec)
    isolation_mode: IsolationMode = IsolationMode.HARD
    allow_software_mxfp4_fallback: bool = True
    rocm_image: str | None = None
    aiter_jit_root: str = "/var/cache/aiter"
    rccl_msccl_enable: bool = False
    use_aiter_custom_ar: bool = True
    hsa_no_scratch_reclaim: bool = True
    gpu_max_hw_queues: PositiveInt = 2
    islands: tuple[IslandSpec, ...] = Field(min_length=1, max_length=64)

    @property
    def vms(self) -> tuple[IslandSpec, ...]:
        """Alias for `islands` in multi-tenant AI VM hypervisor terminology."""
        return self.islands

    @property
    def max_logical_devices(self) -> int:
        """Total logical GPU devices exposed across the node/card under the active partition."""
        return self.physical_gpus * self.partition.compute_partitions

    @model_validator(mode="before")
    @classmethod
    def accept_vms_alias(cls, data: Any) -> Any:
        """Allow top-level `vms:` in multi-tenant YAML configs as an alias for `islands:`."""
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "vms" in normalized and "islands" not in normalized:
            normalized["islands"] = normalized.pop("vms")
        return normalized

    @model_validator(mode="after")
    def validate_cluster_invariants(self) -> Dual750BStackConfig:
        seen_devices: set[int] = set()
        seen_ids: set[str] = set()
        seen_ports: set[int] = set()
        max_devices = self.max_logical_devices
        total_assigned = 0

        for isl in self.islands:
            if isl.island_id in seen_ids:
                raise ValueError(f"Duplicate island_id / vm_id: {isl.island_id}")
            seen_ids.add(isl.island_id)

            for port in (isl.http_port, isl.master_port):
                if port in seen_ports:
                    raise ValueError(f"Port collision detected across VMs/islands: {port}")
                seen_ports.add(port)

            total_assigned += len(isl.gpu_indices)
            for dev in isl.gpu_indices:
                if not (0 <= dev < max_devices):
                    raise ValueError(
                        f"Logical GPU/slice index {dev} out of valid range 0..{max_devices - 1} "
                        f"for {self.physical_gpus}x {self.sku.value} in "
                        f"{self.partition.compute_mode.value} mode"
                    )
                if dev in seen_devices:
                    raise ValueError(
                        f"Overlapping GPU index {dev} (logical slice) violates strict hardware isolation"
                    )
                seen_devices.add(dev)

            if isl.tp_size > len(isl.gpu_indices):
                raise ValueError(
                    f"VM/Island {isl.island_id}: tp_size ({isl.tp_size}) exceeds assigned logical "
                    f"devices ({len(isl.gpu_indices)}) in {self.partition.compute_mode.value} mode"
                )

        if total_assigned > max_devices:
            raise ValueError(
                f"Total allocated logical slices ({total_assigned}) exceed node capacity "
                f"({max_devices}) for {self.physical_gpus}x {self.sku.value} in "
                f"{self.partition.compute_mode.value} mode"
            )

        return self


HypervisorStackConfig = Dual750BStackConfig


class Diagnostic(StrictModel):
    """Structured planner/auditor diagnostic with actionable remediation."""

    code: str
    severity: Severity
    island_id: str | None = None
    message: str
    remediation: str | None = None


class IslandPlanResult(StrictModel):
    """Deterministic HBM, KV, topology, and launch plan for a single island or AI VM."""

    island_id: str
    name: str
    role: str = "llm"
    weight_dtype: WeightDType
    gpu_indices: tuple[int, ...]
    numa_node: int
    logical_devices_allocated: int
    xcd_slices_allocated: int
    slice_hbm_gib: float
    total_hbm_gib: float
    backbone_weights_gib: float
    engram_hbm_gib: float
    engram_host_ram_gib: float
    total_weights_hbm_gib: float
    total_weights_gb_dec: float
    fixed_overhead_gib: float
    available_kv_gib: float
    pre_kv_utilization_pct: float
    recommended_mem_fraction_static: float
    kv_replication_factor: int
    max_kv_tokens: int
    intra_island_xgmi_bidir_gbps_per_gpu: float
    cross_island_contention_links: int
    physical_layers: int | None
    effective_layers: int | None
    status: IslandStatus
    env_vars: dict[str, str]
    launch_command: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]


class PlanResult(StrictModel):
    """Complete deterministic plan for an AMD Instinct hypervisor node or single partitioned card."""

    stack_name: str
    sku: AcceleratorSKU
    gfx_arch: GfxArch
    deployment_topology: Literal[
        "scale_out_node",
        "single_gpu_multitenant",
        "multi_gpu_partitioned",
    ]
    physical_gpus: int
    total_logical_devices: int
    allocated_logical_devices: int
    total_xcds: int
    allocated_xcds: int
    slice_hbm_gib: float
    node_hbm_gib: float
    rocm_image: str
    isolation_mode: IsolationMode
    partition: PartitionSpec
    recommended_partition: PartitionSpec
    amd_smi_commands: tuple[str, ...]
    islands: tuple[IslandPlanResult, ...]
    feasible: bool
    has_degraded_compute: bool
    diagnostics: tuple[Diagnostic, ...]
