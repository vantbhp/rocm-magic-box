# SPDX-License-Identifier: Apache-2.0
"""Strict Pydantic v2 contracts for the AMD Instinct GPU Hypervisor Planner & Emitter.

Supports both Scale-Out Node Dual-750B (SPX/NPS1 4+4) and Single-GPU / Multi-GPU
Multi-Tenant XCD Partitioning (DPX / QPX / CPX) for mixed-quantization AI VMs.
Canonical cross-hypervisor classes (`HypervisorStackConfig`, `AiVmSpec`, `QuantFormat`,
`VmStatus`, `VmPlanResult`) align with `cuda-magic-box` and `magic-box-mesh`, while
preserving legacy aliases (`Dual750BStackConfig`, `IslandSpec`, `WeightDType`,
`IslandStatus`, `IslandPlanResult`, YAML `islands:` / `island_id:`).
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    computed_field,
    field_validator,
    model_validator,
)

BYTES_PER_GIB: int = 1024**3
BYTES_PER_GB_DEC: int = 10**9
DEC_GB_TO_GIB: float = float(BYTES_PER_GB_DEC) / float(BYTES_PER_GIB)
PLAN_SCHEMA_VERSION: str = "magic-box/v1"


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


class QuantFormat(StrEnum):
    """Canonical quantization formats aligned with `magic-box-node/v1`."""

    BF16 = "bf16"
    FP8 = "fp8"
    FP8_FNUZ = "fp8_fnuz"
    FP8_OCP = "fp8_ocp"
    MXFP8 = "mxfp8"
    INT4 = "int4"
    MXFP4 = "mxfp4"
    AWQ_INT4 = "awq_int4"
    AWQ = "awq_int4"  # Backwards-compatible enum alias

    @classmethod
    def _missing_(cls, value: object) -> QuantFormat | None:
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm == "awq":
                return cls.AWQ_INT4
            if norm == "fp8_e4m3":
                return cls.FP8
            for member in cls:
                if member.value == norm:
                    return member
        return None


def _coerce_quant_format(value: Any) -> Any:
    """Accept canonical QuantFormat values plus legacy lowercase aliases (`awq`, `fp8_e4m3`)."""
    if isinstance(value, QuantFormat):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm == "awq":
            return QuantFormat.AWQ_INT4
        if norm == "fp8_e4m3":
            return QuantFormat.FP8
        return norm
    return value


WeightDType = QuantFormat


class EngramPlacement(StrEnum):
    HBM_FULL = "hbm_full"
    HYBRID_HBM_CACHE = "hybrid_hbm_cache"
    HOST_OFFLOAD = "host_offload"


class IsolationMode(StrEnum):
    HARD = "hard"
    SOFT = "soft"


class VmStatus(StrEnum):
    """Deterministic feasibility and performance tier for a planned AI VM / island."""

    OPTIMAL = "OPTIMAL"
    FEASIBLE = "FEASIBLE"
    TIGHT = "TIGHT"
    DEGRADED_COMPUTE = "DEGRADED_COMPUTE"
    INCOMPATIBLE = "INCOMPATIBLE"
    OOM = "OOM"


IslandStatus = VmStatus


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
    dtype: QuantFormat = QuantFormat.FP8
    placement: EngramPlacement = EngramPlacement.HBM_FULL
    hbm_cache_gib: float = Field(default=0.0, ge=0.0)
    shard_mode: Literal["column", "row"] = "column"
    ngram_orders: tuple[int, ...] = (2, 3, 4)
    included_in_checkpoint_override: bool = False

    @field_validator("dtype", mode="before")
    @classmethod
    def normalize_dtype(cls, value: Any) -> Any:
        return _coerce_quant_format(value)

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
    weight_dtype: QuantFormat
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
    num_key_value_heads: PositiveInt | None = None
    head_dim: PositiveInt | None = None
    num_experts: PositiveInt | None = None
    top_k: PositiveInt | None = None

    @field_validator("weight_dtype", mode="before")
    @classmethod
    def normalize_weight_dtype(cls, value: Any) -> Any:
        return _coerce_quant_format(value)

    @model_validator(mode="after")
    def sync_explicit_fp8_format(self) -> ModelWorkloadSpec:
        """Keep fp8_format aligned when weight_dtype explicitly names fp8_fnuz or fp8_ocp."""
        if self.weight_dtype == QuantFormat.FP8_FNUZ and self.fp8_format != Fp8Format.FNUZ_E4M3:
            object.__setattr__(self, "fp8_format", Fp8Format.FNUZ_E4M3)
        elif self.weight_dtype == QuantFormat.FP8_OCP and self.fp8_format != Fp8Format.OCP_E4M3:
            object.__setattr__(self, "fp8_format", Fp8Format.OCP_E4M3)
        return self


class AiVmSpec(StrictModel):
    """One isolated GPU island or partitioned AI VM inside an AMD Instinct node/card."""

    vm_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    name: str
    role: str = "llm"
    gpu_indices: tuple[int, ...] = Field(min_length=1, max_length=64)
    numa_node: int = Field(default=0, ge=0, le=7)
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

    @property
    def island_id(self) -> str:
        """Backwards-compatible alias for `vm_id`."""
        return self.vm_id

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_island_aliases(cls, data: Any) -> Any:
        """Accept `island_id` as an alias for `vm_id` and `slice_indices` for `gpu_indices`."""
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "island_id" in normalized:
            island_id_val = normalized.pop("island_id")
            if "vm_id" not in normalized:
                normalized["vm_id"] = island_id_val
        if "slice_indices" in normalized:
            slice_val = normalized.pop("slice_indices")
            if "gpu_indices" not in normalized:
                normalized["gpu_indices"] = slice_val
        return normalized

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        if update is not None:
            patched = dict(update)
            if "island_id" in patched:
                val = patched.pop("island_id")
                patched.setdefault("vm_id", val)
            if "slice_indices" in patched:
                val = patched.pop("slice_indices")
                patched.setdefault("gpu_indices", val)
            return super().model_copy(update=patched, deep=deep)
        return super().model_copy(update=None, deep=deep)


AIVMSpec = AiVmSpec
IslandSpec = AiVmSpec


class HypervisorStackConfig(StrictModel):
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
    vms: tuple[AiVmSpec, ...] = Field(min_length=1, max_length=64)

    @property
    def islands(self) -> tuple[AiVmSpec, ...]:
        """Backwards-compatible alias for `vms` in Dual-750B island terminology."""
        return self.vms

    @property
    def max_logical_devices(self) -> int:
        """Total logical GPU devices exposed across the node/card under the active partition."""
        return self.physical_gpus * self.partition.compute_partitions

    @model_validator(mode="before")
    @classmethod
    def accept_islands_alias(cls, data: Any) -> Any:
        """Allow top-level `islands:` in Dual-750B YAML/dict configs as an alias for `vms:`."""
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "islands" in normalized:
            # Explicit `islands` overrides inherited `vms` (supports `{**cfg.model_dump(), "islands": ...}`).
            normalized["vms"] = normalized.pop("islands")
        return normalized

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        if update is not None and "islands" in update:
            patched = dict(update)
            islands_val = patched.pop("islands")
            if "vms" not in patched:
                patched["vms"] = islands_val
            return super().model_copy(update=patched, deep=deep)
        return super().model_copy(update=update, deep=deep)

    @model_validator(mode="after")
    def validate_cluster_invariants(self) -> HypervisorStackConfig:
        seen_devices: set[int] = set()
        seen_ids: set[str] = set()
        seen_ports: set[int] = set()
        max_devices = self.max_logical_devices
        total_assigned = 0

        for vm in self.vms:
            if vm.vm_id in seen_ids:
                raise ValueError(f"Duplicate vm_id / island_id: {vm.vm_id}")
            seen_ids.add(vm.vm_id)

            for port in (vm.http_port, vm.master_port):
                if port in seen_ports:
                    raise ValueError(f"Port collision detected across VMs/islands: {port}")
                seen_ports.add(port)

            total_assigned += len(vm.gpu_indices)
            for dev in vm.gpu_indices:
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

            if vm.tp_size > len(vm.gpu_indices):
                raise ValueError(
                    f"VM/Island {vm.vm_id}: tp_size ({vm.tp_size}) exceeds assigned logical "
                    f"devices ({len(vm.gpu_indices)}) in {self.partition.compute_mode.value} mode"
                )

            if vm.ep_size > len(vm.gpu_indices):
                raise ValueError(
                    f"VM/Island {vm.vm_id}: ep_size ({vm.ep_size}) exceeds assigned logical "
                    f"devices ({len(vm.gpu_indices)}) in {self.partition.compute_mode.value} mode"
                )

            if vm.tp_size < len(vm.gpu_indices) and not vm.enable_dp_attention:
                raise ValueError(
                    f"VM/Island {vm.vm_id}: tp_size ({vm.tp_size}) is less than assigned logical "
                    f"devices ({len(vm.gpu_indices)}) while enable_dp_attention=False, leaving "
                    f"{len(vm.gpu_indices) - vm.tp_size} device(s) idle; set tp_size=={len(vm.gpu_indices)} "
                    "or enable_dp_attention=True"
                )

        if total_assigned > max_devices:
            raise ValueError(
                f"Total allocated logical slices ({total_assigned}) exceed node capacity "
                f"({max_devices}) for {self.physical_gpus}x {self.sku.value} in "
                f"{self.partition.compute_mode.value} mode"
            )

        return self


Dual750BStackConfig = HypervisorStackConfig


class Diagnostic(StrictModel):
    """Structured planner/auditor diagnostic with actionable remediation."""

    code: str
    severity: Severity
    vm_id: str | None = None
    message: str
    remediation: str | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def island_id(self) -> str | None:
        """Backwards-compatible alias for `vm_id`."""
        return self.vm_id

    @model_validator(mode="before")
    @classmethod
    def accept_island_id_alias(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "island_id" in normalized:
            val = normalized.pop("island_id")
            if "vm_id" not in normalized:
                normalized["vm_id"] = val
        return normalized


class VmPlanResult(StrictModel):
    """Deterministic HBM, KV, topology, and launch plan for a single AI VM or island."""

    vm_id: str
    name: str
    role: str = "llm"
    weight_dtype: QuantFormat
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
    status: VmStatus
    env_vars: dict[str, str]
    launch_command: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]

    @field_validator("weight_dtype", mode="before")
    @classmethod
    def normalize_weight_dtype(cls, value: Any) -> Any:
        return _coerce_quant_format(value)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def island_id(self) -> str:
        """Backwards-compatible alias for `vm_id`."""
        return self.vm_id

    @model_validator(mode="before")
    @classmethod
    def accept_island_id_alias(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "island_id" in normalized:
            val = normalized.pop("island_id")
            if "vm_id" not in normalized:
                normalized["vm_id"] = val
        return normalized


IslandPlanResult = VmPlanResult


class PlanResult(StrictModel):
    """Complete deterministic plan for an AMD Instinct hypervisor node or single partitioned card."""

    schema_version: str = PLAN_SCHEMA_VERSION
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
    vms: tuple[VmPlanResult, ...]
    feasible: bool
    has_degraded_compute: bool
    diagnostics: tuple[Diagnostic, ...]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def islands(self) -> tuple[VmPlanResult, ...]:
        """Backwards-compatible alias for `vms` in JSON and Python APIs."""
        return self.vms

    @model_validator(mode="before")
    @classmethod
    def accept_islands_alias(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "islands" in normalized:
            islands_val = normalized.pop("islands")
            if "vms" not in normalized:
                normalized["vms"] = islands_val
        return normalized
