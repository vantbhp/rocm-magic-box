# SPDX-License-Identifier: Apache-2.0
"""Strict Pydantic v2 contracts for Dual-750B XCD Topology Planner & Emitter."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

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
    MXFP8 = "mxfp8"
    INT4 = "int4"
    MXFP4 = "mxfp4"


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


class IslandSpec(StrictModel):
    """One isolated GPU island inside an 8-GPU AMD Instinct node."""

    island_id: Literal["island_a", "island_b"]
    name: str
    gpu_indices: tuple[int, ...] = Field(min_length=1, max_length=8)
    numa_node: int = Field(ge=0, le=1)
    http_port: int = Field(ge=1024, le=65535)
    master_port: int = Field(ge=1024, le=65535)
    tp_size: PositiveInt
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
    workload: ModelWorkloadSpec


class Dual750BStackConfig(StrictModel):
    """Top-level Dual-750B single-node stack configuration."""

    stack_name: str
    sku: AcceleratorSKU
    partition: PartitionSpec = Field(default_factory=PartitionSpec)
    isolation_mode: IsolationMode = IsolationMode.HARD
    rocm_image: str | None = None
    aiter_jit_root: str = "/var/cache/aiter"
    rccl_msccl_enable: bool = False
    use_aiter_custom_ar: bool = True
    hsa_no_scratch_reclaim: bool = True
    gpu_max_hw_queues: PositiveInt = 2
    islands: tuple[IslandSpec, ...] = Field(min_length=1, max_length=2)

    @model_validator(mode="after")
    def validate_cluster_invariants(self) -> Dual750BStackConfig:
        seen_gpus: set[int] = set()
        seen_ids: set[str] = set()
        seen_ports: set[int] = set()

        for isl in self.islands:
            if isl.island_id in seen_ids:
                raise ValueError(f"Duplicate island_id: {isl.island_id}")
            seen_ids.add(isl.island_id)

            for port in (isl.http_port, isl.master_port):
                if port in seen_ports:
                    raise ValueError(f"Port collision detected across islands: {port}")
                seen_ports.add(port)

            for gpu in isl.gpu_indices:
                if not (0 <= gpu < 8):
                    raise ValueError(f"GPU index {gpu} out of valid 8-GPU OAM range 0..7")
                if gpu in seen_gpus:
                    raise ValueError(
                        f"Overlapping GPU index {gpu} violates strict island XGMI isolation"
                    )
                seen_gpus.add(gpu)

            if (
                self.partition.compute_mode == ComputePartitionMode.SPX
                and isl.tp_size > len(isl.gpu_indices)
            ):
                raise ValueError(
                    f"Island {isl.island_id}: tp_size ({isl.tp_size}) exceeds assigned GPUs "
                    f"({len(isl.gpu_indices)}) in SPX mode"
                )

        return self


class Diagnostic(StrictModel):
    """Structured planner/auditor diagnostic with actionable remediation."""

    code: str
    severity: Severity
    island_id: str | None = None
    message: str
    remediation: str | None = None


class IslandPlanResult(StrictModel):
    """Deterministic HBM, KV, topology, and launch plan for a single island."""

    island_id: str
    name: str
    gpu_indices: tuple[int, ...]
    numa_node: int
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
    """Complete deterministic plan for a Dual-750B 8-GPU AMD Instinct node."""

    stack_name: str
    sku: AcceleratorSKU
    gfx_arch: GfxArch
    rocm_image: str
    isolation_mode: IsolationMode
    partition: PartitionSpec
    recommended_partition: PartitionSpec
    amd_smi_commands: tuple[str, ...]
    islands: tuple[IslandPlanResult, ...]
    feasible: bool
    has_degraded_compute: bool
    diagnostics: tuple[Diagnostic, ...]
