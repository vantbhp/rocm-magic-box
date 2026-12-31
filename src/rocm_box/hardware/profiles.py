# SPDX-License-Identifier: Apache-2.0
"""Verified hardware profiles for AMD Instinct MI300X/MI325X/MI350X/MI355X and reference nodes.

All HBM capacities are recorded in binary GiB (matching `amd-smi` / `hipMemGetInfo`).
Interconnect and HBM bandwidth values follow official published datasheets.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, PositiveFloat, PositiveInt

from rocm_box.planner.schema import (
    AcceleratorSKU,
    ComputePartitionMode,
    Fp8Format,
    GfxArch,
    MemoryPartitionMode,
)


class HardwareProfile(BaseModel):
    """Frozen architectural specification for an 8-GPU AMD Instinct OAM/UBB node."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sku: AcceleratorSKU
    gfx_arch: GfxArch
    cdna_gen: str
    hbm_gib_per_gpu: PositiveFloat
    hbm_bw_tbps_per_gpu: PositiveFloat
    compute_units: PositiveInt
    xcd_count: PositiveInt = 8
    base_die_count: PositiveInt
    gpus_per_node: PositiveInt = 8
    xgmi_links_per_gpu: PositiveInt = 7
    xgmi_bidir_gbps_per_link: PositiveFloat
    pcie_unidir_gbps_per_gpu: PositiveFloat = 64.0
    wavefront_size: PositiveInt = 64
    unified_vec_regs_per_simd: PositiveInt = 512
    max_vgprs_per_lane: PositiveInt = 256
    max_agprs_per_lane: PositiveInt = 256
    max_sgprs_per_wave: PositiveInt = 104
    sgprs_per_simd: PositiveInt = 800
    lds_bytes_per_cu: PositiveInt
    lds_alloc_granule_bytes: PositiveInt
    native_fp8: bool = True
    native_fp8_format: Fp8Format
    native_mxfp4: bool
    supported_compute_modes: tuple[ComputePartitionMode, ...]
    supported_memory_modes: tuple[MemoryPartitionMode, ...]
    tbp_watts: PositiveInt
    default_sglang_image: str

    @property
    def island_hbm_gib(self) -> float:
        """Total HBM capacity (binary GiB) across a 4-GPU isolated island."""
        return self.hbm_gib_per_gpu * 4.0

    @property
    def node_hbm_gib(self) -> float:
        """Total HBM capacity (binary GiB) across the full 8-GPU node."""
        return self.hbm_gib_per_gpu * float(self.gpus_per_node)

    @property
    def intra_island_xgmi_bidir_gbps(self) -> float:
        """Direct 1-hop xGMI bidirectional bandwidth per GPU inside a 4-GPU K4 sub-mesh."""
        return 3.0 * self.xgmi_bidir_gbps_per_link

    def logical_devices_per_gpu(self, compute_mode: ComputePartitionMode) -> int:
        """Number of logical GPU devices exposed per physical card under compute_mode."""
        return {"SPX": 1, "DPX": 2, "QPX": 4, "CPX": 8}[compute_mode.value]

    def xcds_per_slice(self, compute_mode: ComputePartitionMode) -> int:
        """Number of physical XCDs per logical slice (8 XCDs/GPU across MI300X/MI325X/MI355X)."""
        return self.xcd_count // self.logical_devices_per_gpu(compute_mode)

    def slice_hbm_gib(self, compute_mode: ComputePartitionMode) -> float:
        """HBM capacity (binary GiB) allocated to each logical GPU slice under compute_mode."""
        return self.hbm_gib_per_gpu / float(self.logical_devices_per_gpu(compute_mode))

    def total_logical_devices(
        self,
        physical_gpus: int,
        compute_mode: ComputePartitionMode,
    ) -> int:
        """Total logical GPU slices across `physical_gpus` cards under `compute_mode`."""
        return physical_gpus * self.logical_devices_per_gpu(compute_mode)


class ReferenceBaseline(BaseModel):
    """Published datasheet capacity baseline for non-AMD reference accelerators."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    hbm_gib_per_gpu: PositiveFloat
    gpus_per_node: PositiveInt = 8
    native_mxfp4: bool
    hbm_bw_tbps_per_gpu: PositiveFloat

    @property
    def island_hbm_gib(self) -> float:
        return self.hbm_gib_per_gpu * 4.0


HARDWARE_PROFILES: dict[AcceleratorSKU, HardwareProfile] = {
    AcceleratorSKU.MI300X: HardwareProfile(
        sku=AcceleratorSKU.MI300X,
        gfx_arch=GfxArch.GFX942,
        cdna_gen="CDNA3",
        hbm_gib_per_gpu=192.0,
        hbm_bw_tbps_per_gpu=5.3,
        compute_units=304,
        xcd_count=8,
        base_die_count=4,
        xgmi_bidir_gbps_per_link=128.0,
        lds_bytes_per_cu=65536,
        lds_alloc_granule_bytes=512,
        native_fp8=True,
        native_fp8_format=Fp8Format.FNUZ_E4M3,
        native_mxfp4=False,
        supported_compute_modes=(
            ComputePartitionMode.SPX,
            ComputePartitionMode.DPX,
            ComputePartitionMode.QPX,
            ComputePartitionMode.CPX,
        ),
        supported_memory_modes=(
            MemoryPartitionMode.NPS1,
            MemoryPartitionMode.NPS4,
        ),
        tbp_watts=750,
        default_sglang_image="lmsysorg/sglang-rocm:v1.0.1-rocm720-mi30x",
    ),
    AcceleratorSKU.MI325X: HardwareProfile(
        sku=AcceleratorSKU.MI325X,
        gfx_arch=GfxArch.GFX942,
        cdna_gen="CDNA3",
        hbm_gib_per_gpu=256.0,
        hbm_bw_tbps_per_gpu=6.0,
        compute_units=304,
        xcd_count=8,
        base_die_count=4,
        xgmi_bidir_gbps_per_link=128.0,
        lds_bytes_per_cu=65536,
        lds_alloc_granule_bytes=512,
        native_fp8=True,
        native_fp8_format=Fp8Format.FNUZ_E4M3,
        native_mxfp4=False,
        supported_compute_modes=(
            ComputePartitionMode.SPX,
            ComputePartitionMode.DPX,
            ComputePartitionMode.QPX,
            ComputePartitionMode.CPX,
        ),
        supported_memory_modes=(
            MemoryPartitionMode.NPS1,
            MemoryPartitionMode.NPS4,
        ),
        tbp_watts=1000,
        default_sglang_image="lmsysorg/sglang-rocm:v1.0.1-rocm720-mi30x",
    ),
    AcceleratorSKU.MI350X: HardwareProfile(
        sku=AcceleratorSKU.MI350X,
        gfx_arch=GfxArch.GFX950,
        cdna_gen="CDNA4",
        hbm_gib_per_gpu=288.0,
        hbm_bw_tbps_per_gpu=8.0,
        compute_units=256,
        xcd_count=8,
        base_die_count=2,
        xgmi_bidir_gbps_per_link=153.6,
        lds_bytes_per_cu=163840,
        lds_alloc_granule_bytes=1280,
        native_fp8=True,
        native_fp8_format=Fp8Format.OCP_E4M3,
        native_mxfp4=True,
        supported_compute_modes=(
            ComputePartitionMode.SPX,
            ComputePartitionMode.DPX,
            ComputePartitionMode.QPX,
            ComputePartitionMode.CPX,
        ),
        supported_memory_modes=(
            MemoryPartitionMode.NPS1,
            MemoryPartitionMode.NPS2,
            MemoryPartitionMode.NPS4,
        ),
        tbp_watts=1000,
        default_sglang_image="lmsysorg/sglang-rocm:v1.0.1-rocm724-mi35x",
    ),
    AcceleratorSKU.MI355X: HardwareProfile(
        sku=AcceleratorSKU.MI355X,
        gfx_arch=GfxArch.GFX950,
        cdna_gen="CDNA4",
        hbm_gib_per_gpu=288.0,
        hbm_bw_tbps_per_gpu=8.0,
        compute_units=256,
        xcd_count=8,
        base_die_count=2,
        xgmi_bidir_gbps_per_link=153.6,
        lds_bytes_per_cu=163840,
        lds_alloc_granule_bytes=1280,
        native_fp8=True,
        native_fp8_format=Fp8Format.OCP_E4M3,
        native_mxfp4=True,
        supported_compute_modes=(
            ComputePartitionMode.SPX,
            ComputePartitionMode.DPX,
            ComputePartitionMode.QPX,
            ComputePartitionMode.CPX,
        ),
        supported_memory_modes=(
            MemoryPartitionMode.NPS1,
            MemoryPartitionMode.NPS2,
            MemoryPartitionMode.NPS4,
        ),
        tbp_watts=1400,
        default_sglang_image="lmsysorg/sglang-rocm:v1.0.1-rocm724-mi35x",
    ),
}

REFERENCE_BASELINES: dict[str, ReferenceBaseline] = {
    "H200": ReferenceBaseline(
        name="NVIDIA HGX H200 (8x)",
        hbm_gib_per_gpu=141.0,
        native_mxfp4=False,
        hbm_bw_tbps_per_gpu=4.8,
    ),
    "B200": ReferenceBaseline(
        name="NVIDIA HGX B200 (8x)",
        hbm_gib_per_gpu=180.0,
        native_mxfp4=True,
        hbm_bw_tbps_per_gpu=8.0,
    ),
}


def get_hardware_profile(sku: AcceleratorSKU | str) -> HardwareProfile:
    """Return the verified HardwareProfile for an AMD Instinct SKU."""
    key = sku if isinstance(sku, AcceleratorSKU) else AcceleratorSKU(sku.upper())
    return HARDWARE_PROFILES[key]
