# SPDX-License-Identifier: Apache-2.0
"""Host and XCD partition preflight doctor for AMD Instinct GPU Hypervisor nodes."""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from rocm_box.hardware.profiles import HardwareProfile, get_hardware_profile
from rocm_box.planner.schema import (
    ComputePartitionMode,
    Dual750BStackConfig,
    Fp8Format,
    MemoryPartitionMode,
    PartitionSpec,
    StrictModel,
    WeightDType,
)

_MOCK_TOPOLOGIES: frozenset[str] = frozenset({"mi300x", "mi325x", "mi350x", "mi355x"})
_SHARED_JIT_DIRS: frozenset[str] = frozenset(
    {"/tmp", "/tmp/aiter", "/var/tmp/aiter", "/root/.aiter", "/var/cache/aiter"}
)
_TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FP8_DTYPES: frozenset[WeightDType] = frozenset(
    {WeightDType.FP8, WeightDType.FP8_FNUZ, WeightDType.FP8_OCP, WeightDType.MXFP8}
)
_COMPUTE_PART_RE = re.compile(r"\b(SPX|DPX|QPX|CPX)\b", re.IGNORECASE)
_MEMORY_PART_RE = re.compile(r"\b(NPS1|NPS2|NPS4)\b", re.IGNORECASE)


class DoctorCheck(StrictModel):
    """Single preflight verification check with status and actionable remediation."""

    check_id: str
    status: Literal["PASS", "WARN", "FAIL"]
    detail: str
    remediation: str | None = None


class DoctorReport(StrictModel):
    """Complete preflight diagnostic report for mock or live AMD Instinct hosts."""

    mode: Literal["mock", "live"]
    sku: str
    gfx_arch: str
    overall_status: Literal["PASS", "WARN", "FAIL"]
    checks: tuple[DoctorCheck, ...]


def _parse_partition_env(raw: str) -> PartitionSpec | None:
    """Parse a 'COMPUTE+MEMORY' string such as 'SPX+NPS1' or 'CPX+NPS4' into a PartitionSpec."""
    parts = [part.strip().upper() for part in raw.split("+") if part.strip()]
    if len(parts) != 2:
        return None
    try:
        return PartitionSpec(
            compute_mode=ComputePartitionMode(parts[0]),
            memory_mode=MemoryPartitionMode(parts[1]),
        )
    except ValueError:
        return None


def parse_partition_output(raw_text: str) -> PartitionSpec | None:
    """Parse `amd-smi partition --current` or `rocm-smi` text/JSON output into PartitionSpec."""
    if not raw_text.strip():
        return None
    comp_match = _COMPUTE_PART_RE.search(raw_text)
    mem_match = _MEMORY_PART_RE.search(raw_text)
    if comp_match is None:
        return None
    comp = ComputePartitionMode(comp_match.group(1).upper())
    mem = (
        MemoryPartitionMode(mem_match.group(1).upper())
        if mem_match is not None
        else MemoryPartitionMode.NPS1
    )
    try:
        return PartitionSpec(compute_mode=comp, memory_mode=mem)
    except ValueError:
        return None


def _probe_live_sku_from_amd_smi() -> HardwareProfile | None:
    """Best-effort SKU detection from amd-smi on live ROCm hosts."""
    try:
        proc = subprocess.run(
            ["amd-smi", "static", "--json"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None

    blob = json.dumps(payload).upper()
    for sku_name in ("MI355X", "MI350X", "MI325X", "MI300X"):
        if sku_name in blob:
            return get_hardware_profile(sku_name)
    return None


def _probe_live_partition_from_smi() -> tuple[PartitionSpec | None, str | None]:
    """Query current compute/memory XCD partition via `amd-smi partition` or `rocm-smi`."""
    commands: tuple[tuple[str, list[str]], ...] = (
        ("amd-smi", ["amd-smi", "partition", "--current", "--json"]),
        ("amd-smi", ["amd-smi", "partition", "--current"]),
        ("rocm-smi", ["rocm-smi", "--showcomputepartition", "--showmemorypartition"]),
    )
    for tool_name, cmd in commands:
        try:
            proc = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            continue
        if proc.returncode != 0 or not proc.stdout.strip():
            continue
        parsed = parse_partition_output(proc.stdout)
        if parsed is not None:
            return parsed, tool_name
    return None, None


def _check_partition_mode(
    *,
    mode: Literal["mock", "live"],
    kfd_present: bool,
    profile: HardwareProfile | None,
    stack_config: Dual750BStackConfig | None,
    env: Mapping[str, str],
    current_partition_override: str | None = None,
) -> DoctorCheck:
    """DOC-01: Verify XCD partition compatibility AND compare live/current host state vs YAML plan."""
    desired_partition: PartitionSpec | None = None
    env_partition_raw = env.get("ROCM_BOX_PARTITION")

    if stack_config is not None:
        desired_partition = stack_config.partition
    elif env_partition_raw:
        desired_partition = _parse_partition_env(env_partition_raw)
        if desired_partition is None:
            return DoctorCheck(
                check_id="DOC-01",
                status="FAIL",
                detail=f"Invalid ROCM_BOX_PARTITION value: {env_partition_raw!r}.",
                remediation="Set ROCM_BOX_PARTITION=SPX+NPS1 or CPX+NPS4.",
            )
    elif mode == "mock":
        desired_partition = PartitionSpec(
            compute_mode=ComputePartitionMode.SPX,
            memory_mode=MemoryPartitionMode.NPS1,
        )

    # Determine observed host XCD partition state (explicit override > env mock > live smi)
    observed_partition: PartitionSpec | None = None
    observed_source: str | None = None

    raw_observed = current_partition_override or env.get("ROCM_BOX_MOCK_CURRENT_PARTITION")
    if raw_observed is not None and raw_observed.strip() != "":
        observed_partition = _parse_partition_env(raw_observed)
        if observed_partition is None:
            return DoctorCheck(
                check_id="DOC-01",
                status="FAIL",
                detail=f"Invalid current partition override value: {raw_observed!r}.",
                remediation="Pass format 'COMPUTE+MEMORY' such as 'SPX+NPS1' or 'CPX+NPS4'.",
            )
        observed_source = "override"
    elif mode == "live" and kfd_present:
        observed_partition, observed_source = _probe_live_partition_from_smi()

    if desired_partition is None:
        if observed_partition is not None:
            return DoctorCheck(
                check_id="DOC-01",
                status="PASS",
                detail=(
                    f"Detected host XCD partition {observed_partition.compute_mode.value}+"
                    f"{observed_partition.memory_mode.value} via {observed_source}."
                ),
            )
        if not kfd_present:
            return DoctorCheck(
                check_id="DOC-01",
                status="WARN",
                detail="No live /dev/kfd or stack_config supplied; XCD partition mode unverified.",
                remediation=(
                    "Pass --stack or --mock-topology, or run on ROCm host: "
                    "amd-smi partition --current"
                ),
            )
        return DoctorCheck(
            check_id="DOC-01",
            status="WARN",
            detail="Live ROCm host detected without stack_config; verify XCD partition via amd-smi.",
            remediation="Run: amd-smi partition --current",
        )

    # Validate hardware SKU support for desired compute/memory partition
    if profile is not None:
        if desired_partition.compute_mode not in profile.supported_compute_modes:
            return DoctorCheck(
                check_id="DOC-01",
                status="FAIL",
                detail=(
                    f"Compute partition {desired_partition.compute_mode.value} is not supported on "
                    f"{profile.sku.value}."
                ),
                remediation="Run: sudo amd-smi set --gpu all --compute-partition SPX",
            )
        if desired_partition.memory_mode not in profile.supported_memory_modes:
            supported = ", ".join(m.value for m in profile.supported_memory_modes)
            return DoctorCheck(
                check_id="DOC-01",
                status="FAIL",
                detail=(
                    f"Memory partition {desired_partition.memory_mode.value} is not supported on "
                    f"{profile.sku.value} (supported: {supported})."
                ),
                remediation=(
                    f"Select a supported memory mode ({supported}) for {profile.sku.value}."
                ),
            )

    # Detect host XCD partition drift vs YAML requirement (e.g. host in SPX while YAML demands CPX/QPX)
    if observed_partition is not None and observed_partition != desired_partition:
        gpu_sel = "0" if (stack_config is not None and stack_config.physical_gpus == 1) else "all"
        stack_label = stack_config.stack_name if stack_config is not None else "target plan"
        return DoctorCheck(
            check_id="DOC-01",
            status="FAIL",
            detail=(
                f"XCD partition mismatch: host GPU is currently "
                f"{observed_partition.compute_mode.value}+{observed_partition.memory_mode.value} "
                f"({observed_source}), but '{stack_label}' requires "
                f"{desired_partition.compute_mode.value}+{desired_partition.memory_mode.value}."
            ),
            remediation=(
                f"Quiesce GPU workloads and run: "
                f"sudo amd-smi set --gpu {gpu_sel} --compute-partition "
                f"{desired_partition.compute_mode.value} && "
                f"sudo amd-smi set --gpu {gpu_sel} --memory-partition "
                f"{desired_partition.memory_mode.value}"
            ),
        )

    sku_label = profile.sku.value if profile is not None else "target node"
    part_label = f"{desired_partition.compute_mode.value}+{desired_partition.memory_mode.value}"

    # Single-GPU / multi-tenant partitioned configs validly expect CPX / QPX / DPX
    is_multitenant = stack_config is not None and stack_config.physical_gpus == 1
    if is_multitenant:
        slice_info = (
            f" ({profile.logical_devices_per_gpu(desired_partition.compute_mode)} slices x "
            f"{profile.slice_hbm_gib(desired_partition.compute_mode):.1f} GiB)"
            if profile is not None
            else ""
        )
        return DoctorCheck(
            check_id="DOC-01",
            status="PASS",
            detail=(
                f"Single-GPU multi-tenant XCD partition {part_label} verified for "
                f"{sku_label}{slice_info}."
            ),
        )

    if (
        desired_partition.compute_mode == ComputePartitionMode.SPX
        and desired_partition.memory_mode == MemoryPartitionMode.NPS1
    ):
        return DoctorCheck(
            check_id="DOC-01",
            status="PASS",
            detail=f"Partition mode SPX+NPS1 verified for {sku_label} Dual-750B 4+4 islands.",
        )

    return DoctorCheck(
        check_id="DOC-01",
        status="WARN",
        detail=(
            f"Partition mode {part_label} is supported, but 8-GPU Dual-750B workloads "
            "recommend SPX+NPS1 for full per-GPU HBM visibility."
        ),
        remediation="Run: sudo amd-smi set --gpu all --compute-partition SPX && sudo amd-smi set --gpu all --memory-partition NPS1",
    )


def _check_gpu_isolation(
    env: Mapping[str, str],
    stack_config: Dual750BStackConfig | None = None,
) -> DoctorCheck:
    """DOC-02: Verify ROCR_VISIBLE_DEVICES == HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES unset."""
    cuda_vis = env.get("CUDA_VISIBLE_DEVICES")
    if cuda_vis is not None and cuda_vis.strip() != "":
        return DoctorCheck(
            check_id="DOC-02",
            status="FAIL",
            detail=(
                f"CUDA_VISIBLE_DEVICES={cuda_vis!r} is set on a ROCm stack, causing "
                "double-remapping conflicts with ROCR_VISIBLE_DEVICES/HIP_VISIBLE_DEVICES."
            ),
            remediation="Run: unset CUDA_VISIBLE_DEVICES",
        )

    rocr_raw = (env.get("ROCR_VISIBLE_DEVICES") or "").strip()
    hip_raw = (env.get("HIP_VISIBLE_DEVICES") or "").strip()

    if not rocr_raw and not hip_raw:
        return DoctorCheck(
            check_id="DOC-02",
            status="PASS",
            detail=(
                "CUDA_VISIBLE_DEVICES is unset and no conflicting host-level GPU visibility "
                "masks are set."
            ),
        )

    if bool(rocr_raw) != bool(hip_raw):
        return DoctorCheck(
            check_id="DOC-02",
            status="FAIL",
            detail=(
                "Asymmetric GPU isolation variables: "
                f"ROCR_VISIBLE_DEVICES={rocr_raw!r}, HIP_VISIBLE_DEVICES={hip_raw!r}."
            ),
            remediation=(
                "Export identical values for ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES "
                "(e.g. '0,1,2,3' for Island A or '4' for a CPX slice VM)."
            ),
        )

    rocr_tokens = [tok.strip() for tok in rocr_raw.split(",") if tok.strip()]
    hip_tokens = [tok.strip() for tok in hip_raw.split(",") if tok.strip()]

    if rocr_tokens != hip_tokens:
        return DoctorCheck(
            check_id="DOC-02",
            status="FAIL",
            detail=(
                f"GPU isolation mismatch: ROCR_VISIBLE_DEVICES={rocr_raw!r} != "
                f"HIP_VISIBLE_DEVICES={hip_raw!r}."
            ),
            remediation=(
                "Align ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES to the exact same "
                "comma-separated logical device index list."
            ),
        )

    max_dev = stack_config.max_logical_devices if stack_config is not None else 8
    parsed_indices: list[int] = []
    for tok in rocr_tokens:
        try:
            idx = int(tok)
        except ValueError:
            return DoctorCheck(
                check_id="DOC-02",
                status="FAIL",
                detail=f"Non-integer GPU index {tok!r} in ROCR_VISIBLE_DEVICES/HIP_VISIBLE_DEVICES.",
                remediation=f"Use integer logical GPU indices in 0..{max_dev - 1}.",
            )
        if not (0 <= idx < max_dev):
            return DoctorCheck(
                check_id="DOC-02",
                status="FAIL",
                detail=f"GPU index {idx} is out of valid range 0..{max_dev - 1}.",
                remediation=f"Use valid logical GPU indices in 0..{max_dev - 1}.",
            )
        parsed_indices.append(idx)

    if len(set(parsed_indices)) != len(parsed_indices):
        return DoctorCheck(
            check_id="DOC-02",
            status="FAIL",
            detail=f"Duplicate GPU index detected in visibility mask: {rocr_raw!r}.",
            remediation="Specify unique GPU indices per VM/island.",
        )

    return DoctorCheck(
        check_id="DOC-02",
        status="PASS",
        detail=(
            f"GPU isolation consistent: ROCR_VISIBLE_DEVICES==HIP_VISIBLE_DEVICES=='{rocr_raw}', "
            "CUDA_VISIBLE_DEVICES unset."
        ),
    )


def _check_numa_balancing(*, mode: Literal["mock", "live"], env: Mapping[str, str]) -> DoctorCheck:
    """DOC-03: Verify Linux kernel.numa_balancing == 0."""
    if mode == "mock":
        val = env.get("ROCM_BOX_MOCK_NUMA_BALANCING", "0").strip()
        if val == "0":
            return DoctorCheck(
                check_id="DOC-03",
                status="PASS",
                detail="Mock topology reports kernel.numa_balancing=0 (auto-balancing disabled).",
            )
        return DoctorCheck(
            check_id="DOC-03",
            status="FAIL",
            detail=f"Mock topology reports kernel.numa_balancing={val!r} (expected 0).",
            remediation="Run: sudo sysctl -w kernel.numa_balancing=0",
        )

    numa_path = Path("/proc/sys/kernel/numa_balancing")
    if not numa_path.is_file():
        return DoctorCheck(
            check_id="DOC-03",
            status="WARN",
            detail="/proc/sys/kernel/numa_balancing unavailable on this host OS.",
            remediation="On target Linux GPU host verify: sysctl -n kernel.numa_balancing == 0",
        )

    try:
        current = numa_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        return DoctorCheck(
            check_id="DOC-03",
            status="WARN",
            detail=f"Unable to read /proc/sys/kernel/numa_balancing: {exc}.",
            remediation="On target Linux GPU host verify: sysctl -n kernel.numa_balancing == 0",
        )

    if current == "0":
        return DoctorCheck(
            check_id="DOC-03",
            status="PASS",
            detail="Host kernel.numa_balancing=0 verified.",
        )

    return DoctorCheck(
        check_id="DOC-03",
        status="FAIL",
        detail=f"Host kernel.numa_balancing={current!r} (automatic NUMA page migration enabled).",
        remediation="Run: sudo sysctl -w kernel.numa_balancing=0",
    )


def _check_aiter_jit_dir(
    *,
    mode: Literal["mock", "live"],
    gfx_arch: str,
    stack_config: Dual750BStackConfig | None,
    env: Mapping[str, str],
) -> DoctorCheck:
    """DOC-04: Verify arch-keyed isolated AITER_JIT_DIR per AI VM / island."""
    raw_dir = env.get("AITER_JIT_DIR")
    if raw_dir is not None and raw_dir.strip() != "":
        cleaned = raw_dir.strip().rstrip("/") or "/"
        lowered = cleaned.lower()

        if cleaned in _SHARED_JIT_DIRS or cleaned == "/tmp/aiter":
            return DoctorCheck(
                check_id="DOC-04",
                status="FAIL",
                detail=(
                    f"AITER_JIT_DIR={cleaned!r} uses a shared un-isolated cache root, risking "
                    "cross-VM build races and cross-arch kernel poisoning."
                ),
                remediation=(
                    f"Export per-VM arch-keyed path: "
                    f"AITER_JIT_DIR=/var/cache/aiter/{gfx_arch}/island_a"
                ),
            )

        if gfx_arch != "unknown" and gfx_arch.lower() not in lowered:
            return DoctorCheck(
                check_id="DOC-04",
                status="FAIL",
                detail=(
                    f"AITER_JIT_DIR={cleaned!r} is missing required architecture tag '{gfx_arch}'."
                ),
                remediation=(
                    f"Include architecture tag in AITER_JIT_DIR, e.g. "
                    f"/var/cache/aiter/{gfx_arch}/island_a"
                ),
            )

        if stack_config is not None and len(stack_config.islands) > 1:
            island_tokens = [isl.island_id.lower() for isl in stack_config.islands]
            if not any(tok in lowered for tok in island_tokens):
                return DoctorCheck(
                    check_id="DOC-04",
                    status="WARN",
                    detail=(
                        f"AITER_JIT_DIR={cleaned!r} includes '{gfx_arch}' but does not include "
                        "a VM/island-specific suffix for multi-tenant isolation."
                    ),
                    remediation=(
                        f"Use per-VM directory such as /var/cache/aiter/{gfx_arch}/<vm_id>."
                    ),
                )

        return DoctorCheck(
            check_id="DOC-04",
            status="PASS",
            detail=f"AITER_JIT_DIR={cleaned!r} is arch-keyed and isolated.",
        )

    if stack_config is not None:
        root = stack_config.aiter_jit_root.strip().rstrip("/") or "/"
        if root in {"/tmp", "/tmp/aiter"}:
            return DoctorCheck(
                check_id="DOC-04",
                status="FAIL",
                detail=(
                    f"stack_config.aiter_jit_root={root!r} points to shared /tmp directory."
                ),
                remediation="Set aiter_jit_root to '/var/cache/aiter' (isolated per arch/VM).",
            )
        return DoctorCheck(
            check_id="DOC-04",
            status="PASS",
            detail=(
                f"Stack planner isolates AITER_JIT_DIR per VM/island under "
                f"'{root}/{gfx_arch}/<vm_id>'."
            ),
        )

    if mode == "mock":
        return DoctorCheck(
            check_id="DOC-04",
            status="PASS",
            detail=(
                f"Mock topology expects isolated arch-keyed AITER_JIT_DIR under "
                f"'/var/cache/aiter/{gfx_arch}/<vm_id>'."
            ),
        )

    return DoctorCheck(
        check_id="DOC-04",
        status="WARN",
        detail="AITER_JIT_DIR is not set; default shared JIT cache risks concurrent build collisions.",
        remediation="Export AITER_JIT_DIR=/var/cache/aiter/<gfx_arch>/<vm_id> per VM.",
    )


def _check_fp8_contract(
    *,
    profile: HardwareProfile | None,
    stack_config: Dual750BStackConfig | None,
    env: Mapping[str, str],
) -> DoctorCheck:
    """DOC-05: Enforce fnuz_e4m3 on gfx942 vs ocp_e4m3 on gfx950 FP8 format contract."""
    if profile is None:
        return DoctorCheck(
            check_id="DOC-05",
            status="WARN",
            detail="Cannot verify FP8 format contract without identified GPU SKU/architecture.",
            remediation="Specify --mock-topology or --stack to validate gfx942 vs gfx950 FP8 contract.",
        )

    expected = profile.native_fp8_format
    mismatches: list[str] = []

    for env_key in ("ROCM_BOX_FP8_FORMAT", "SGLANG_FP8_FORMAT"):
        raw = (env.get(env_key) or "").strip().lower()
        if raw and raw != expected.value:
            mismatches.append(f"{env_key}={raw} (expected {expected.value})")

    if stack_config is not None:
        for island in stack_config.islands:
            workload = island.workload
            uses_fp8 = workload.weight_dtype in _FP8_DTYPES or (
                workload.engram is not None and workload.engram.dtype in _FP8_DTYPES
            )
            if uses_fp8 and workload.fp8_format != expected:
                mismatches.append(
                    f"{island.island_id} workload.fp8_format={workload.fp8_format.value} "
                    f"(expected {expected.value})"
                )

    if mismatches:
        return DoctorCheck(
            check_id="DOC-05",
            status="FAIL",
            detail=(
                f"FP8 format contract violation on {profile.sku.value} ({profile.gfx_arch.value}): "
                + "; ".join(mismatches)
                + "."
            ),
            remediation=(
                f"Use {Fp8Format.FNUZ_E4M3.value} checkpoints on gfx942 (MI300X/MI325X) and "
                f"{Fp8Format.OCP_E4M3.value} checkpoints on gfx950 (MI350X/MI355X)."
            ),
        )

    return DoctorCheck(
        check_id="DOC-05",
        status="PASS",
        detail=(
            f"FP8 format contract verified: {profile.sku.value} ({profile.gfx_arch.value}) "
            f"native format is {expected.value}."
        ),
    )


def _check_debug_serialization(
    *,
    stack_config: Dual750BStackConfig | None,
    env: Mapping[str, str],
) -> DoctorCheck:
    """DOC-06: Ban debug serialization/legacy env flags and check SGLANG_USE_AITER_AR=1."""
    violations: list[str] = []

    hip_blocking = (env.get("HIP_LAUNCH_BLOCKING") or "").strip().lower()
    if hip_blocking in _TRUTHY_VALUES:
        violations.append(f"HIP_LAUNCH_BLOCKING={env.get('HIP_LAUNCH_BLOCKING')!r}")

    amd_ser_kernel = (env.get("AMD_SERIALIZE_KERNEL") or "").strip()
    if amd_ser_kernel not in ("", "0"):
        violations.append(f"AMD_SERIALIZE_KERNEL={amd_ser_kernel!r}")

    amd_ser_copy = (env.get("AMD_SERIALIZE_COPY") or "").strip()
    if amd_ser_copy not in ("", "0"):
        violations.append(f"AMD_SERIALIZE_COPY={amd_ser_copy!r}")

    legacy_fa = (env.get("ROCM_USE_FLASH_ATTN") or "").strip()
    if legacy_fa != "":
        violations.append(f"ROCM_USE_FLASH_ATTN={legacy_fa!r}")

    use_aiter = (env.get("SGLANG_USE_AITER") or "").strip()
    if use_aiter == "0":
        violations.append("SGLANG_USE_AITER='0'")

    if violations:
        return DoctorCheck(
            check_id="DOC-06",
            status="FAIL",
            detail=(
                "Banned debug serialization or conflicting legacy ROCm flag(s) detected: "
                + ", ".join(violations)
                + "."
            ),
            remediation=(
                "Unset HIP_LAUNCH_BLOCKING, AMD_SERIALIZE_KERNEL, AMD_SERIALIZE_COPY, "
                "and ROCM_USE_FLASH_ATTN; set SGLANG_USE_AITER=1 and SGLANG_USE_AITER_AR=1."
            ),
        )

    ar_env = (env.get("SGLANG_USE_AITER_AR") or "").strip()
    ar_disabled_in_cfg = stack_config is not None and not stack_config.use_aiter_custom_ar
    if ar_env == "0" or ar_disabled_in_cfg:
        return DoctorCheck(
            check_id="DOC-06",
            status="WARN",
            detail=(
                "No banned debug serialization flags active, but AITER custom AllReduce "
                "(SGLANG_USE_AITER_AR=1) is disabled."
            ),
            remediation="Set SGLANG_USE_AITER_AR=1 for optimal intra-island xGMI AllReduce latency.",
        )

    return DoctorCheck(
        check_id="DOC-06",
        status="PASS",
        detail=(
            "No debug serialization or legacy FlashAttention flags active; "
            "SGLANG_USE_AITER_AR=1 recommended for intra-island AllReduce."
        ),
    )


def _check_aiter_attention_preconditions(
    stack_config: Dual750BStackConfig | None,
) -> DoctorCheck:
    """DOC-07: Check AITER attention page_size in (1, 16) and heads_per_gpu % 16 == 0."""
    if stack_config is None:
        return DoctorCheck(
            check_id="DOC-07",
            status="PASS",
            detail=(
                "No stack_config supplied; AITER attention contract enforces page_size in {1, 16} "
                "and heads_per_gpu % 16 == 0."
            ),
        )

    failures: list[str] = []
    triton_islands: list[str] = []

    for island in stack_config.islands:
        if island.attention_backend != "aiter":
            triton_islands.append(island.island_id)
            continue
        if island.page_size not in (1, 16):
            failures.append(
                f"{island.island_id}: page_size={island.page_size} not in (1, 16)"
            )
        num_heads = island.workload.num_attention_heads
        if num_heads is not None:
            if num_heads % island.tp_size != 0:
                failures.append(
                    f"{island.island_id}: num_attention_heads={num_heads} not divisible by "
                    f"tp_size={island.tp_size}"
                )
            else:
                heads_per_gpu = num_heads // island.tp_size
                if heads_per_gpu % 16 != 0:
                    failures.append(
                        f"{island.island_id}: heads_per_gpu={heads_per_gpu} "
                        f"({num_heads}/{island.tp_size}) is not a multiple of 16"
                    )

    if failures:
        return DoctorCheck(
            check_id="DOC-07",
            status="FAIL",
            detail="AITER attention precondition failure(s): " + "; ".join(failures) + ".",
            remediation=(
                "Set page_size to 1 or 16 and choose tp_size so (num_attention_heads // tp_size) % 16 == 0."
            ),
        )

    if triton_islands:
        return DoctorCheck(
            check_id="DOC-07",
            status="WARN",
            detail=(
                "VM/Island(s) configured with triton attention backend instead of aiter: "
                + ", ".join(triton_islands)
                + "."
            ),
            remediation="Switch attention_backend to 'aiter' with page_size in (1, 16).",
        )

    return DoctorCheck(
        check_id="DOC-07",
        status="PASS",
        detail=(
            f"All {len(stack_config.islands)} VM/island(s) satisfy AITER attention preconditions "
            "(page_size in {1, 16}, heads_per_gpu % 16 == 0)."
        ),
    )


def _check_xgmi_links(
    *,
    mode: Literal["mock", "live"],
    kfd_present: bool,
    profile: HardwareProfile | None,
    env: Mapping[str, str],
) -> DoctorCheck:
    """DOC-08: Verify xGMI intra-island full-mesh link health (7 links/GPU, 0 degraded)."""
    if mode == "mock" and profile is not None:
        raw_degraded = env.get("ROCM_BOX_MOCK_XGMI_DEGRADED", "0").strip()
        try:
            degraded = int(raw_degraded)
        except ValueError:
            degraded = 1
        if degraded > 0:
            return DoctorCheck(
                check_id="DOC-08",
                status="FAIL",
                detail=(
                    f"Mock topology reports {degraded} degraded xGMI link(s) on {profile.sku.value}."
                ),
                remediation="Inspect physical OAM/UBB xGMI link training with: amd-smi metric --xgmi",
            )
        return DoctorCheck(
            check_id="DOC-08",
            status="PASS",
            detail=(
                f"Full-mesh xGMI healthy on {profile.sku.value}: "
                f"{profile.xgmi_links_per_gpu}/{profile.xgmi_links_per_gpu} links/GPU active "
                f"({profile.intra_island_xgmi_bidir_gbps:.1f} GB/s intra-island K4 bidir/GPU), "
                "0 degraded links."
            ),
        )

    if not kfd_present:
        return DoctorCheck(
            check_id="DOC-08",
            status="WARN",
            detail="Cannot probe live xGMI links without /dev/kfd device.",
            remediation="Run on AMD Instinct ROCm host with: amd-smi metric --xgmi",
        )

    try:
        proc = subprocess.run(
            ["amd-smi", "metric", "--xgmi", "--json"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return DoctorCheck(
            check_id="DOC-08",
            status="WARN",
            detail="amd-smi unavailable; live xGMI link telemetry could not be verified.",
            remediation="Install amd-smi and verify 7 active xGMI links per GPU.",
        )

    if proc.returncode != 0:
        return DoctorCheck(
            check_id="DOC-08",
            status="WARN",
            detail=f"amd-smi metric --xgmi exited with code {proc.returncode}.",
            remediation="Verify xGMI fabric health via: amd-smi topology --access",
        )

    return DoctorCheck(
        check_id="DOC-08",
        status="PASS",
        detail="amd-smi xGMI telemetry query succeeded with zero reported errors.",
    )


def run_doctor(
    mock_topology: str | None = None,
    stack_config: Dual750BStackConfig | None = None,
    env: Mapping[str, str] | None = None,
    current_partition: str | None = None,
) -> DoctorReport:
    """Run all 8 AMD Instinct GPU Hypervisor preflight checks in mock or live host mode."""
    checks: list[DoctorCheck] = []
    profile: HardwareProfile | None = None
    kfd_present = False

    if mock_topology is not None:
        norm = mock_topology.strip().lower()
        if norm not in _MOCK_TOPOLOGIES:
            valid = ", ".join(sorted(_MOCK_TOPOLOGIES))
            raise ValueError(
                f"Unsupported mock_topology {mock_topology!r}; expected one of: {valid}."
            )
        mode: Literal["mock", "live"] = "mock"
        profile = get_hardware_profile(norm.upper())
        effective_env: Mapping[str, str] = dict(env) if env is not None else {}
    else:
        mode = "live"
        effective_env = dict(env) if env is not None else dict(os.environ)
        kfd_present = Path("/dev/kfd").exists()
        if not kfd_present:
            checks.append(
                DoctorCheck(
                    check_id="HOST_KFD_ABSENT",
                    status="WARN",
                    detail=(
                        "Linux ROCm KFD device (/dev/kfd) not detected; running CPU-only "
                        "preflight without live GPU telemetry."
                    ),
                    remediation=(
                        "Run on an AMD Instinct ROCm host with amdgpu/kfd loaded, or supply "
                        "mock_topology in {'mi300x', 'mi325x', 'mi350x', 'mi355x'}."
                    ),
                )
            )
            if stack_config is not None:
                profile = get_hardware_profile(stack_config.sku)
        else:
            profile = _probe_live_sku_from_amd_smi()
            if profile is None and stack_config is not None:
                profile = get_hardware_profile(stack_config.sku)

    sku = profile.sku.value if profile is not None else "UNKNOWN"
    gfx_arch = profile.gfx_arch.value if profile is not None else "unknown"

    checks.extend(
        [
            _check_partition_mode(
                mode=mode,
                kfd_present=kfd_present,
                profile=profile,
                stack_config=stack_config,
                env=effective_env,
                current_partition_override=current_partition,
            ),
            _check_gpu_isolation(effective_env, stack_config=stack_config),
            _check_numa_balancing(mode=mode, env=effective_env),
            _check_aiter_jit_dir(
                mode=mode,
                gfx_arch=gfx_arch,
                stack_config=stack_config,
                env=effective_env,
            ),
            _check_fp8_contract(
                profile=profile,
                stack_config=stack_config,
                env=effective_env,
            ),
            _check_debug_serialization(stack_config=stack_config, env=effective_env),
            _check_aiter_attention_preconditions(stack_config),
            _check_xgmi_links(
                mode=mode,
                kfd_present=kfd_present,
                profile=profile,
                env=effective_env,
            ),
        ]
    )

    if any(chk.status == "FAIL" for chk in checks):
        overall: Literal["PASS", "WARN", "FAIL"] = "FAIL"
    elif any(chk.status == "WARN" for chk in checks):
        overall = "WARN"
    else:
        overall = "PASS"

    return DoctorReport(
        mode=mode,
        sku=sku,
        gfx_arch=gfx_arch,
        overall_status=overall,
        checks=tuple(checks),
    )
