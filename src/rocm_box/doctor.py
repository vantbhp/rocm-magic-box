# SPDX-License-Identifier: Apache-2.0
"""Host and XCD partition preflight doctor for AMD Instinct GPU Hypervisor nodes."""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from rocm_box.hardware.profiles import HardwareProfile, get_hardware_profile
from rocm_box.planner.calculator import _FP8_SCALE_DTYPES, effective_workload_fp8_format
from rocm_box.planner.schema import (
    ComputePartitionMode,
    Fp8Format,
    HypervisorStackConfig,
    MemoryPartitionMode,
    PartitionSpec,
    StrictModel,
)

_MOCK_TOPOLOGIES: frozenset[str] = frozenset({"mi300x", "mi325x", "mi350x", "mi355x"})
_SHARED_JIT_DIRS: frozenset[str] = frozenset(
    {"/tmp", "/tmp/aiter", "/var/tmp/aiter", "/root/.aiter", "/var/cache/aiter"}
)
_TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_COMPUTE_PART_RE = re.compile(r"\b(SPX|DPX|QPX|CPX)\b", re.IGNORECASE)
_MEMORY_PART_RE = re.compile(r"\b(NPS1|NPS2|NPS4)\b", re.IGNORECASE)
_GPU_SECTION_RE = re.compile(r"(?im)(?:^|\n)(?=GPU\s*[\[\(]?\s*\d+)")
_GPU_INDEX_RE = re.compile(r"(?i)GPU\s*[\[\(]?\s*(\d+)")
_VALID_COMPUTE_STRS: frozenset[str] = frozenset({"SPX", "DPX", "QPX", "CPX"})
_VALID_MEMORY_STRS: frozenset[str] = frozenset({"NPS1", "NPS2", "NPS4"})
_BAD_XGMI_STATES: frozenset[str] = frozenset(
    {"DOWN", "DISABLED", "DEGRADED", "ERROR", "INACTIVE", "FAULT", "FAILED", "UNHEALTHY"}
)
_XGMI_ERROR_KEYS: frozenset[str] = frozenset(
    {"error_count", "errors", "crc_errors", "xgmi_errors", "replay_count", "err_count", "degraded_links"}
)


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


def _extract_mode_from_json_obj(
    obj: Mapping[str, Any],
    keys: tuple[str, ...],
    valid: frozenset[str],
) -> str | None:
    for key in keys:
        val = obj.get(key)
        if isinstance(val, Mapping):
            for sub in ("mode", "current", "partition", "type", "value"):
                sub_val = val.get(sub)
                if isinstance(sub_val, str) and sub_val.strip().upper() in valid:
                    return sub_val.strip().upper()
        elif isinstance(val, str):
            norm = val.strip().upper()
            if norm in valid:
                return norm
    return None


def parse_gpu_partitions(raw_text: str) -> list[tuple[int, PartitionSpec]]:
    """Parse ALL GPU partitions from `amd-smi partition --current` or `rocm-smi` JSON/text output."""
    stripped = raw_text.strip()
    if not stripped:
        return []

    # 1. Structured JSON parsing (inspects EVERY GPU entry individually)
    if stripped[0] in "[{":
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            payload = None
        if payload is not None:
            entries: list[Any] = []
            if isinstance(payload, list):
                entries = payload
            elif isinstance(payload, dict):
                for key in ("current_partition", "gpu_data", "gpus", "partition", "partitions"):
                    sub = payload.get(key)
                    if isinstance(sub, list):
                        entries = sub
                        break
                if not entries and any(
                    k in payload
                    for k in ("compute_partition", "accelerator_type", "memory_partition")
                ):
                    entries = [payload]

            results: list[tuple[int, PartitionSpec]] = []
            for idx, item in enumerate(entries):
                if not isinstance(item, Mapping):
                    continue
                gpu_raw = item.get("gpu", item.get("gpu_id", idx))
                try:
                    gpu_id = int(gpu_raw)
                except (TypeError, ValueError):
                    gpu_id = idx
                comp_str = _extract_mode_from_json_obj(
                    item,
                    ("compute_partition", "accelerator_partition", "accelerator_type", "compute"),
                    _VALID_COMPUTE_STRS,
                )
                mem_str = _extract_mode_from_json_obj(
                    item,
                    ("memory_partition", "memory_partition_mode", "memory"),
                    _VALID_MEMORY_STRS,
                )
                if comp_str is None:
                    continue
                try:
                    spec = PartitionSpec(
                        compute_mode=ComputePartitionMode(comp_str),
                        memory_mode=(
                            MemoryPartitionMode(mem_str)
                            if mem_str is not None
                            else MemoryPartitionMode.NPS1
                        ),
                    )
                except ValueError:
                    continue
                results.append((gpu_id, spec))
            if results:
                return results

    # 2. Multi-GPU plain-text parsing: split per GPU[N] section or per tabular row
    sections = [chunk for chunk in _GPU_SECTION_RE.split(stripped) if chunk.strip()]
    if len(sections) > 1 or _GPU_INDEX_RE.search(stripped):
        parsed_sections: list[tuple[int, PartitionSpec]] = []
        for idx, chunk in enumerate(sections):
            comp_match = _COMPUTE_PART_RE.search(chunk)
            if comp_match is None:
                continue
            mem_match = _MEMORY_PART_RE.search(chunk)
            idx_match = _GPU_INDEX_RE.search(chunk)
            gpu_id = int(idx_match.group(1)) if idx_match is not None else idx
            try:
                spec = PartitionSpec(
                    compute_mode=ComputePartitionMode(comp_match.group(1).upper()),
                    memory_mode=(
                        MemoryPartitionMode(mem_match.group(1).upper())
                        if mem_match is not None
                        else MemoryPartitionMode.NPS1
                    ),
                )
            except ValueError:
                continue
            parsed_sections.append((gpu_id, spec))
        if parsed_sections:
            return parsed_sections

    # 3. Line-by-line tabular output (e.g., `amd-smi partition --current` table with 1 row per GPU)
    row_results: list[tuple[int, PartitionSpec]] = []
    for line in stripped.splitlines():
        comp_match = _COMPUTE_PART_RE.search(line)
        if comp_match is None:
            continue
        mem_match = _MEMORY_PART_RE.search(line)
        lead_match = re.match(r"^\s*(\d+)\b", line)
        gpu_id = int(lead_match.group(1)) if lead_match is not None else len(row_results)
        try:
            spec = PartitionSpec(
                compute_mode=ComputePartitionMode(comp_match.group(1).upper()),
                memory_mode=(
                    MemoryPartitionMode(mem_match.group(1).upper())
                    if mem_match is not None
                    else MemoryPartitionMode.NPS1
                ),
            )
        except ValueError:
            continue
        row_results.append((gpu_id, spec))
    if row_results:
        return row_results

    # 4. Single block fallback
    comp_match = _COMPUTE_PART_RE.search(stripped)
    if comp_match is None:
        return []
    mem_match = _MEMORY_PART_RE.search(stripped)
    try:
        spec = PartitionSpec(
            compute_mode=ComputePartitionMode(comp_match.group(1).upper()),
            memory_mode=(
                MemoryPartitionMode(mem_match.group(1).upper())
                if mem_match is not None
                else MemoryPartitionMode.NPS1
            ),
        )
    except ValueError:
        return []
    return [(0, spec)]


def parse_partition_output(raw_text: str) -> PartitionSpec | None:
    """Parse `amd-smi partition --current` or `rocm-smi` output into uniform PartitionSpec.

    Returns None when output is empty/unparseable OR when GPUs disagree (partial drift);
    call `parse_gpu_partitions()` to inspect per-GPU partition states directly.
    """
    per_gpu = parse_gpu_partitions(raw_text)
    if not per_gpu:
        return None
    unique_specs = {spec for _, spec in per_gpu}
    if len(unique_specs) > 1:
        return None
    return per_gpu[0][1]


def parse_xgmi_metrics_output(raw_text: str) -> tuple[bool, int, list[str]]:
    """Parse `amd-smi metric --xgmi --json` stdout into (valid_json, gpu_count, issues).

    Detects degraded/down link states and non-zero CRC/XGMI error counters across all GPUs.
    """
    stripped = raw_text.strip()
    if not stripped:
        return False, 0, ["Empty stdout from amd-smi metric --xgmi --json"]
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return False, 0, [f"Malformed JSON from amd-smi metric --xgmi --json: {exc}"]

    entries: list[Any] = []
    if isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict):
        for key in ("gpu_data", "gpus", "xgmi", "metrics"):
            sub = payload.get(key)
            if isinstance(sub, list):
                entries = sub
                break
        if not entries:
            entries = [payload]

    if not entries:
        return False, 0, ["No GPU entries found in amd-smi metric --xgmi --json"]

    issues: list[str] = []

    def _inspect(node: Any, gpu_label: str, path: str) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                k_low = str(k).strip().lower()
                sub_path = f"{path}.{k}" if path else str(k)

                if k_low in ("link_status", "status", "state", "link_state"):
                    if isinstance(v, str) and v.strip().upper() in _BAD_XGMI_STATES:
                        issues.append(f"{gpu_label} {sub_path}={v!r}")
                    elif isinstance(v, list):
                        for idx, elem in enumerate(v):
                            if isinstance(elem, str) and elem.strip().upper() in _BAD_XGMI_STATES:
                                issues.append(f"{gpu_label} {sub_path}[{idx}]={elem!r}")
                            else:
                                _inspect(elem, gpu_label, f"{sub_path}[{idx}]")
                        continue

                if k_low in _XGMI_ERROR_KEYS or k_low.endswith("_errors") or k_low.endswith("_error_count"):
                    if isinstance(v, bool):
                        continue
                    if isinstance(v, (int, float)) and v > 0:
                        issues.append(f"{gpu_label} {sub_path}={v}")
                        continue
                    if isinstance(v, Mapping) and isinstance(v.get("value"), (int, float)):
                        if v["value"] > 0:
                            issues.append(f"{gpu_label} {sub_path}={v['value']}")
                        continue
                    if isinstance(v, list):
                        for idx, elem in enumerate(v):
                            if isinstance(elem, (int, float)) and not isinstance(elem, bool) and elem > 0:
                                issues.append(f"{gpu_label} {sub_path}[{idx}]={elem}")
                            else:
                                _inspect(elem, gpu_label, f"{sub_path}[{idx}]")
                        continue

                _inspect(v, gpu_label, sub_path)
        elif isinstance(node, list):
            for idx, elem in enumerate(node):
                _inspect(elem, gpu_label, f"{path}[{idx}]")

    gpu_count = 0
    for idx, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            continue
        gpu_count += 1
        gpu_id = entry.get("gpu", entry.get("gpu_id", idx))
        _inspect(entry, f"GPU[{gpu_id}]", "")

    if gpu_count == 0:
        return False, 0, ["No structured GPU telemetry objects in amd-smi metric --xgmi --json"]

    return True, gpu_count, issues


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


def _probe_live_partitions_from_smi() -> tuple[list[tuple[int, PartitionSpec]], str | None]:
    """Query current compute/memory XCD partition for ALL GPUs via `amd-smi` or `rocm-smi`."""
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
        parsed = parse_gpu_partitions(proc.stdout)
        if parsed:
            return parsed, tool_name
    return [], None


def _format_remediation_partition_cmd(
    gpu_sel: str,
    desired: PartitionSpec,
    observed: PartitionSpec | None,
) -> str:
    """Format direction-safe amd-smi set command (NPS first when decreasing, compute first when increasing)."""
    decreasing = observed is not None and (
        desired.compute_partitions < observed.compute_partitions
        or desired.memory_partitions < observed.memory_partitions
    )
    if decreasing:
        return (
            f"Quiesce GPU workloads and run: "
            f"sudo amd-smi set --gpu {gpu_sel} --memory-partition {desired.memory_mode.value} && "
            f"sudo amd-smi set --gpu {gpu_sel} --compute-partition {desired.compute_mode.value}"
        )
    return (
        f"Quiesce GPU workloads and run: "
        f"sudo amd-smi set --gpu {gpu_sel} --compute-partition {desired.compute_mode.value} && "
        f"sudo amd-smi set --gpu {gpu_sel} --memory-partition {desired.memory_mode.value}"
    )


def _check_partition_mode(
    *,
    mode: Literal["mock", "live"],
    kfd_present: bool,
    profile: HardwareProfile | None,
    stack_config: HypervisorStackConfig | None,
    env: Mapping[str, str],
    current_partition_override: str | None = None,
) -> DoctorCheck:
    """DOC-01: Verify XCD partition compatibility AND compare all-GPU host state vs YAML plan."""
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

    # Determine observed host XCD partition state across ALL GPUs
    observed_per_gpu: list[tuple[int, PartitionSpec]] = []
    observed_source: str | None = None

    raw_observed = current_partition_override or env.get("ROCM_BOX_MOCK_CURRENT_PARTITION")
    if raw_observed is not None and raw_observed.strip() != "":
        single_obs = _parse_partition_env(raw_observed)
        if single_obs is None:
            return DoctorCheck(
                check_id="DOC-01",
                status="FAIL",
                detail=f"Invalid current partition override value: {raw_observed!r}.",
                remediation="Pass format 'COMPUTE+MEMORY' such as 'SPX+NPS1' or 'CPX+NPS4'.",
            )
        observed_per_gpu = [(0, single_obs)]
        observed_source = "override"
    elif mode == "live" and kfd_present:
        observed_per_gpu, observed_source = _probe_live_partitions_from_smi()

    # Check for partial multi-GPU drift across observed GPUs
    if observed_per_gpu:
        unique_observed = {spec for _, spec in observed_per_gpu}
        if len(unique_observed) > 1:
            summary = ", ".join(
                f"GPU{gid}={spec.compute_mode.value}+{spec.memory_mode.value}"
                for gid, spec in sorted(observed_per_gpu, key=lambda x: x[0])
            )
            gpu_sel = "0" if (stack_config is not None and stack_config.physical_gpus == 1) else "all"
            target_part = desired_partition or PartitionSpec()
            return DoctorCheck(
                check_id="DOC-01",
                status="FAIL",
                detail=(
                    f"Partial multi-GPU XCD partition drift detected ({observed_source}): "
                    f"{summary}."
                ),
                remediation=_format_remediation_partition_cmd(gpu_sel, target_part, None),
            )

    observed_partition: PartitionSpec | None = observed_per_gpu[0][1] if observed_per_gpu else None

    if desired_partition is None:
        if observed_partition is not None:
            return DoctorCheck(
                check_id="DOC-01",
                status="PASS",
                detail=(
                    f"Detected uniform host XCD partition {observed_partition.compute_mode.value}+"
                    f"{observed_partition.memory_mode.value} across {len(observed_per_gpu)} GPU(s) "
                    f"via {observed_source}."
                ),
            )
        if not kfd_present:
            return DoctorCheck(
                check_id="DOC-01",
                status="WARN",
                detail="No live /dev/kfd or stack_config supplied; XCD partition mode unverified.",
                remediation=(
                    "Pass --stack or --mock-topology, or run on ROCm host: "
                    "amd-smi partition --current --json"
                ),
            )
        return DoctorCheck(
            check_id="DOC-01",
            status="WARN",
            detail="Live ROCm host detected without stack_config; verify XCD partition via amd-smi.",
            remediation="Run: amd-smi partition --current --json",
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

    # Detect host XCD partition drift vs YAML requirement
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
            remediation=_format_remediation_partition_cmd(
                gpu_sel, desired_partition, observed_partition
            ),
        )

    sku_label = profile.sku.value if profile is not None else "target node"
    part_label = f"{desired_partition.compute_mode.value}+{desired_partition.memory_mode.value}"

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
        remediation=(
            "Run: sudo amd-smi set --gpu all --memory-partition NPS1 && "
            "sudo amd-smi set --gpu all --compute-partition SPX"
        ),
    )


def _check_gpu_isolation(
    env: Mapping[str, str],
    stack_config: HypervisorStackConfig | None = None,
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

    # Allow up to 64 logical devices (8 physical GPUs x 8 CPX slices) when --stack is omitted.
    max_dev = stack_config.max_logical_devices if stack_config is not None else 64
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
    stack_config: HypervisorStackConfig | None,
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

        if stack_config is not None and len(stack_config.vms) > 1:
            vm_tokens = [vm.vm_id.lower() for vm in stack_config.vms]
            if not any(tok in lowered for tok in vm_tokens):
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
    stack_config: HypervisorStackConfig | None,
    env: Mapping[str, str],
) -> DoctorCheck:
    """DOC-05: Enforce fnuz_e4m3 on gfx942 vs ocp_e4m3 on gfx950 FP8 format contract.

    Reconciled with `calculator.py`: checks only true FP8 E4M3 family dtypes
    (`_FP8_SCALE_DTYPES`; MXFP4 uses E8M0 power-of-2 block scales, not FP8 E4M3).
    """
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
        for vm in stack_config.vms:
            workload = vm.workload
            uses_fp8 = workload.weight_dtype in _FP8_SCALE_DTYPES or (
                workload.engram is not None and workload.engram.dtype in _FP8_SCALE_DTYPES
            )
            eff_fmt = effective_workload_fp8_format(vm)
            if uses_fp8 and eff_fmt != expected:
                mismatches.append(
                    f"{vm.vm_id} workload.fp8_format={eff_fmt.value} (expected {expected.value})"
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
    stack_config: HypervisorStackConfig | None,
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

    # Only fail SGLANG_USE_AITER=0 when stack requires AITER (or no stack was provided).
    stack_uses_aiter = stack_config is None or any(
        vm.attention_backend == "aiter"
        or (vm.role != "embedding" and vm.moe_runner_backend == "aiter")
        for vm in stack_config.vms
    )
    use_aiter = (env.get("SGLANG_USE_AITER") or "").strip()
    if use_aiter == "0" and stack_uses_aiter:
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
    stack_config: HypervisorStackConfig | None,
) -> DoctorCheck:
    """DOC-07: Check AITER attention page_size in (1, 16) and MLA heads_per_gpu % 16 == 0."""
    if stack_config is None:
        return DoctorCheck(
            check_id="DOC-07",
            status="PASS",
            detail=(
                "No stack_config supplied; AITER attention contract enforces page_size in {1, 16} "
                "and heads_per_gpu % 16 == 0 for MLA workloads."
            ),
        )

    failures: list[str] = []
    warnings: list[str] = []
    triton_decoder_vms: list[str] = []

    for vm in stack_config.vms:
        # Encoder / embedding models (e.g. bge-m3) validly use triton / non-MLA attention.
        if vm.role == "embedding":
            continue
        if vm.attention_backend != "aiter":
            triton_decoder_vms.append(vm.vm_id)
            continue
        if vm.page_size not in (1, 16):
            failures.append(f"{vm.vm_id}: page_size={vm.page_size} not in (1, 16)")
        num_heads = vm.workload.num_attention_heads
        if num_heads is not None:
            if num_heads % vm.tp_size != 0:
                failures.append(
                    f"{vm.vm_id}: num_attention_heads={num_heads} not divisible by "
                    f"tp_size={vm.tp_size}"
                )
            else:
                heads_per_gpu = num_heads // vm.tp_size
                if heads_per_gpu % 16 != 0:
                    if vm.workload.kv_is_mla_replicated_under_tp:
                        failures.append(
                            f"{vm.vm_id}: MLA heads_per_gpu={heads_per_gpu} "
                            f"({num_heads}/{vm.tp_size}) is not a multiple of 16"
                        )
                    else:
                        warnings.append(
                            f"{vm.vm_id}: non-MLA heads_per_gpu={heads_per_gpu} "
                            f"({num_heads}/{vm.tp_size}) is not a multiple of 16"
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

    if warnings or triton_decoder_vms:
        parts: list[str] = list(warnings)
        if triton_decoder_vms:
            parts.append(
                "Decoder VM/Island(s) configured with triton attention backend instead of aiter: "
                + ", ".join(triton_decoder_vms)
            )
        return DoctorCheck(
            check_id="DOC-07",
            status="WARN",
            detail="; ".join(parts) + ".",
            remediation="Use attention_backend='aiter' with page_size in (1, 16) for decoder LLMs.",
        )

    return DoctorCheck(
        check_id="DOC-07",
        status="PASS",
        detail=(
            f"All {len(stack_config.vms)} VM/island(s) satisfy AITER attention preconditions "
            "(page_size in {1, 16}, heads_per_gpu % 16 == 0 for AITER MLA)."
        ),
    )


def _check_xgmi_links(
    *,
    mode: Literal["mock", "live"],
    kfd_present: bool,
    profile: HardwareProfile | None,
    env: Mapping[str, str],
) -> DoctorCheck:
    """DOC-08: Verify xGMI intra-island full-mesh link health (7 links/GPU, 0 degraded/CRC errors)."""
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
                remediation="Inspect physical OAM/UBB xGMI link training with: amd-smi metric --xgmi --json",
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
            remediation="Run on AMD Instinct ROCm host with: amd-smi metric --xgmi --json",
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
            detail=f"amd-smi metric --xgmi --json exited with code {proc.returncode}.",
            remediation="Verify xGMI fabric health via: amd-smi topology --access",
        )

    valid_json, gpu_count, issues = parse_xgmi_metrics_output(proc.stdout)
    if not valid_json:
        return DoctorCheck(
            check_id="DOC-08",
            status="WARN",
            detail="Unable to parse amd-smi xGMI telemetry JSON: " + "; ".join(issues) + ".",
            remediation="Inspect raw output of: amd-smi metric --xgmi --json",
        )

    if issues:
        return DoctorCheck(
            check_id="DOC-08",
            status="FAIL",
            detail=(
                f"Degraded xGMI link(s) or CRC errors detected across {gpu_count} GPU(s): "
                + "; ".join(issues[:8])
                + "."
            ),
            remediation="Inspect physical OAM/UBB xGMI link health via: amd-smi metric --xgmi --json",
        )

    return DoctorCheck(
        check_id="DOC-08",
        status="PASS",
        detail=(
            f"amd-smi xGMI telemetry verified across {gpu_count} GPU(s): "
            "0 degraded/down links and 0 CRC/XGMI errors."
        ),
    )


def run_doctor(
    mock_topology: str | None = None,
    stack_config: HypervisorStackConfig | None = None,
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
