# SPDX-License-Identifier: Apache-2.0
"""Deterministic deployment artifact emitter for AMD Instinct GPU Hypervisor stacks."""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any, Literal

import yaml

from rocm_box.planner.schema import (
    AiVmSpec,
    HypervisorStackConfig,
    IsolationMode,
    PlanResult,
    Severity,
    VmPlanResult,
)


def _write_executable_script(path: Path, content: str) -> None:
    """Write a bash script and mark it executable (0755)."""
    path.write_text(content, encoding="utf-8")
    os.chmod(path, 0o755)


def _env_var_prefix(vm_id: str) -> str:
    """Normalize an island or AI VM identifier into a shell-safe uppercase variable prefix."""
    return "".join(ch if ch.isalnum() else "_" for ch in vm_id.upper())


# Shared Python JSON helpers embedded into generated partition/rollback bash scripts.
# Fail closed on non-zero exit codes, malformed JSON, empty GPU lists, or partial drift.
_PY_CHECK_PARTITION_SNIPPET = r'''
import json
import os
import sys

raw = os.environ.get("ROCM_BOX_SMI_JSON", "")
target_compute = sys.argv[1].upper()
target_memory = sys.argv[2].upper()
physical_gpus = int(sys.argv[3])

COMPUTE_ORDER = {"SPX": 1, "DPX": 2, "QPX": 4, "CPX": 8}
MEMORY_ORDER = {"NPS1": 1, "NPS2": 2, "NPS4": 4}

try:
    payload = json.loads(raw)
except json.JSONDecodeError as exc:
    sys.stderr.write(f"[rocm-box] ERROR: Failed to parse amd-smi partition JSON: {exc}\n")
    sys.exit(2)

entries = []
if isinstance(payload, list):
    entries = payload
elif isinstance(payload, dict):
    for key in ("current_partition", "gpu_data", "gpus", "partition", "partitions"):
        val = payload.get(key)
        if isinstance(val, list):
            entries = val
            break
    if not entries and any(k in payload for k in ("compute_partition", "accelerator_type", "memory_partition")):
        entries = [payload]

if not entries:
    sys.stderr.write("[rocm-box] ERROR: amd-smi partition JSON contained zero GPU entries.\n")
    sys.exit(2)

def extract_mode(obj, keys, valid):
    for key in keys:
        val = obj.get(key)
        if isinstance(val, dict):
            for sub in ("mode", "current", "partition", "type", "value"):
                sv = val.get(sub)
                if isinstance(sv, str) and sv.strip().upper() in valid:
                    return sv.strip().upper()
        elif isinstance(val, str):
            norm = val.strip().upper()
            if norm in valid:
                return norm
    return None

gpu_states = []
for idx, item in enumerate(entries):
    if not isinstance(item, dict):
        continue
    gpu_id = item.get("gpu", item.get("gpu_id", idx))
    try:
        gpu_id_int = int(gpu_id)
    except (TypeError, ValueError):
        gpu_id_int = idx
    comp = extract_mode(
        item,
        ("compute_partition", "accelerator_partition", "accelerator_type", "compute"),
        COMPUTE_ORDER,
    )
    mem = extract_mode(
        item,
        ("memory_partition", "memory_partition_mode", "memory"),
        MEMORY_ORDER,
    )
    if comp is None or mem is None:
        sys.stderr.write(
            f"[rocm-box] ERROR: Unable to determine compute/memory partition for GPU {gpu_id_int}: {item!r}\n"
        )
        sys.exit(2)
    gpu_states.append((gpu_id_int, comp, mem))

target_gpu_ids = {0} if physical_gpus == 1 else set(range(physical_gpus))
relevant = [st for st in gpu_states if st[0] in target_gpu_ids]
if not relevant:
    relevant = gpu_states[:physical_gpus]

if len(relevant) < physical_gpus:
    sys.stderr.write(
        f"[rocm-box] ERROR: Expected {physical_gpus} target GPU(s), observed only {len(relevant)} in amd-smi partition JSON.\n"
    )
    sys.exit(2)

# Emit per-GPU actions: "GPU_ID DIRECTION CURRENT_COMP CURRENT_MEM" for every drifted GPU
target_c_parts = COMPUTE_ORDER[target_compute]
target_m_parts = MEMORY_ORDER[target_memory]
drifted = []
for gid, comp, mem in sorted(relevant, key=lambda row: row[0]):
    if comp != target_compute or mem != target_memory:
        curr_c = COMPUTE_ORDER[comp]
        curr_m = MEMORY_ORDER[mem]
        if target_c_parts < curr_c or target_m_parts < curr_m:
            direction = "DECREASE"
        else:
            direction = "INCREASE"
        drifted.append((gid, direction, comp, mem))

if not drifted:
    print("MATCH")
else:
    for gid, direction, comp, mem in drifted:
        print(f"DRIFT {gid} {direction} {comp} {mem}")
'''

_PY_CHECK_PROCESSES_SNIPPET = r'''
import json
import os
import sys

raw = os.environ.get("ROCM_BOX_SMI_JSON", "")
physical_gpus = int(sys.argv[1])

try:
    payload = json.loads(raw)
except json.JSONDecodeError as exc:
    sys.stderr.write(f"[rocm-box] ERROR: Failed to parse amd-smi process JSON: {exc}\n")
    sys.exit(2)

IDLE_MARKERS = {"", "n/a", "none", "no running processes", "no running processes detected"}

entries = []
if isinstance(payload, list):
    entries = payload
elif isinstance(payload, dict):
    for key in ("gpu_data", "gpus", "processes", "process_list"):
        val = payload.get(key)
        if isinstance(val, list):
            entries = val
            break
    if not entries and ("gpu" in payload or "gpu_id" in payload or "pid" in payload):
        entries = [payload]

target_gpu_ids = {0} if physical_gpus == 1 else set(range(physical_gpus))
active = []

def record_proc(gid, proc_obj):
    if isinstance(proc_obj, str):
        if proc_obj.strip().lower() in IDLE_MARKERS:
            return
        active.append((gid, "unknown", proc_obj.strip()))
        return
    if not isinstance(proc_obj, dict):
        return
    pid = proc_obj.get("pid", proc_obj.get("process_id"))
    name = proc_obj.get("name", proc_obj.get("process_name", "unknown"))
    if pid is None:
        return
    pid_str = str(pid).strip()
    if pid_str.lower() in IDLE_MARKERS:
        return
    active.append((gid, pid_str, str(name)))

for idx, item in enumerate(entries):
    if not isinstance(item, dict):
        continue
    gpu_raw = item.get("gpu", item.get("gpu_id", idx))
    try:
        gid = int(gpu_raw)
    except (TypeError, ValueError):
        gid = idx
    if gid not in target_gpu_ids and len(entries) > physical_gpus:
        continue
    proc_list = item.get("process_list", item.get("processes"))
    if isinstance(proc_list, list):
        for p in proc_list:
            record_proc(gid, p)
    elif "pid" in item or "process_id" in item:
        record_proc(gid, item)

if active:
    for gid, pid, name in active:
        print(f"ACTIVE gpu={gid} pid={pid} name={name}")
    sys.exit(3)
print("IDLE")
'''


def _render_partition_script(config: HypervisorStackConfig, plan: PlanResult) -> str:
    """Render 00_partition_amd_smi.sh with fail-closed JSON guards, direction-aware ordering, and KFD polling."""
    island_lines: list[str] = []
    for vm in plan.vms:
        prefix = _env_var_prefix(vm.vm_id)
        for local_idx, logical_dev in enumerate(vm.gpu_indices):
            island_lines.append(
                f'echo "{prefix}_RENDER_DEV_{local_idx}=${{GPU_RENDER_DEVS[{logical_dev}]}}" >> "${{ENV_OUT}}"'
            )
    island_exports = "\n".join(island_lines)
    target_compute = plan.partition.compute_mode.value
    target_memory = plan.partition.memory_mode.value
    gpu_selector = "0" if plan.physical_gpus == 1 else "all"

    return f"""#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Auto-generated by rocm-magic-box for stack: {plan.stack_name} ({plan.sku.value} / {plan.gfx_arch.value})
# Topology: {plan.deployment_topology} | Physical GPUs: {plan.physical_gpus} | Target: {target_compute}+{target_memory}
# WARNING: Changing compute/memory partitions via `amd-smi set` requires host root privileges
#          and quiesced GPUs (no active ROCm/SGLang processes), as partitioning resets KFD topology.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
ENV_OUT="${{ROCM_BOX_ENV_FILE:-${{SCRIPT_DIR}}/.env.rocm_box}}"
SKIP_PARTITION_APPLY="${{ROCM_BOX_SKIP_PARTITION_APPLY:-0}}"
AMD_SMI_BIN="${{AMD_SMI_BIN:-amd-smi}}"
KFD_TOPOLOGY_DIR="${{ROCM_BOX_KFD_TOPOLOGY_DIR:-/sys/class/kfd/kfd/topology/nodes}}"
KFD_POLL_TIMEOUT_SEC="${{ROCM_BOX_KFD_POLL_TIMEOUT_SEC:-15}}"
TARGET_COMPUTE="{target_compute}"
TARGET_MEMORY="{target_memory}"
PHYSICAL_GPUS="{plan.physical_gpus}"
EXPECTED_LOGICAL_DEVICES="{plan.total_logical_devices}"
GPU_SELECTOR="{gpu_selector}"

run_privileged() {{
  if [[ "${{EUID:-$(id -u)}}" -ne 0 && "${{ROCM_BOX_NO_SUDO:-0}}" != "1" ]] && command -v sudo >/dev/null 2>&1; then
    sudo "$@"
  else
    "$@"
  fi
}}

if [[ "${{EUID:-$(id -u)}}" -ne 0 ]]; then
  echo "[rocm-box] WARN: Host root privileges (sudo) are required for amd-smi partition changes and sysctl tuning."
fi

check_partition_state() {{
  local json_out
  if ! json_out="$("${{AMD_SMI_BIN}}" partition --current --json)"; then
    echo "[rocm-box] ERROR: '${{AMD_SMI_BIN}} partition --current --json' failed (fail-closed)." >&2
    return 1
  fi
  ROCM_BOX_SMI_JSON="${{json_out}}" python3 - "${{TARGET_COMPUTE}}" "${{TARGET_MEMORY}}" "${{PHYSICAL_GPUS}}" <<'PY'{_PY_CHECK_PARTITION_SNIPPET}PY
}}

check_gpu_quiesced() {{
  local proc_json
  if ! proc_json="$("${{AMD_SMI_BIN}}" process --json)"; then
    echo "[rocm-box] ERROR: '${{AMD_SMI_BIN}} process --json' failed; refusing unsafe partition reset (fail-closed)." >&2
    return 1
  fi
  local proc_rc=0
  local proc_report
  proc_report="$(ROCM_BOX_SMI_JSON="${{proc_json}}" python3 - "${{PHYSICAL_GPUS}}" <<'PY'{_PY_CHECK_PROCESSES_SNIPPET}PY
)" || proc_rc=$?
  if [[ "${{proc_rc}}" -eq 3 ]]; then
    echo "[rocm-box] WARN: Active GPU workloads detected:" >&2
    echo "${{proc_report}}" >&2
    if [[ "${{ROCM_BOX_FORCE_PARTITION:-0}}" != "1" ]]; then
      echo "[rocm-box] Aborting unsafe live partition reset. Stop running workloads or set ROCM_BOX_FORCE_PARTITION=1." >&2
      return 1
    fi
    echo "[rocm-box] ROCM_BOX_FORCE_PARTITION=1 set; proceeding despite active workloads." >&2
  elif [[ "${{proc_rc}}" -ne 0 ]]; then
    echo "[rocm-box] ERROR: Unable to verify GPU quiesce state (rc=${{proc_rc}})." >&2
    return 1
  fi
  return 0
}}

echo "[rocm-box] Inspecting current AMD Instinct partition state via ${{AMD_SMI_BIN}}..."
if ! command -v "${{AMD_SMI_BIN}}" >/dev/null 2>&1; then
  if [[ "${{SKIP_PARTITION_APPLY}}" == "1" ]]; then
    echo "[rocm-box] WARN: ${{AMD_SMI_BIN}} not found, continuing because ROCM_BOX_SKIP_PARTITION_APPLY=1."
  else
    echo "[rocm-box] ERROR: ${{AMD_SMI_BIN}} not found on PATH. Install amd-smi or set ROCM_BOX_SKIP_PARTITION_APPLY=1." >&2
    exit 1
  fi
else
  PART_STATE="$(check_partition_state)"
  if [[ "${{SKIP_PARTITION_APPLY}}" == "1" ]]; then
    echo "[rocm-box] ROCM_BOX_SKIP_PARTITION_APPLY=1; skipping amd-smi set."
  elif [[ "${{PART_STATE}}" == "MATCH" ]]; then
    echo "[rocm-box] OK: All target GPU(s) already match ${{TARGET_COMPUTE}}+${{TARGET_MEMORY}}."
  else
    echo "[rocm-box] Partition drift detected across target GPU(s):"
    echo "${{PART_STATE}}"
    echo "[rocm-box] Verifying GPU quiesce state via '${{AMD_SMI_BIN}} process --json'..."
    check_gpu_quiesced

    # Direction-aware partition ordering:
    #   INCREASE (e.g. SPX+NPS1 -> CPX+NPS4): apply --compute-partition FIRST, --memory-partition SECOND.
    #   DECREASE (e.g. CPX+NPS4 -> SPX+NPS1): apply --memory-partition FIRST, --compute-partition SECOND.
    ALL_INC=1
    ALL_DEC=1
    DRIFT_GPUS=()
    DRIFT_DIRS=()
    while IFS=' ' read -r tag gid dir curr_c curr_m; do
      [[ "${{tag}}" == "DRIFT" ]] || continue
      DRIFT_GPUS+=("${{gid}}")
      DRIFT_DIRS+=("${{dir}}")
      if [[ "${{dir}}" == "INCREASE" ]]; then
        ALL_DEC=0
      else
        ALL_INC=0
      fi
    done <<< "${{PART_STATE}}"

    if [[ "${{#DRIFT_GPUS[@]}}" -eq "${{PHYSICAL_GPUS}}" && ( "${{ALL_INC}}" -eq 1 || "${{ALL_DEC}}" -eq 1 ) ]]; then
      if [[ "${{ALL_DEC}}" -eq 1 ]]; then
        echo "[rocm-box] Decreasing partition count on GPU(s) '${{GPU_SELECTOR}}': memory (${{TARGET_MEMORY}}) -> compute (${{TARGET_COMPUTE}})..."
        run_privileged "${{AMD_SMI_BIN}}" set --gpu "${{GPU_SELECTOR}}" --memory-partition "${{TARGET_MEMORY}}"
        run_privileged "${{AMD_SMI_BIN}}" set --gpu "${{GPU_SELECTOR}}" --compute-partition "${{TARGET_COMPUTE}}"
      else
        echo "[rocm-box] Increasing partition count on GPU(s) '${{GPU_SELECTOR}}': compute (${{TARGET_COMPUTE}}) -> memory (${{TARGET_MEMORY}})..."
        run_privileged "${{AMD_SMI_BIN}}" set --gpu "${{GPU_SELECTOR}}" --compute-partition "${{TARGET_COMPUTE}}"
        run_privileged "${{AMD_SMI_BIN}}" set --gpu "${{GPU_SELECTOR}}" --memory-partition "${{TARGET_MEMORY}}"
      fi
    else
      # Partial or mixed multi-GPU drift: remediate each drifted GPU individually in its safe direction.
      for i in "${{!DRIFT_GPUS[@]}}"; do
        gid="${{DRIFT_GPUS[$i]}}"
        dir="${{DRIFT_DIRS[$i]}}"
        if [[ "${{dir}}" == "DECREASE" ]]; then
          echo "[rocm-box] Remediating drifted GPU ${{gid}} (DECREASE): memory (${{TARGET_MEMORY}}) -> compute (${{TARGET_COMPUTE}})..."
          run_privileged "${{AMD_SMI_BIN}}" set --gpu "${{gid}}" --memory-partition "${{TARGET_MEMORY}}"
          run_privileged "${{AMD_SMI_BIN}}" set --gpu "${{gid}}" --compute-partition "${{TARGET_COMPUTE}}"
        else
          echo "[rocm-box] Remediating drifted GPU ${{gid}} (INCREASE): compute (${{TARGET_COMPUTE}}) -> memory (${{TARGET_MEMORY}})..."
          run_privileged "${{AMD_SMI_BIN}}" set --gpu "${{gid}}" --compute-partition "${{TARGET_COMPUTE}}"
          run_privileged "${{AMD_SMI_BIN}}" set --gpu "${{gid}}" --memory-partition "${{TARGET_MEMORY}}"
        fi
      done
    fi

    echo "[rocm-box] Verifying updated partition across all target GPU(s)..."
    POST_STATE="$(check_partition_state)"
    if [[ "${{POST_STATE}}" != "MATCH" ]]; then
      echo "[rocm-box] ERROR: Post-apply partition verification failed:" >&2
      echo "${{POST_STATE}}" >&2
      exit 1
    fi
    echo "[rocm-box] OK: Verified ${{TARGET_COMPUTE}}+${{TARGET_MEMORY}} across all target GPU(s)."
  fi
fi

echo "[rocm-box] Checking kernel.numa_balancing..."
if [[ -r /proc/sys/kernel/numa_balancing ]]; then
  NUMA_BALANCING="$(cat /proc/sys/kernel/numa_balancing)"
  if [[ "${{NUMA_BALANCING}}" != "0" ]]; then
    echo "[rocm-box] WARN: kernel.numa_balancing=${{NUMA_BALANCING}} (recommended: 0 to avoid cross-NUMA page migration)."
    echo "[rocm-box] Applying: sysctl -w kernel.numa_balancing=0"
    run_privileged sysctl -w kernel.numa_balancing=0
  else
    echo "[rocm-box] OK: kernel.numa_balancing=0"
  fi
fi

RENDER_GID="$(getent group render 2>/dev/null | cut -d: -f3 || true)"
VIDEO_GID="$(getent group video 2>/dev/null | cut -d: -f3 || true)"
RENDER_GID="${{RENDER_GID:-109}}"
VIDEO_GID="${{VIDEO_GID:-44}}"

echo "[rocm-box] Polling KFD topology (${{KFD_TOPOLOGY_DIR}}) for ${{EXPECTED_LOGICAL_DEVICES}} logical GPU render device(s) (simd_count > 0)..."
declare -a GPU_RENDER_DEVS=()
DEADLINE=$((SECONDS + KFD_POLL_TIMEOUT_SEC))
while true; do
  GPU_RENDER_DEVS=()
  if [[ -d "${{KFD_TOPOLOGY_DIR}}" ]]; then
    while IFS= read -r prop_file; do
      simd_count="$(awk '$1 == "simd_count" {{ print $2 }}' "${{prop_file}}")"
      render_minor="$(awk '$1 == "drm_render_minor" {{ print $2 }}' "${{prop_file}}")"
      if [[ -n "${{simd_count}}" && "${{simd_count}}" -gt 0 && -n "${{render_minor}}" && "${{render_minor}}" -gt 0 ]]; then
        GPU_RENDER_DEVS+=("/dev/dri/renderD${{render_minor}}")
      fi
    done < <(find "${{KFD_TOPOLOGY_DIR}}" -maxdepth 2 -name properties | sort -V)
  fi
  if [[ "${{#GPU_RENDER_DEVS[@]}}" -eq "${{EXPECTED_LOGICAL_DEVICES}}" ]]; then
    break
  fi
  if (( SECONDS >= DEADLINE )); then
    echo "[rocm-box] ERROR: KFD topology reported ${{#GPU_RENDER_DEVS[@]}} logical GPU render device(s) under ${{KFD_TOPOLOGY_DIR}}, expected ${{EXPECTED_LOGICAL_DEVICES}} (refusing blind /dev/dri/renderD128+N fallback)." >&2
    exit 1
  fi
  sleep 1
done

cat > "${{ENV_OUT}}" <<EOF
# Auto-generated by 00_partition_amd_smi.sh for {config.stack_name} ({target_compute}+{target_memory})
RENDER_GID=${{RENDER_GID}}
VIDEO_GID=${{VIDEO_GID}}
EOF
{island_exports}

echo "[rocm-box] Wrote resolved runtime GIDs and ${{EXPECTED_LOGICAL_DEVICES}} KFD render device(s) to ${{ENV_OUT}}"
echo "[rocm-box] Launch Compose with: docker compose --env-file ${{ENV_OUT}} up -d"
"""


def _render_rollback_spx_script(plan: PlanResult) -> str:
    """Render companion 99_rollback_partition_spx.sh using safe NPS1 -> SPX decreasing order."""
    gpu_selector = "0" if plan.physical_gpus == 1 else "all"
    return f"""#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Companion rollback script for stack: {plan.stack_name} ({plan.sku.value} / {plan.gfx_arch.value})
# Restores target GPU(s) to SPX+NPS1 using the safe decreasing partition order:
#   1) --memory-partition NPS1 FIRST
#   2) --compute-partition SPX SECOND
# (Applying SPX before NPS1 fails on AMD KFD whenever memory_partitions > compute_partitions.)
set -euo pipefail

AMD_SMI_BIN="${{AMD_SMI_BIN:-amd-smi}}"
KFD_TOPOLOGY_DIR="${{ROCM_BOX_KFD_TOPOLOGY_DIR:-/sys/class/kfd/kfd/topology/nodes}}"
KFD_POLL_TIMEOUT_SEC="${{ROCM_BOX_KFD_POLL_TIMEOUT_SEC:-15}}"
TARGET_COMPUTE="SPX"
TARGET_MEMORY="NPS1"
PHYSICAL_GPUS="{plan.physical_gpus}"
GPU_SELECTOR="{gpu_selector}"

run_privileged() {{
  if [[ "${{EUID:-$(id -u)}}" -ne 0 && "${{ROCM_BOX_NO_SUDO:-0}}" != "1" ]] && command -v sudo >/dev/null 2>&1; then
    sudo "$@"
  else
    "$@"
  fi
}}

if ! command -v "${{AMD_SMI_BIN}}" >/dev/null 2>&1; then
  echo "[rocm-box] ERROR: ${{AMD_SMI_BIN}} not found on PATH." >&2
  exit 1
fi

check_partition_state() {{
  local json_out
  if ! json_out="$("${{AMD_SMI_BIN}}" partition --current --json)"; then
    echo "[rocm-box] ERROR: '${{AMD_SMI_BIN}} partition --current --json' failed." >&2
    return 1
  fi
  ROCM_BOX_SMI_JSON="${{json_out}}" python3 - "${{TARGET_COMPUTE}}" "${{TARGET_MEMORY}}" "${{PHYSICAL_GPUS}}" <<'PY'{_PY_CHECK_PARTITION_SNIPPET}PY
}}

check_gpu_quiesced() {{
  local proc_json
  if ! proc_json="$("${{AMD_SMI_BIN}}" process --json)"; then
    echo "[rocm-box] ERROR: '${{AMD_SMI_BIN}} process --json' failed (fail-closed)." >&2
    return 1
  fi
  local proc_rc=0
  local proc_report
  proc_report="$(ROCM_BOX_SMI_JSON="${{proc_json}}" python3 - "${{PHYSICAL_GPUS}}" <<'PY'{_PY_CHECK_PROCESSES_SNIPPET}PY
)" || proc_rc=$?
  if [[ "${{proc_rc}}" -eq 3 ]]; then
    echo "[rocm-box] WARN: Active GPU workloads detected:" >&2
    echo "${{proc_report}}" >&2
    if [[ "${{ROCM_BOX_FORCE_PARTITION:-0}}" != "1" ]]; then
      echo "[rocm-box] Aborting unsafe SPX rollback. Stop running workloads or set ROCM_BOX_FORCE_PARTITION=1." >&2
      return 1
    fi
  elif [[ "${{proc_rc}}" -ne 0 ]]; then
    echo "[rocm-box] ERROR: Unable to verify GPU quiesce state (rc=${{proc_rc}})." >&2
    return 1
  fi
  return 0
}}

PART_STATE="$(check_partition_state)"
if [[ "${{PART_STATE}}" == "MATCH" ]]; then
  echo "[rocm-box] OK: Target GPU(s) already in SPX+NPS1."
else
  echo "[rocm-box] Verifying GPU quiesce state before SPX+NPS1 rollback..."
  check_gpu_quiesced
  echo "[rocm-box] Rolling back GPU(s) '${{GPU_SELECTOR}}' in safe decreasing order: NPS1 -> SPX..."
  run_privileged "${{AMD_SMI_BIN}}" set --gpu "${{GPU_SELECTOR}}" --memory-partition NPS1
  run_privileged "${{AMD_SMI_BIN}}" set --gpu "${{GPU_SELECTOR}}" --compute-partition SPX

  POST_STATE="$(check_partition_state)"
  if [[ "${{POST_STATE}}" != "MATCH" ]]; then
    echo "[rocm-box] ERROR: Post-rollback partition verification failed:" >&2
    echo "${{POST_STATE}}" >&2
    exit 1
  fi
fi

echo "[rocm-box] Polling KFD topology (${{KFD_TOPOLOGY_DIR}}) for ${{PHYSICAL_GPUS}} SPX GPU device(s)..."
DEADLINE=$((SECONDS + KFD_POLL_TIMEOUT_SEC))
while true; do
  COUNT=0
  if [[ -d "${{KFD_TOPOLOGY_DIR}}" ]]; then
    while IFS= read -r prop_file; do
      simd_count="$(awk '$1 == "simd_count" {{ print $2 }}' "${{prop_file}}")"
      render_minor="$(awk '$1 == "drm_render_minor" {{ print $2 }}' "${{prop_file}}")"
      if [[ -n "${{simd_count}}" && "${{simd_count}}" -gt 0 && -n "${{render_minor}}" && "${{render_minor}}" -gt 0 ]]; then
        COUNT=$((COUNT + 1))
      fi
    done < <(find "${{KFD_TOPOLOGY_DIR}}" -maxdepth 2 -name properties | sort -V)
  fi
  if [[ "${{COUNT}}" -eq "${{PHYSICAL_GPUS}}" ]]; then
    break
  fi
  if (( SECONDS >= DEADLINE )); then
    echo "[rocm-box] ERROR: KFD topology reported ${{COUNT}} logical GPU(s) after SPX rollback, expected ${{PHYSICAL_GPUS}}." >&2
    exit 1
  fi
  sleep 1
done

echo "[rocm-box] Rollback complete: ${{PHYSICAL_GPUS}} GPU(s) verified in SPX+NPS1."
"""


def _render_compose_yaml(config: HypervisorStackConfig, plan: PlanResult) -> str:
    """Render valid Docker Compose v2 YAML with isolation, IPC_LOCK, HF cache, healthcheck, and safe binding."""
    spec_by_id: dict[str, AiVmSpec] = {vm.vm_id: vm for vm in config.vms}
    services: dict[str, dict[str, Any]] = {}
    is_scale_out = plan.deployment_topology == "scale_out_node"

    for vm in plan.vms:
        spec = spec_by_id[vm.vm_id]
        if plan.isolation_mode == IsolationMode.HARD:
            prefix = _env_var_prefix(vm.vm_id)
            devices = ["/dev/kfd"] + [
                f"${{{prefix}_RENDER_DEV_{local_idx}:-/dev/dri/renderD{128 + logical_dev}}}"
                for local_idx, logical_dev in enumerate(vm.gpu_indices)
            ]
        else:
            devices = ["/dev/kfd", "/dev/dri"]

        env_map: dict[str, str] = dict(vm.env_vars)
        env_map["CUDA_VISIBLE_DEVICES"] = ""
        env_map["HF_HOME"] = "/var/cache/huggingface"
        env_map["HF_TOKEN"] = "${HF_TOKEN:-}"

        jit_dir = vm.env_vars["AITER_JIT_DIR"]
        svc: dict[str, Any] = {
            "image": plan.rocm_image,
            "container_name": f"rocm_box_{plan.stack_name}_{vm.vm_id}",
            "ipc": "host" if is_scale_out else "private",
        }
        # Only set shm_size when ipc is private (setting shm_size alongside ipc: host conflicts in Docker Compose).
        if not is_scale_out:
            svc["shm_size"] = "16g"

        svc.update(
            {
                "cap_add": ["IPC_LOCK", "SYS_PTRACE"],
                "security_opt": ["seccomp=unconfined"],
                "ulimits": {
                    "memlock": {
                        "soft": -1,
                        "hard": -1,
                    }
                },
                "group_add": ["${RENDER_GID:-109}", "${VIDEO_GID:-44}"],
                "devices": devices,
                "ports": [f"${{ROCM_BOX_BIND_HOST:-127.0.0.1}}:{spec.http_port}:{spec.http_port}"],
                "environment": env_map,
                "volumes": [
                    f"{jit_dir}:{jit_dir}",
                    "${HF_HOME:-/var/cache/huggingface}:/var/cache/huggingface",
                ],
                "command": list(vm.launch_command),
                "healthcheck": {
                    "test": [
                        "CMD-SHELL",
                        f"python3 -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:{spec.http_port}/health', timeout=3)\"",
                    ],
                    "interval": "30s",
                    "timeout": "10s",
                    "retries": 5,
                    "start_period": "120s",
                },
                "restart": "unless-stopped",
            }
        )
        services[vm.vm_id] = svc

    compose_doc: dict[str, Any] = {"services": services}
    part_label = f"{plan.partition.compute_mode.value}+{plan.partition.memory_mode.value}"
    header = (
        "# SPDX-License-Identifier: Apache-2.0\n"
        f"# Generated by rocm-magic-box for stack: {plan.stack_name} "
        f"({plan.sku.value} / {plan.gfx_arch.value})\n"
        f"# Topology: {plan.deployment_topology} | Partition: {part_label} | "
        f"Isolation: {plan.isolation_mode.value}\n"
        "# Run ./00_partition_amd_smi.sh first to configure amd-smi partitioning and\n"
        "# dynamically resolve KFD drm_render_minor devices and numeric RENDER_GID / VIDEO_GID.\n"
        "# Default port binding is 127.0.0.1; override ROCM_BOX_BIND_HOST (e.g. Tailscale IP) for mesh access.\n"
    )
    body = yaml.safe_dump(compose_doc, sort_keys=False)
    return header + body


def _render_island_script(plan: PlanResult, vm: VmPlanResult) -> str:
    """Render an executable bare-metal launch script exporting exact host-level GPU/slice indices."""
    bare_metal_env = dict(vm.env_vars)
    host_visible = ",".join(str(dev) for dev in vm.gpu_indices)
    bare_metal_env["ROCR_VISIBLE_DEVICES"] = host_visible
    bare_metal_env["HIP_VISIBLE_DEVICES"] = host_visible

    export_lines = "\n".join(
        f"export {key}={shlex.quote(value)}" for key, value in bare_metal_env.items()
    )
    jit_dir = shlex.quote(bare_metal_env["AITER_JIT_DIR"])
    cmd_str = shlex.join(vm.launch_command)

    return f"""#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Auto-generated bare-metal launch script for {plan.stack_name} :: {vm.vm_id} ({vm.name}, role={vm.role}, quant={vm.weight_dtype.value})
set -euo pipefail

unset CUDA_VISIBLE_DEVICES

mkdir -p {jit_dir}

{export_lines}

if command -v numactl >/dev/null 2>&1; then
  exec numactl --cpunodebind={vm.numa_node} --membind={vm.numa_node} {cmd_str}
else
  exec {cmd_str}
fi
"""


def emit_stack_artifacts(
    config: HypervisorStackConfig,
    plan: PlanResult,
    out_dir: Path,
    fmt: Literal["compose", "scripts", "all"] = "all",
    allow_degraded: bool = True,
) -> list[Path]:
    """Emit verified deployment artifacts (`plan.json`, partition & rollback scripts, compose, launch scripts)."""
    if not plan.feasible:
        error_summary = "; ".join(
            f"{d.code}: {d.message}" for d in plan.diagnostics if d.severity == Severity.ERROR
        )
        raise ValueError(
            f"Refusing to emit artifacts for infeasible plan '{plan.stack_name}': {error_summary}"
        )

    if plan.has_degraded_compute and not allow_degraded:
        raise ValueError(
            f"Plan '{plan.stack_name}' requires degraded software compute on {plan.sku.value} "
            f"({plan.gfx_arch.value}); set allow_degraded=True to emit anyway."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    emitted: list[Path] = []

    plan_json_path = out_dir / "plan.json"
    plan_json_path.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    emitted.append(plan_json_path)

    partition_script_path = out_dir / "00_partition_amd_smi.sh"
    _write_executable_script(partition_script_path, _render_partition_script(config, plan))
    emitted.append(partition_script_path)

    rollback_script_path = out_dir / "99_rollback_partition_spx.sh"
    _write_executable_script(rollback_script_path, _render_rollback_spx_script(plan))
    emitted.append(rollback_script_path)

    if fmt in ("compose", "all"):
        compose_path = out_dir / "docker-compose.yml"
        compose_path.write_text(_render_compose_yaml(config, plan), encoding="utf-8")
        emitted.append(compose_path)

    if fmt in ("scripts", "all"):
        for vm in plan.vms:
            script_path = out_dir / f"launch_{vm.vm_id}.sh"
            _write_executable_script(script_path, _render_island_script(plan, vm))
            emitted.append(script_path)

    return emitted
