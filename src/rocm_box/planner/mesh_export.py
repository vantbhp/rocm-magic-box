# SPDX-License-Identifier: Apache-2.0
"""Export validated `rocm-magic-box` stacks as `magic-box-mesh/v1` or `magic-box-node/v1` YAML."""

from __future__ import annotations

import ipaddress
import re
from pathlib import Path
from typing import Any, Literal

import yaml

from rocm_box import __version__
from rocm_box.hardware.profiles import HardwareProfile, get_hardware_profile
from rocm_box.planner.calculator import effective_workload_fp8_format, plan_stack
from rocm_box.planner.schema import (
    AcceleratorSKU,
    AiVmSpec,
    ComputePartitionMode,
    Fp8Format,
    HypervisorStackConfig,
    PlanResult,
    QuantFormat,
)

CostTier = Literal["spot_burst", "economy", "workhorse", "flagship"]
VALID_COST_TIERS: frozenset[str] = frozenset({"spot_burst", "economy", "workhorse", "flagship"})

_SLUG_INVALID_RE = re.compile(r"[^a-z0-9._-]+")
_TAILSCALE_CGNAT = ipaddress.ip_network("100.64.0.0/10")


def _to_slug(raw: str, *, max_len: int = 64) -> str:
    """Normalize a name/identifier into a `magic-box-mesh` slug matching `^[a-z0-9][a-z0-9._-]{0,63}$`."""
    lowered = raw.strip().lower().replace("_", "-").replace("/", "-").replace(" ", "-")
    cleaned = _SLUG_INVALID_RE.sub("-", lowered)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip(".-")
    if not cleaned:
        return "node"
    if not cleaned[0].isalnum():
        cleaned = f"n-{cleaned}"
    return cleaned[:max_len].rstrip(".-") or "node"


def _map_mesh_quant_dtype(
    vm: AiVmSpec,
    profile: HardwareProfile,
) -> tuple[str, bool]:
    """Map ROCm QuantFormat to canonical `magic-box-node/v1` dtype and `require_native_quant`."""
    dtype = vm.workload.weight_dtype
    if dtype == QuantFormat.BF16:
        return ("bf16", True)
    if dtype in (QuantFormat.AWQ_INT4, QuantFormat.INT4):
        return ("awq_int4", False)
    if dtype == QuantFormat.MXFP4:
        return ("mxfp4", bool(profile.native_mxfp4))
    if dtype == QuantFormat.MXFP8:
        return ("mxfp8", bool(profile.native_mxfp4))
    if dtype == QuantFormat.FP8_FNUZ:
        return ("fp8_fnuz", profile.native_fp8_format == Fp8Format.FNUZ_E4M3)
    if dtype == QuantFormat.FP8_OCP:
        return ("fp8_ocp", profile.native_fp8_format == Fp8Format.OCP_E4M3)

    # Generic QuantFormat.FP8 -> resolve via effective FP8 format (fnuz vs ocp)
    eff_fmt = effective_workload_fp8_format(vm)
    if eff_fmt == Fp8Format.FNUZ_E4M3:
        return ("fp8_fnuz", profile.native_fp8_format == Fp8Format.FNUZ_E4M3)
    return ("fp8_ocp", profile.native_fp8_format == Fp8Format.OCP_E4M3)


def _build_hardware_slice(
    vm: AiVmSpec,
    plan: PlanResult,
) -> dict[str, Any]:
    """Build a `magic-box-mesh` compliant `hardware_slice` object for SPX/DPX/QPX/CPX."""
    comp = plan.partition.compute_mode
    mem = plan.partition.memory_mode
    kind = f"amd_{comp.value.lower()}"

    if comp == ComputePartitionMode.SPX:
        return {
            "kind": kind,
            "gpu_indices": list(vm.gpu_indices),
            "numa_node": vm.numa_node,
            "compute_mode": comp.value,
            "memory_mode": mem.value,
        }

    parts = plan.partition.compute_partitions
    phys_gpus = sorted({dev // parts for dev in vm.gpu_indices})
    xcd_slices = sorted({dev % parts for dev in vm.gpu_indices})
    return {
        "kind": kind,
        "gpu_indices": phys_gpus,
        "numa_node": vm.numa_node,
        "compute_mode": comp.value,
        "memory_mode": mem.value,
        "xcd_slice_indices": xcd_slices,
    }


def _network_section_for_ip(tailscale_ip: str) -> dict[str, Any]:
    """Build a MESH-GUARD-10 compliant `network:` section matching the target node IP."""
    try:
        addr = ipaddress.ip_address(tailscale_ip)
    except ValueError as exc:
        raise ValueError(f"Invalid --tailscale-ip address {tailscale_ip!r}: {exc}") from exc

    if addr.is_loopback:
        return {
            "mode": "loopback_mock",
            "listen_data_plane": "127.0.0.1:8080",
            "listen_admin": "127.0.0.1:9090",
            "require_private_bind": True,
            "allow_public_bind": False,
            "allowed_cidrs": ["127.0.0.0/8"],
            "auth": {
                "data_plane_bearer_env": "MESH_API_KEY",
                "admin_bearer_env": "MESH_ADMIN_TOKEN",
            },
        }

    if isinstance(addr, ipaddress.IPv4Address) and addr in _TAILSCALE_CGNAT:
        return {
            "mode": "tailscale",
            "listen_data_plane": "100.64.0.10:8080",
            "listen_admin": "127.0.0.1:9090",
            "require_private_bind": True,
            "allow_public_bind": False,
            "allowed_cidrs": ["100.64.0.0/10", "127.0.0.0/8"],
            "tailscale": {
                "tailnet_cidr": "100.64.0.0/10",
                "magic_dns_suffix": "flamo.ts.net",
                "router_acl_tag": "tag:magic-box-mesh",
                "worker_acl_tag": "tag:magic-box-worker",
                "enforce_acl_tags": True,
                "use_tailscale_ssh": True,
            },
            "ssh": {
                "default_user": "ubuntu",
                "port": 22,
                "identity_file_env": "MAGIC_BOX_SSH_KEY",
                "strict_host_key": "accept-new",
            },
            "auth": {
                "data_plane_bearer_env": "MESH_API_KEY",
                "admin_bearer_env": "MESH_ADMIN_TOKEN",
            },
        }

    if addr.is_private and not addr.is_link_local:
        return {
            "mode": "lan_private",
            "listen_data_plane": "127.0.0.1:8080",
            "listen_admin": "127.0.0.1:9090",
            "require_private_bind": True,
            "allow_public_bind": False,
            "allowed_cidrs": [
                "10.0.0.0/8",
                "172.16.0.0/12",
                "192.168.0.0/16",
                "127.0.0.0/8",
            ],
            "ssh": {
                "default_user": "ubuntu",
                "port": 22,
                "identity_file_env": "MAGIC_BOX_SSH_KEY",
                "strict_host_key": "accept-new",
            },
            "auth": {
                "data_plane_bearer_env": "MESH_API_KEY",
                "admin_bearer_env": "MESH_ADMIN_TOKEN",
            },
        }

    raise ValueError(
        f"Refusing non-private or link-local --tailscale-ip {tailscale_ip!r}; "
        "use a Tailnet CGNAT (100.64.0.0/10), RFC1918, or loopback IP."
    )


def _format_stack_ref(stack_path: Path | None, config: HypervisorStackConfig) -> str:
    if stack_path is None:
        return f"rocm-magic-box/configs/stacks/{config.stack_name}.yaml"
    posix = stack_path.as_posix()
    marker = "configs/stacks/"
    idx = posix.find(marker)
    if idx >= 0:
        return f"rocm-magic-box/{posix[idx:]}"
    return f"rocm-magic-box/configs/stacks/{stack_path.name}"


def build_mesh_export_payload(
    config: HypervisorStackConfig,
    *,
    plan: PlanResult | None = None,
    sku_override: AcceleratorSKU | str | None = None,
    node_id: str | None = None,
    tailscale_ip: str = "100.64.20.1",
    cost_tier: str = "workhorse",
    fragment: bool = False,
    stack_path: Path | None = None,
    provider: str = "amd_dev_cloud",
    region: str = "amd-us-central",
) -> dict[str, Any]:
    """Build a standalone `magic-box-mesh/v1` MeshConfig or `magic-box-node/v1` fragment dict."""
    norm_cost = cost_tier.strip().lower()
    if norm_cost not in VALID_COST_TIERS:
        valid = ", ".join(sorted(VALID_COST_TIERS))
        raise ValueError(f"Unsupported cost_tier {cost_tier!r}; expected one of: {valid}.")

    resolved_plan = plan if plan is not None else plan_stack(config, sku_override=sku_override)
    if not resolved_plan.feasible:
        raise ValueError(
            f"Refusing to export mesh config for infeasible stack '{resolved_plan.stack_name}' "
            f"on {resolved_plan.sku.value}."
        )

    profile = get_hardware_profile(resolved_plan.sku)
    resolved_node_id = _to_slug(
        node_id
        if node_id is not None and node_id.strip()
        else f"amd-{resolved_plan.sku.value.lower()}-{resolved_plan.partition.compute_mode.value.lower()}-01"
    )
    domain_id = _to_slug(f"fabric-{resolved_node_id}")
    interconnect_kind = "xgmi_k4" if resolved_plan.physical_gpus > 1 else "local_pcie"
    part_label = (
        f"{resolved_plan.partition.compute_mode.value}+{resolved_plan.partition.memory_mode.value}"
    )

    fabric_domains: list[dict[str, Any]] = [
        {
            "domain_id": domain_id,
            "vendor": "amd",
            "interconnect_kind": interconnect_kind,
            "collective_stack": "rccl",
            "scope": "intra_node",
            "node_ids": [resolved_node_id],
        }
    ]

    nodes: list[dict[str, Any]] = [
        {
            "node_id": resolved_node_id,
            "display_name": (
                f"AMD Instinct {resolved_plan.physical_gpus}x {resolved_plan.sku.value} "
                f"({part_label} {resolved_plan.stack_name})"
            ),
            "provider": provider,
            "region": region,
            "vendor": "amd",
            "sku": resolved_plan.sku.value,
            "arch": resolved_plan.gfx_arch.value,
            "device_count": resolved_plan.physical_gpus,
            "hbm_gib_per_device": profile.hbm_gib_per_gpu,
            "fabric_domain_id": domain_id,
            "tailscale_ip": tailscale_ip,
            "ssh_host": f"{resolved_node_id}.flamo.ts.net",
            "hypervisor": {
                "kind": "rocm-magic-box",
                "stack_config_ref": _format_stack_ref(stack_path, config),
                "partition_summary": (
                    f"{part_label}_{resolved_plan.total_logical_devices}x"
                    f"{int(round(resolved_plan.slice_hbm_gib))}GiB"
                ),
            },
            "cost": {
                "cost_tier": norm_cost,
                "hourly_usd": None,
                "pricing_source": "unpriced",
            },
        }
    ]

    spec_by_id: dict[str, AiVmSpec] = {vm.vm_id: vm for vm in config.vms}
    pools: list[dict[str, Any]] = []
    models_by_id: dict[str, dict[str, Any]] = {}

    for vm_plan in resolved_plan.vms:
        spec = spec_by_id[vm_plan.vm_id]
        mesh_dtype, require_native = _map_mesh_quant_dtype(spec, profile)
        model_slug = _to_slug(spec.workload.model_id)
        pool_id = _to_slug(f"pool-{vm_plan.vm_id}-{resolved_node_id}")
        slice_id = _to_slug(f"{resolved_node_id}-{vm_plan.vm_id}")
        patch_mode = "surgical" if spec.use_patch else "vanilla"
        role = spec.role if spec.role != "canary_surgical" else "llm"

        slice_obj: dict[str, Any] = {
            "slice_id": slice_id,
            "node_id": resolved_node_id,
            "hypervisor_ref_id": vm_plan.vm_id,
            "endpoint": f"http://{tailscale_ip}:{spec.http_port}",
            "health_path": "/health",
            "metrics_path": "/metrics",
            "telemetry_adapter": "sglang_prometheus",
            "hbm_budget_gib": round(vm_plan.total_hbm_gib, 2),
            "max_context_tokens": spec.workload.target_context_tokens,
            "use_patch": bool(spec.use_patch),
            "parallelism": {
                "tp": spec.tp_size,
                "pp": 1,
                "ep": spec.ep_size,
                "dp": 1,
            },
            "hardware_slice": _build_hardware_slice(spec, resolved_plan),
        }

        pool_obj: dict[str, Any] = {
            "pool_id": pool_id,
            "display_name": f"{vm_plan.name} ({resolved_plan.sku.value} {vm_plan.vm_id})",
            "model_id": model_slug,
            "upstream_model_id": spec.workload.model_id,
            "hf_repo": spec.workload.hf_repo,
            "role": role,
            "sla_tier": "realtime",
            "vendor": "amd",
            "fabric_domain_id": domain_id,
            "weight_dtype": mesh_dtype,
            "require_native_quant": require_native,
            "engine": "sglang",
            "patch_mode": patch_mode,
            "patch_env_var": "ROCM_BOX_USE_PATCH",
            "cost_tier": norm_cost,
            "priority": 10,
            "slices": [slice_obj],
        }
        pools.append(pool_obj)

        if model_slug not in models_by_id:
            if role == "embedding":
                capabilities = ["embeddings"]
                api_protocols = ["openai_embeddings"]
            elif role == "guardrail":
                capabilities = ["guardrail"]
                api_protocols = ["openai_chat"]
            else:
                capabilities = ["chat", "reasoning", "coding", "tools"]
                api_protocols = ["openai_chat", "openai_completions", "anthropic_messages"]

            aliases: list[str] = []
            if spec.workload.model_id != model_slug:
                aliases.append(spec.workload.model_id)
            if spec.workload.hf_repo not in aliases and spec.workload.hf_repo != model_slug:
                aliases.append(spec.workload.hf_repo)

            models_by_id[model_slug] = {
                "model_id": model_slug,
                "display_name": vm_plan.name,
                "aliases": aliases,
                "capabilities": capabilities,
                "default_sla_tier": "realtime",
                "pool_ids": [pool_id],
                "api_protocols": api_protocols,
            }
        else:
            models_by_id[model_slug]["pool_ids"].append(pool_id)

    models = list(models_by_id.values())

    if fragment:
        return {
            "schema_version": "magic-box-node/v1",
            "fabric_domains": fabric_domains,
            "nodes": nodes,
            "pools": pools,
            "models": models,
        }

    # Validate network section (raises on public/link-local IP)
    network = _network_section_for_ip(tailscale_ip)
    stack_slug = _to_slug(resolved_plan.stack_name)
    cluster_slug = _to_slug(f"{resolved_plan.stack_name}-mesh")

    return {
        "apiVersion": "magic-box-mesh/v1",
        "kind": "MeshConfig",
        "metadata": {
            "name": stack_slug,
            "cluster_id": cluster_slug,
            "environment": "staging",
            "preset": stack_slug,
            "owner": "rocm-magic-box",
            "revision": f"v{__version__}-gate1",
            "labels": {
                "hypervisor": "rocm-magic-box",
                "sku": resolved_plan.sku.value.lower(),
                "partition": part_label.lower(),
            },
        },
        "network": network,
        "routing": {
            "algorithm": "composite_kv_queue_cost",
            "weights": {
                "w_cache": 0.35,
                "w_queue": 0.55,
                "w_cost": 0.10,
            },
            "sla_tier_weight_overrides": {
                "realtime": {"w_cache": 0.40, "w_queue": 0.55, "w_cost": 0.05},
                "standard": {"w_cache": 0.35, "w_queue": 0.50, "w_cost": 0.15},
                "batch": {"w_cache": 0.15, "w_queue": 0.40, "w_cost": 0.45},
            },
            "normalization": {
                "prefix_block_bytes": 128,
                "prefix_max_blocks": 256,
                "prefix_min_blocks": 1,
                "prefix_cache_capacity": 65536,
                "prefix_cache_ttl_sec": 300,
                "max_queue_ref": 16,
                "kv_soft_cap": 0.80,
                "kv_hard_cap": 0.95,
                "epsilon_tie_band": 0.02,
                "cost_tier_scores": {
                    "spot_burst": 0.15,
                    "economy": 0.35,
                    "workhorse": 0.65,
                    "flagship": 1.00,
                },
            },
            "sticky_session_header": "X-MagicBox-Session-ID",
            "vendor_pin_header": "X-MagicBox-Vendor",
            "allow_cross_vendor_l7_fallback": True,
            "max_request_body_bytes": 16777216,
            "max_pre_first_byte_retries": 2,
            "upstream_connect_timeout_ms": 2000,
            "upstream_response_header_timeout_ms": 15000,
            "downstream_write_timeout_ms": 15000,
            "shutdown_drain_timeout_ms": 30000,
        },
        "telemetry": {
            "enabled": True,
            "scrape_interval_ms": 500,
            "scrape_timeout_ms": 300,
            "stale_after_ms": 1500,
            "concurrency_limit": 32,
            "max_scrape_body_bytes": 4194304,
        },
        "circuit_breaker": {
            "enabled": True,
            "ttft_timeout_ms": 15000,
            "max_tbt_stall_ms": 5000,
            "consecutive_stalls_to_trip": 2,
            "consecutive_5xx_to_trip": 3,
            "window_sec": 30,
            "min_window_samples": 5,
            "zombie_rate_threshold": 0.50,
            "open_cooldown_ms": 30000,
            "max_cooldown_ms": 120000,
            "half_open_max_probes": 1,
            "half_open_probe": {
                "enabled": True,
                "endpoint_path": "/v1/chat/completions",
                "prompt": "ping",
                "max_tokens": 4,
                "probe_timeout_ms": 5000,
                "success_threshold": 2,
            },
            "eject_scope": "slice",
            "no_healthy_backends_mode": "fail_closed",
        },
        "canary": {
            "enabled": False,
            "header_override": "X-MagicBox-Canary",
            "max_concurrent_shadow": 16,
            "experiments": [],
        },
        "fabric_domains": fabric_domains,
        "nodes": nodes,
        "pools": pools,
        "models": models,
    }


def render_mesh_export_yaml(
    config: HypervisorStackConfig,
    *,
    plan: PlanResult | None = None,
    sku_override: AcceleratorSKU | str | None = None,
    node_id: str | None = None,
    tailscale_ip: str = "100.64.20.1",
    cost_tier: str = "workhorse",
    fragment: bool = False,
    stack_path: Path | None = None,
) -> str:
    """Render deterministic YAML string with SPDX header for `rocm-box export-mesh`."""
    payload = build_mesh_export_payload(
        config,
        plan=plan,
        sku_override=sku_override,
        node_id=node_id,
        tailscale_ip=tailscale_ip,
        cost_tier=cost_tier,
        fragment=fragment,
        stack_path=stack_path,
    )
    kind_label = "magic-box-node/v1 fragment" if fragment else "magic-box-mesh/v1 MeshConfig"
    header = (
        "# SPDX-License-Identifier: Apache-2.0\n"
        f"# Exported by rocm-magic-box v{__version__} ({kind_label})\n"
        f"# Source stack: {config.stack_name}\n"
    )
    return header + yaml.safe_dump(payload, sort_keys=False)


__all__ = [
    "CostTier",
    "VALID_COST_TIERS",
    "build_mesh_export_payload",
    "render_mesh_export_yaml",
]
