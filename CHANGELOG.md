# Changelog

All notable changes to **rocm-magic-box** are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and repository release tags follow `v<major>.<minor>.<patch>-gate1`.

## [v0.1.2-gate1] - 2026-12-31

### Added
- **`rocm-box export-mesh` CLI (`src/rocm_box/planner/mesh_export.py`):** Exports validated AMD Instinct stacks as standalone `apiVersion: magic-box-mesh/v1` / `kind: MeshConfig` YAMLs (default) or reusable `schema_version: magic-box-node/v1` fragments (`--fragment`) conforming strictly to `magic-box-mesh/contracts/magic-box-node.v1.schema.json`.
- **Companion rollback script `99_rollback_partition_spx.sh`:** Emitted alongside `00_partition_amd_smi.sh` using direction-safe decreasing partition order (`--memory-partition NPS1` first, `--compute-partition SPX` second) with fail-closed `amd-smi process --json` quiesce verification and KFD topology polling.
- **Canonical cross-hypervisor schema classes (`schema.py`):** Promoted `HypervisorStackConfig`, `AiVmSpec` (`vm_id`), `QuantFormat` (`awq_int4`), `VmStatus`, and `VmPlanResult` as primary contracts while preserving backwards-compatible aliases (`Dual750BStackConfig`, `IslandSpec`, `WeightDType`, `IslandStatus`, `IslandPlanResult`, YAML `islands:`/`island_id:`), and added `"schema_version": "magic-box/v1"` + `"vms"` to `PlanResult` JSON output.
- **Fail-closed target verification in `PatchSpec` (`patch/registry.py`):** Added `expected_package`, `min_version`/`max_version`, `expected_params` (`inspect.signature`), `target_sha256`, and `compute_callable_sha256()` helper.
- **ISA-06 CDNA4 native MXFP4 verification (`verifier/isa_auditor.py`):** Enforces `mxfp4_cvt_ops > 0` (`v_cvt_scalef32_*_fp4`) on `gfx950` MXFP4 kernels and checks `sgpr_spill_count == 0` in `ISA-02`.
- **Tuned AITER CSV tables for BF16, AWQ, and shipped CPX presets:** Added `configs/aiter_csv/bf16_tuned_gemm.csv`, `w4a16_awq_tuned_gemm.csv`, and GQA/MoE shapes for `Llama-3.3-70B`, `gpt-oss-120b`, `Llama-Guard-3-8B`, and `BGE-M3`.
- **Supply-chain & CI security parity:** Added `.gitleaks.toml`, CI `concurrency`, `lint-security` job (`fetch-depth: 0`, `gitleaks/gitleaks-action@v3`, `uv lock --check`), SHA-256 Gate-1 attestation artifact (`reports/gate1_attestation.json`, 90-day retention), and Phase 2A-CPX multi-tenant + rollback drill in `docs/AMD_GATE2_RUNBOOK.md`.

### Changed
- **Unified YAML layout:** Moved `presets/single_mi300x_cpx_multitenant.yaml` and `presets/single_mi355x_cpx_multitenant.yaml` into `configs/stacks/` (aligned with `cuda-magic-box` and `nki-magic-box`).
- **AWQ quantization physics aligned across ecosystem:** Updated `AWQ_INT4` (`AWQ`) from `0.55` to `0.5625` B/param in both `BACKBONE_BYTES_PER_PARAM` and `ENGRAM_BYTES_PER_PARAM`.
- **HIP kernels parameterized for XCD partitioning:** Added explicit `num_xcds` parameter to `engram_hbm_gather.hip`, `glm_loop_fused_pass.hip`, and `cpu_parity_bridge.cpp` (supporting `SPX=8`, `DPX=4`, `QPX=2`, `CPX=1`) and added `blockDim.x <= 256` bounds guard protecting `__shared__ float s_wave_sq[4]`.
- **Hardened `docker/Dockerfile.rocm-offline`:** Pinned `public.ecr.aws/ubuntu/ubuntu:24.04` by SHA-256 digest, enforced `TARGETARCH=amd64`, verified `rocm.gpg.key` SHA-256 + GPG primary fingerprint prior to `gpg --dearmor`, pinned exact Gate-1 Python package versions, and switched runtime execution to non-root user `rocmbox` (`uid 10001`).

### Fixed
- **Mesh telemetry & model-ID contract (`calculator.py`):** Always emit `--enable-metrics` and `--served-model-name <workload.model_id>` in SGLang launch commands.
- **Static pool KV accounting & target context validation (`calculator.py`):** Removed phantom KV overstatement beyond `recommended_mem_fraction_static`, lifted artificial `0.88` weight clipping ceiling, removed `MXFP4` from `_FP8_SCALE_DTYPES` (MXFP4 uses E8M0 scales), added `KV_CONTEXT_INSUFFICIENT` validation against `target_context_tokens`, relaxed `numa_node` to `0..7` (EPYC NPS4), and validated `ep_size <= len(gpu_indices)` & `tp_size == len(gpu_indices)` when `not enable_dp_attention`.
- **Safe silicon partitioning (`emitter.py`):** Rewrote `00_partition_amd_smi.sh` to parse `amd-smi process --json` and `amd-smi partition --current --json` via `python3` (fail-closed, zero false positives on idle GPU headers, per-GPU drift detection, direction-aware compute/memory ordering), poll `/sys/class/kfd/kfd/topology/nodes` for exact logical device counts without blind fallback, and write `.env.rocm_box` relative to `SCRIPT_DIR`.
- **Bare-metal GPU collision & Compose hardening (`emitter.py`):** Fixed `launch_<vm_id>.sh` to always export host-level `gpu_indices`; removed conflicting `shm_size` under `ipc: host` (and used `ipc: private` + `shm_size: 16g` for CPX multi-tenant VMs); added `IPC_LOCK`, `HF_HOME` volume + `HF_TOKEN` passthrough, `/health` healthcheck, and `${ROCM_BOX_BIND_HOST:-127.0.0.1}` binding.
- **Doctor & Gate-2 runbook parity (`doctor.py`, `dual_750b_mi300x.yaml`):** Fixed `DOC-05` failure on `dual_750b_mi300x.yaml`, added real JSON parsing for `DOC-08` (`amd-smi metric --xgmi --json`), inspected all GPUs for partial partition drift, raised `DOC-02` default logical device cap to `64`, and fixed `DOC-06`/`DOC-07` handling for Triton and encoder (`bge-m3`) VMs.
- **CSV & ISA auditor bugs (`csv_auditor.py`, `isa_auditor.py`, `patch/registry.py`):** Fixed BF16/AWQ table routing and GQA `qkv_proj` math; fixed LDS occupancy floor rounding to `0` when `max_wg_per_cu >= 1`; fixed `existing.active` handle state reconciliation on already-wrapped targets.
- **Hygiene scanners (`scripts/anti_mockup_check.py`, `scripts/check_spdx.py`):** Expanded coverage to `docker/`, `configs/`, and `.github/` and removed stale `presets/` scan entries.

## [v0.1.1-gate1] - 2026-12-30

### Added
- GPU Hypervisor single-GPU and multi-GPU XCD partitioning (`SPX`, `DPX`, `QPX`, `CPX` + `NPS1`/`NPS2`/`NPS4`) for mixed-quantization multi-tenant AI VMs (`MXFP4`, `FP8-FNUZ`, `FP8-OCP`, `BF16`, `AWQ`).
- Single-GPU CPX+NPS4 multi-tenant presets for MI300X (`gfx942`) and MI355X (`gfx950`), XCD partition drift checks in `rocm-box doctor`, and CLI E2E test coverage.

## [v0.1.0-gate1] - 2026-12-29

### Added
- Initial Gate-1 release: CPU-only ROCm 7.2.4 LLVM offline cross-compilation of `engram_hbm_gather.hip` and `glm_loop_fused_pass.hip` to `gfx942` & `gfx950` `.hsaco`, static AMDHSA ISA auditor (`ISA-01`..`ISA-05`) with negative `ISA-02` spill trap, single-source C++20 host parity bridge (`librmb_cpu_parity`), Dual-750B 4+4 planner & emitter, AITER CSV/log fallback guard, reversible surgical patch kill-switch, and Gate-2 bare-metal runbook.
