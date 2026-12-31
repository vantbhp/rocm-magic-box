# rocm-magic-box

[![Gate-1 Offline ROCm CI](https://github.com/vantbhp/rocm-magic-box/actions/workflows/gate1.yml/badge.svg)](https://github.com/vantbhp/rocm-magic-box/actions/workflows/gate1.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Stage: v0.1.2-gate1](https://img.shields.io/badge/Stage-v0.1.2--gate1-2E7D32.svg)](CHANGELOG.md)

**VMware for AI Inference — GPU Hypervisor for Mixed-Quantization Multi-Model Serving on AMD Instinct (MI300X / MI325X / MI355X).**

`rocm-magic-box` treats every 8-XCD AMD Instinct card (`gfx942` CDNA 3 and `gfx950` CDNA 4) as a hardware-partitionable AI inference hypervisor using an **80/20 Surgical Override** architecture over upstream **SGLang + AMD AITER + HIP Graph**. It powers Flamo's multi-model agentic inference across open-weight and domain-tuned models in two flagship deployment modes — **Scale-Out Node (`SPX` Dual-750B 4+4)** and **Single-GPU Multi-Tenant (`CPX/QPX` mixed-quantization AI VMs)** — backed by deterministic HBM/XCD admission planning, hard `amd-smi` + Docker isolation emission, `magic-box-mesh/v1` fleet export (`rocm-box export-mesh`), AITER silent-fallback detection, reversible SGLang surgical patches, and CPU-only ROCm 7.2.4 Gate-1 offline `.hsaco` verification.

---

## Two Flagship Hypervisor Modes

| Dimension | Mode 1: Scale-Out Node (`SPX` Dual-750B 4+4) | Mode 2: Single-GPU Multi-Tenant (`CPX / QPX`) |
| --- | --- | --- |
| **Target Hardware** | 8× AMD Instinct MI300X / MI325X / MI355X (`1,536–2,304 GiB` HBM) | 1× AMD Instinct MI300X (`192 GiB`) or MI355X (`288 GiB`) |
| **XCD Partitioning** | `SPX+NPS1` (1 logical GPU / card, 8 XCDs unified, 2 isolated 4-GPU $K_4$ xGMI islands) | `CPX+NPS4` (8 logical slices / card, 1 XCD/slice, hard MIG-equivalent isolation) or `QPX+NPS4` (4 slices, 2 XCDs/slice) / `DPX` (2 slices) |
| **Mixed Quantization** | Island A (`MXFP4` / `FP8`) + Island B (`MXFP4` / `FP8`) co-hosted with 0 cross-island xGMI links | Simultaneous `MXFP4` + `BF16` + `FP8-OCP` (MI355X) or `FP8-FNUZ` + `BF16` (MI300X) + `AWQ_INT4` AI VMs on one card |
| **Workload Example** | DeepSeek-V4.1-Flash (`~763B` + Engram) + GLM-5.4 (`754B` Loop Transformer) | Primary LLM (`4` slices) + Multilingual Embedding (`1` slice) + Policy Guardrail (`1` slice) + `2` burst slices |
| **Verified Presets** | [`configs/stacks/dual_750b_mi355x.yaml`](configs/stacks/dual_750b_mi355x.yaml), [`dual_750b_mi325x.yaml`](configs/stacks/dual_750b_mi325x.yaml), [`dual_750b_mi300x.yaml`](configs/stacks/dual_750b_mi300x.yaml) | [`configs/stacks/single_mi300x_cpx_multitenant.yaml`](configs/stacks/single_mi300x_cpx_multitenant.yaml), [`configs/stacks/single_mi355x_cpx_multitenant.yaml`](configs/stacks/single_mi355x_cpx_multitenant.yaml) |

---

## Verification Boundary

We enforce strict empirical separation between offline toolchain verification and bare-metal GPU telemetry. **Zero unmeasured `tok/s`, TTFT, TPOT, or speedup multiples are claimed prior to Gate 2 / Gate 3 physical silicon execution.**

| Verification Gate | Environment | Status | What Is Verified |
| --- | --- | --- | --- |
| **Gate 1 — Offline ROCm CI** | CPU-only Docker (`ROCm 7.2.4` LLVM, zero `/dev/kfd`) on GitHub Actions | **Verified (`v0.1.2-gate1`)** | Real `amdclang++` compilation of HIP kernels to `gfx942` & `gfx950` `.hsaco`; AMDHSA ELF note & disassembly ISA audit (`ISA-01`..`ISA-06`, zero VGPR/SGPR spills, zero flat loads, native `gfx950` `v_cvt_scalef32_*_fp4`); negative `ISA-02` spill-trap self-test; single-source C++20 shared-library math parity (`librmb_cpu_parity.so`); SPX/DPX/QPX/CPX GPU Hypervisor planner, emitter & SPX rollback; `magic-box-mesh/v1` export; XCD partition drift & xGMI JSON doctor; AITER CSV + log fallback guard; CLI E2E; `ruff`, `mypy --strict`, `gitleaks`, `uv lock --check`, SPDX & anti-mockup gates |
| **Gate 2 — Bare-Metal Validation** | `$100` AMD Developer Cloud (`1×` & `8×` MI300X `gfx942`) | **Pending** ([Runbook](docs/AMD_GATE2_RUNBOOK.md)) | Physical `.hsaco` execution vs `librmb_cpu_parity.so`, `rocprofv3` hardware counters, HIP Graph capture/replay, `amd-smi` `CPX+NPS4` / `SPX+NPS1` partition & rollback transitions, 4+4 `rccl-tests` isolation, SGLang `--load-format dummy` and real checkpoint telemetry |
| **Gate 3 — Production CDNA 4 Target** | `$10,000` AMD AI Start-Up Program (`8×` MI355X `gfx950`) | **Target** (CDNA 4 Commercial Track) | Native hardware MXFP4 (`__builtin_amdgcn_cvt_scalef32_pk_f32_fp4`) and native OCP E4M3 FP8 Dual-750B & CPX multi-tenant serving telemetry with upstream AITER tuned-shape CSV contributions |

---

## AMD Instinct XCD Partitioning & HBM Matrix

All AMD Instinct capacities below match official hardware profiles in [`src/rocm_box/hardware/profiles.py`](src/rocm_box/hardware/profiles.py), reported in **binary GiB** (`amd-smi` / `hipMemGetInfo`; `1 GiB = 1.073741824 GB` decimal).

| SKU | Arch | Full GPU (`SPX`, 8 XCD) | `DPX` (2×4 XCD) | `QPX` (4×2 XCD) | `CPX` (8×1 XCD) | 4-GPU Island (`SPX`) | Native FP8 | Native MXFP4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **AMD Instinct MI300X** | `gfx942` (CDNA 3) | 192.0 GiB | 96.0 GiB | 48.0 GiB | 24.0 GiB | 768.0 GiB | `fp8_fnuz` | No (SW unpack / blocked if native required) |
| **AMD Instinct MI325X** | `gfx942` (CDNA 3) | 256.0 GiB | 128.0 GiB | 64.0 GiB | 32.0 GiB | 1,024.0 GiB | `fp8_fnuz` | No (SW unpack / blocked if native required) |
| **AMD Instinct MI350X** | `gfx950` (CDNA 4) | 288.0 GiB | 144.0 GiB | 72.0 GiB | 36.0 GiB | 1,152.0 GiB | `fp8_ocp` | Yes (Hardware MFMA + `cvt_scalef32`) |
| **AMD Instinct MI355X** | `gfx950` (CDNA 4) | 288.0 GiB | 144.0 GiB | 72.0 GiB | 36.0 GiB | 1,152.0 GiB | `fp8_ocp` | Yes (Hardware MFMA + `cvt_scalef32`) |

*Reference published capacity baselines tracked in `profiles.py`: 8× HGX H200 (`141.0 GiB/GPU`, `564.0 GiB/4-GPU island`, no native MXFP4) and 8× HGX B200 (`180.0 GiB/GPU`, `720.0 GiB/4-GPU island`, native MXFP4).*

---

## Quick Start

Install locally in a Python 3.11+ environment:

```bash
pip install -e ".[dev]"
```

Run both flagship hypervisor workflows and `magic-box-mesh` export:

```bash
# Mode 1: Scale-Out Node (SPX+NPS1 Dual-750B 4+4)
rocm-box plan configs/stacks/dual_750b_mi355x.yaml --strict
rocm-box emit configs/stacks/dual_750b_mi355x.yaml --out-dir ./deploy_mi355x --format all

# Mode 2: Single-GPU Multi-Tenant (CPX+NPS4 Mixed-Quantization AI VMs)
rocm-box plan configs/stacks/single_mi300x_cpx_multitenant.yaml --strict
rocm-box plan configs/stacks/single_mi355x_cpx_multitenant.yaml --strict
rocm-box emit configs/stacks/single_mi355x_cpx_multitenant.yaml --out-dir ./deploy_cpx_mi355x --format all

# Export standalone magic-box-mesh/v1 YAML (or --fragment for magic-box-node/v1)
rocm-box export-mesh configs/stacks/dual_750b_mi355x.yaml --node-id amd-mi355x-01 --tailscale-ip 100.64.20.1
rocm-box export-mesh configs/stacks/single_mi355x_cpx_multitenant.yaml --cost-tier economy --fragment

# Verify hardware quantization guard (blocks MI355X native MXFP4 + FP8-OCP preset on MI300X)
rocm-box plan configs/stacks/single_mi355x_cpx_multitenant.yaml --sku MI300X

# Detect host XCD partition drift (e.g. card in SPX+NPS1 when plan requires CPX+NPS4)
rocm-box doctor --mock-topology mi355x \
  --stack configs/stacks/single_mi355x_cpx_multitenant.yaml \
  --current-partition SPX+NPS1

# Guard against silent AITER -> Triton/PyTorch fallbacks (CSV shapes + runtime logs)
rocm-box check-fallback \
  --stack configs/stacks/dual_750b_mi355x.yaml \
  --aiter-csv-dir configs/aiter_csv \
  --batch-sizes 1,2,4,8,16,32,64,128 \
  --strict
```

---

## Gate-1 Offline Verification (CPU-Only ROCm 7.2.4 Docker)

Reproduce the exact GitHub Actions Gate-1 pipeline on any `linux/amd64` host (no AMD GPU or `/dev/kfd` required):

```bash
docker build \
  --platform linux/amd64 \
  -f docker/Dockerfile.rocm-offline \
  -t rocm-magic-box:rocm-offline \
  .

mkdir -p build reports
docker run --rm --platform linux/amd64 \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -v "$(pwd):/workspace" \
  -w /workspace \
  rocm-magic-box:rocm-offline \
  bash ./scripts/run_gate1.sh
```

The runner emits deterministic verification artifacts under `reports/` (`gate1_report.json`, `gate1_summary.md`, `gate1_attestation.json`, `pytest_junit.xml`, `isa_audit_*.json`) and `build/` (`*.hsaco`, `*.asm`, `*.notes.txt`, `librmb_cpu_parity.so`).

---

## Magic Box GPU Hypervisor Ecosystem

`rocm-magic-box` is part of the cross-accelerator **Magic Box** clean-room inference hypervisor family sharing unified `magic-box-node/v1` wire contracts and offline Gate-1 verification discipline across hardware vendors:

| Repository | Target Accelerator / Layer | Core Stack |
| --- | --- | --- |
| [**`magic-box-mesh`**](https://github.com/vantbhp/magic-box-mesh) | Fleet L7 Control Plane (`vCenter + NSX LB`) | Go OpenAI/Anthropic Router + KV Prefix Affinity + Circuit Breaker + Tailnet |
| [**`rocm-magic-box`**](https://github.com/vantbhp/rocm-magic-box) *(this repo)* | AMD Instinct `MI300X` / `MI325X` (`gfx942`) & `MI350X` / `MI355X` (`gfx950`) | SGLang + AITER + HIP + XCD (`SPX/DPX/QPX/CPX`) |
| [**`cuda-magic-box`**](https://github.com/vantbhp/cuda-magic-box) | NVIDIA Hopper / Blackwell (`H100` / `H200` / `B200` / `B300`) | SGLang + CUDA + MIG / MPS Multi-Tenant Hypervisor |
| [**`nki-magic-box`**](https://github.com/vantbhp/nki-magic-box) | AWS Trainium (`trn1` / `trn2` / `trn3`) | NKI + 2D Torus Planner + `neuronx-cc` `.neff` CI |
| [**`tpu-magic-box`**](https://github.com/vantbhp/tpu-magic-box) | Google Cloud TPU | JAX / Pallas Backend |

---

## License, Trademark & Independent Project Disclaimer

Licensed under the [Apache License, Version 2.0](LICENSE) (see [NOTICE](NOTICE)).

- **Trademark Notice:** AMD, the AMD Arrow logo, Instinct, ROCm, CDNA, Infinity Fabric, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this repository are for identification purposes only and may be trademarks of their respective companies.
- **Independent Project Disclaimer:** `rocm-magic-box` is an independent open-source project maintained by the Flamo / `rocm-magic-box` contributors and is **not affiliated with, endorsed by, or certified by Advanced Micro Devices, Inc.**
