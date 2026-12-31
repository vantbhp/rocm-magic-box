# rocm-magic-box

[![Gate-1 Offline ROCm CI](https://github.com/vantbhp/rocm-magic-box/actions/workflows/gate1.yml/badge.svg)](https://github.com/vantbhp/rocm-magic-box/actions/workflows/gate1.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Stage: v0.1.0-gate1](https://img.shields.io/badge/Stage-v0.1.0--gate1-2E7D32.svg)](docs/AMD_GATE2_RUNBOOK.md)

**Multi-model agentic inference toolkit for AMD Instinct (`gfx942` CDNA 3 and `gfx950` CDNA 4) powering Flamo.**

`rocm-magic-box` applies an **80/20 Surgical Override** architecture over upstream **SGLang + AMD AITER + HIP Graph**: rather than forking or rewriting a full serving engine, it provides deterministic 4+4 XCD topology planning, strict HBM/KV/xGMI isolation manifest generation, static AITER CSV and runtime log fallback guards, reversible SGLang surgical patch tooling, and offline-verified HIP kernels for conditional memory (Engram HBM gather) and looped recursive Transformer passes across open-weight and domain-tuned models.

---

## Verification Boundary

We enforce strict empirical separation between offline toolchain verification and bare-metal GPU telemetry. **Zero unmeasured `tok/s`, TTFT, TPOT, or speedup multiples are claimed prior to Gate 2 / Gate 3 physical silicon execution.**

| Verification Gate | Environment | Status | What Is Verified |
| --- | --- | --- | --- |
| **Gate 1 — Offline ROCm CI** | CPU-only Docker (`ROCm 7.2.4` LLVM, zero `/dev/kfd`) on GitHub Actions | **Verified (`v0.1.0-gate1`)** | Real `amdclang++` compilation of HIP kernels to `gfx942` & `gfx950` `.hsaco`; AMDHSA ELF note & disassembly ISA audit (VGPR/AGPR/SGPR/LDS/Scratch/VecLoad); negative `ISA-02` spill-trap self-test; single-source C++20 shared-library math parity (`librmb_cpu_parity.so`); Dual-750B HBM/KV/xGMI planner & emitter; AITER CSV + log fallback guard; mock-topology doctor; CLI E2E; `ruff`, `mypy --strict`, SPDX & anti-mockup gates |
| **Gate 2 — Bare-Metal Validation** | `$100` AMD Developer Cloud (`1×` & `8×` MI300X `gfx942`) | **Pending** ([Runbook](docs/AMD_GATE2_RUNBOOK.md)) | Physical `.hsaco` execution vs `librmb_cpu_parity.so`, `rocprofv3` hardware counters, HIP Graph capture/replay, 8-GPU `SPX+NPS1` 4+4 `rccl-tests` isolation, SGLang Dual-750B `--load-format dummy` and real checkpoint telemetry |
| **Gate 3 — Production CDNA 4 Target** | `$10,000` AMD AI Start-Up Program (`8×` MI355X `gfx950`) | **Target** ([Runbook](docs/AMD_GATE2_RUNBOOK.md)) | Native hardware MXFP4 (`__builtin_amdgcn_cvt_scalef32_pk_f32_fp4`) and native OCP E4M3 FP8 Dual-750B serving benchmark with upstream AITER tuned-shape CSV contributions |

---

## Dual-750B 4+4 HBM Feasibility Matrix

All AMD Instinct capacities below match official hardware profiles in [`src/rocm_box/hardware/profiles.py`](src/rocm_box/hardware/profiles.py), reported in both **binary GiB** (`amd-smi` / `hipMemGetInfo`) and **decimal GB** (`1 GiB = 1.073741824 GB`).

| 8-GPU Node SKU | Arch | Per-GPU HBM (GiB / GB) | 4-GPU Island HBM (GiB / GB) | Full Node HBM (GiB) | Intra-Island xGMI BW / GPU | Native FP8 Format | Native MXFP4 | Dual-750B 4+4 Planned Preset Fit |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| **AMD Instinct MI300X** | `gfx942` (CDNA 3) | 192.0 / 206.2 | 768.0 / 824.6 | 1,536.0 | 384.0 GB/s | FNUZ E4M3 | No (ALU unpack) | MXFP4 preset fits (`475.3` / `412.6 GiB` weights; `220.7` / `283.4 GiB` KV) with `DEGRADED_COMPUTE` software unpack |
| **AMD Instinct MI325X** | `gfx942` (CDNA 3) | 256.0 / 274.9 | 1,024.0 / 1,099.5 | 2,048.0 | 384.0 GB/s | FNUZ E4M3 | No (ALU unpack) | Native CDNA 3 `fnuz_e4m3` FP8 preset fits (`717.2` / `705.0 GiB` weights; `234.8` / `247.0 GiB` KV; `FEASIBLE`) |
| **AMD Instinct MI350X** | `gfx950` (CDNA 4) | 288.0 / 309.2 | 1,152.0 / 1,237.0 | 2,304.0 | 460.8 GB/s | OCP E4M3 | Yes (Hardware) | Native hardware MXFP4 preset fits (`475.3` / `412.6 GiB` weights; `604.7` / `667.4 GiB` KV; `OPTIMAL`) |
| **AMD Instinct MI355X** | `gfx950` (CDNA 4) | 288.0 / 309.2 | 1,152.0 / 1,237.0 | 2,304.0 | 460.8 GB/s | OCP E4M3 | Yes (Hardware) | Native hardware MXFP4 preset fits (`475.3` / `412.6 GiB` weights; `604.7` / `667.4 GiB` KV; `OPTIMAL`) |

*Reference published capacity baselines tracked in `profiles.py`: 8× HGX H200 (`141.0 GiB/GPU`, `564.0 GiB/4-GPU island`, no native MXFP4) and 8× HGX B200 (`180.0 GiB/GPU`, `720.0 GiB/4-GPU island`, native MXFP4).*

---

## Quick Start

Install locally in a Python 3.11+ environment:

```bash
pip install -e ".[dev]"
```

Run the core `rocm-box` commands:

```bash
# 1. Plan Dual-750B 4+4 island placement (MI355X / MI325X / MI300X)
rocm-box plan configs/stacks/dual_750b_mi355x.yaml
rocm-box plan configs/stacks/dual_750b_mi325x.yaml --strict
rocm-box plan configs/stacks/dual_750b_mi300x.yaml --json

# 2. Emit isolated 4+4 Docker Compose manifests and launch scripts
rocm-box emit configs/stacks/dual_750b_mi355x.yaml --out-dir ./deploy_mi355x --format all

# 3. Run hardware & topology doctor (offline mock topology or live host)
rocm-box doctor --mock-topology mi355x --stack configs/stacks/dual_750b_mi355x.yaml

# 4. Guard against silent AITER -> Triton/PyTorch fallbacks (CSV shapes + runtime logs)
rocm-box check-fallback \
  --stack configs/stacks/dual_750b_mi355x.yaml \
  --aiter-csv-dir configs/aiter_csv \
  --batch-sizes 1,2,4,8,16,32,64,128 \
  --strict

# 5. Audit compiled .hsaco binaries for VGPR/AGPR/LDS/scratch spills & occupancy
rocm-box audit-isa build/engram_hbm_gather_gfx950.hsaco --arch gfx950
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

docker run --rm --platform linux/amd64 \
  -v "$(pwd):/workspace" \
  -w /workspace \
  rocm-magic-box:rocm-offline \
  bash ./scripts/run_gate1.sh
```

The runner emits deterministic verification artifacts under `reports/` (`gate1_report.json`, `gate1_summary.md`, `pytest_junit.xml`, `isa_audit_*.json`) and `build/` (`*.hsaco`, `*.asm`, `*.notes.txt`, `librmb_cpu_parity.so`).

---

## License, Trademark & Independent Project Disclaimer

Licensed under the [Apache License, Version 2.0](LICENSE) (see [NOTICE](NOTICE)).

- **Trademark Notice:** AMD, the AMD Arrow logo, Instinct, ROCm, CDNA, Infinity Fabric, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this repository are for identification purposes only and may be trademarks of their respective companies.
- **Independent Project Disclaimer:** `rocm-magic-box` is an independent open-source project maintained by the Flamo / `rocm-magic-box` contributors and is **not affiliated with, endorsed by, or certified by Advanced Micro Devices, Inc.**
