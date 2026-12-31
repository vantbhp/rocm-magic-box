# AMD Bare-Metal Gate-2 Execution Runbook (`$100` Dev Cloud -> `$10,000` Start-Up Program)

This runbook governs the transition of **rocm-magic-box** (`v0.1.0-gate1`) from **Gate 1 (CPU-only ROCm 7.2.4 offline CI)** to **Gate 2 (physical AMD Instinct MI300X bare-metal verification)** and **Gate 3 (`$10,000` AMD AI Start-Up Program — Commercial Startup Track on 8× MI355X `gfx950`)** for multi-model agentic inference powering Flamo.

> **Credit Expiration Guardrail:** AMD Developer Cloud `$100` starter credits expire **30 days** after issuance. Complete all Gate 1 offline checks, build configs, and container images locally before spinning up the first billed GPU droplet. Target spend is `~$88`, reserving `~$12` contingency buffer.

---

## Pre-Flight Checklist (Zero GPU Spend)

1. Confirm Gate-1 CI is green on `main` (`build/*.hsaco`, `build/librmb_cpu_parity.so`, positive ISA audit on `gfx942` + `gfx950`, negative `ISA-02` spill-trap rejection, full `pytest`, `ruff`, `mypy --strict`).
2. Pre-generate deployment manifests locally:
   ```bash
   rocm-box plan configs/stacks/dual_750b_mi300x.yaml
   rocm-box emit configs/stacks/dual_750b_mi300x.yaml --out-dir ./deploy_mi300x --format all
   ```
3. Prepare a dedicated telemetry output directory (`reports/gate2/`) so every command records raw JSON/CSV evidence (no hand-transcribed numbers).

---

## Phase 2A — Single-GPU Kernel Silicon Parity & `rocprofv3` (`~$8`, ~3 hrs on 1× MI300X)

**Objective:** Validate real GPU execution of the Gate-1 compiled `gfx942` `.hsaco` kernels against `librmb_cpu_parity.so`, measure hardware counters, and verify HIP Graph capture safety.

1. **Kernel Numerical Parity on Physical CDNA 3:**
   - Load `build/engram_hbm_gather_gfx942.hsaco` and `build/glm_loop_fused_pass_gfx942.hsaco` via `hipModuleLoad`.
   - Execute deterministic test vectors covering BF16, FNUZ E4M3 FP8, OCP E4M3 FP8, MXFP4 ALU unpack (`E8M0=0x00` subnormal `2^-127` and `E8M0=0xFF` qNaN poisoning), and cancellation-safe convex blending (`g=1.0`, `x1=1e4`, `x2=1e-6`).
   - Compare GPU outputs bit-for-bit / within strict ULP bounds against `build/librmb_cpu_parity.so`.
2. **Hardware Counter Capture (`rocprofv3`):**
   - Run `rocprofv3 --kernel-trace --pmc SQ_WAVES,TCC_HIT,TCC_MISS,FETCH_SIZE,WRITE_SIZE` against both kernels.
   - Verify **zero scratch memory traffic** (`private_segment_fixed_size == 0` confirmed at runtime) and verify achieved wave occupancy matches static AMDHSA ELF notes.
3. **HIP Graph Capture & Replay Test:**
   - Capture both kernels inside `hipStreamBeginCapture` / `hipStreamEndCapture` with `hipStreamCaptureModeGlobal`.
   - Replay 1,000 graph launches and verify zero implicit host synchronizations (`hipStreamSynchronize` breaks) and zero memory leaks.

**Exit Criteria (Phase 2A):** All numerical parity assertions pass on physical `gfx942`; `rocprofv3` logs and HIP Graph replay logs archived under `reports/gate2/phase2a/`. Destroy 1× MI300X droplet immediately upon completion.

---

## Phase 2B — 8× MI300X Topology, 4+4 Isolation & Dummy-Weight AITER Audit (`~$15`, ~45 min on 8× MI300X)

**Objective:** Verify node partitioning, 4+4 hard XGMI/NUMA isolation, collective stability, and zero silent AITER fallbacks before paying for multi-hundred-GB checkpoint downloads.

1. **Hardware & Partition Audit:**
   ```bash
   rocm-box doctor --stack configs/stacks/dual_750b_mi300x.yaml --json > reports/gate2/phase2b_doctor.json
   amd-smi partition --current
   ```
   - Confirm **`SPX+NPS1`** across all 8 GPUs (re-apply `amd-smi set --compute-partition SPX` and `--memory-partition NPS1` if drifted, then re-run `rocm-box doctor`).
2. **4+4 Island Isolation + Simultaneous `rccl-tests`:**
   - Launch `all_reduce_perf` simultaneously on **Island A** (`ROCR_VISIBLE_DEVICES=0,1,2,3`, `numactl --cpunodebind=0 --membind=0`) and **Island B** (`ROCR_VISIBLE_DEVICES=4,5,6,7`, `numactl --cpunodebind=1 --membind=1`) with `RCCL_MSCCL_ENABLE=0` and `GPU_MAX_HW_QUEUES=2`.
   - Confirm simultaneous intra-island all-reduce bandwidth exhibits negligible cross-island contention compared to single-island baseline.
3. **SGLang Dual-750B `--load-format dummy` Dry Launch:**
   - Start both SGLang islands using `--load-format dummy` from the emitted `deploy_mi300x` manifests.
   - Verify HBM allocation matches `rocm-box plan` predictions (`hipMemGetInfo` / `amd-smi monitor`) and zero OOM faults during CUDA/HIP Graph capture (`cuda_graph_max_bs`).
   - Run fallback audit on captured server logs:
     ```bash
     rocm-box check-fallback \
       --stack configs/stacks/dual_750b_mi300x.yaml \
       --aiter-csv-dir configs/aiter_csv \
       --log-file reports/gate2/phase2b_sglang.log \
       --min-aiter-hits 1 \
       --strict --json > reports/gate2/phase2b_fallback.json
     ```

**Exit Criteria (Phase 2B):** `rocm-box doctor` passes, 4+4 `rccl-tests` confirms isolated intra-island scaling, `--load-format dummy` boots cleanly with zero silent fallback detections.

---

## Phase 2C — Real Dual-750B Checkpoint Telemetry (`~$65`, ~3 hrs on 8× MI300X)

**Objective:** Capture reproducible bare-metal inference telemetry with real open-weight & domain-tuned checkpoints powering Flamo's multi-model agentic workflow.

1. **Dual-750B Island Placement on 8× MI300X (192 GiB/GPU = 768.0 GiB/island):**
   - **Island A (`GPUs 0–3`, NUMA 0):** `DeepSeek-V4.1-Flash-1214` (native MXFP4 checkpoint `510.3 GB` / `~475.3 GiB` including HBM-resident Engram, leaving `~220.7 GiB` KV headroom on `768.0 GiB`).
   - **Island B (`GPUs 4–7`, NUMA 1):** `GLM-5.4-MXFP4` (`443.0 GB` / `~412.6 GiB`, leaving `~283.4 GiB` KV headroom on `768.0 GiB`).
   - *Note:* Both islands report `DEGRADED_COMPUTE` on CDNA 3 (`gfx942`) because MI300X lacks hardware MXFP4 MFMA and runs software MXFP4 dequantization; this status is explicitly tagged in `plan.json` and recorded in telemetry metadata.
2. **Real Telemetry Capture (Zero Unmeasured Claims):**
   - Run reproducible agentic prompt suites (short-turn tool routing + long-context coding/reasoning concurrency sweeps).
   - Archive raw benchmark JSON: TTFT (p50/p95/p99), TPOT (p50/p95/p99), aggregate tokens/sec, peak HBM per GPU, AITER vs fallback dispatch counts, and `amd-smi` power/thermal traces under `reports/gate2/phase2c/`.
3. **Teardown & Cost Audit:**
   - Upload all `reports/gate2/` JSON artifacts off-instance, verify SHA-256 checksums, and terminate the 8× MI300X node immediately.

---

## Gate 3 Target — `$10,000` AMD AI Start-Up Program (Commercial Startup Track)

With Gate 1 (offline ROCm 7.2.4 CI) and Gate 2 (`$100` 8× MI300X bare-metal telemetry) complete, the Gate-2 evidence package supports the **AMD AI Start-Up Program (Commercial Startup Track, `$10,000` compute grant)** targeting an **8× AMD Instinct MI355X (`gfx950` CDNA 4)** node:

- **288 GiB HBM3E/GPU (1,152 GiB per 4-GPU island, 2,304 GiB/node):** Hosts full Dual-750B weights plus full HBM-resident Engram tables with generous KV-cache headroom on both islands (`OPTIMAL` status in `rocm-box plan`).
- **Native Hardware MXFP4 & OCP E4M3 FP8 (`gfx950`):** Activates hardware `__builtin_amdgcn_cvt_scalef32_pk_f32_fp4` and native OCP E4M3 tensor cores without CDNA 3 software dequantization overhead.
- **Deliverable:** Full reproducible 8× MI355X Dual-750B multi-model serving report and upstream AITER tuned-shape CSV contributions for `gfx950`.
