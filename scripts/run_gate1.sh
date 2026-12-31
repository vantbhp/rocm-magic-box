#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Gate-1 Offline ROCm 7.2.4 Verification Runner (CPU-only, zero /dev/kfd).
# Deliberately non-short-circuiting (`set -uo pipefail`) so Stage 7 ALWAYS emits
# reports/gate1_report.json and reports/gate1_summary.md before exiting with overall_rc.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p build reports

STAGE_LOG="reports/stage_results.jsonl"
PROVENANCE_JSON="reports/provenance.json"
NEG_META_JSON="reports/negative_spill_checks.json"
: > "${STAGE_LOG}"
printf '{}\n' > "${NEG_META_JSON}"

AMDCLANG="${AMDCLANG:-/opt/rocm/lib/llvm/bin/amdclang++}"
HOST_CLANG="${HOST_CLANG:-/opt/rocm/lib/llvm/bin/clang++}"
LLVM_READOBJ="${LLVM_READOBJ:-/opt/rocm/lib/llvm/bin/llvm-readobj}"
LLVM_OBJDUMP="${LLVM_OBJDUMP:-/opt/rocm/lib/llvm/bin/llvm-objdump}"

overall_rc=0

now_sec() {
    python3 -c 'import time; print(f"{time.monotonic():.3f}")'
}

elapsed_sec() {
    python3 - "$1" "$2" <<'PY'
import sys
start = float(sys.argv[1])
end = float(sys.argv[2])
print(f"{max(0.0, end - start):.3f}")
PY
}

record_stage() {
    local stage_id="$1"
    local stage_name="$2"
    local rc="$3"
    local dur="$4"
    local detail="$5"
    python3 - "${STAGE_LOG}" "${stage_id}" "${stage_name}" "${rc}" "${dur}" "${detail}" <<'PY'
import json
import sys
from pathlib import Path

log_path, stage_id, name, rc_s, dur_s, detail = sys.argv[1:7]
rc = int(rc_s)
entry = {
    "stage": stage_id,
    "name": name,
    "status": "PASS" if rc == 0 else "FAIL",
    "exit_code": rc,
    "duration_sec": float(dur_s),
    "detail": detail,
}
with Path(log_path).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(entry) + "\n")
PY
    if [ "${rc}" -ne 0 ]; then
        overall_rc=1
    fi
}

echo "=================================================================="
echo " rocm-magic-box Gate-1 Offline ROCm Verification"
echo "=================================================================="

# ------------------------------------------------------------------
# Stage 0: Toolchain Provenance & Editable Package Install
# ------------------------------------------------------------------
echo "[Stage 0] Recording toolchain provenance & installing editable package..."
t0="$(now_sec)"
stage0_rc=0
stage0_detail="ROCm offline toolchain verified & editable install succeeded"

no_dev_kfd=true
if [ -e /dev/kfd ]; then
    no_dev_kfd=false
    stage0_rc=1
    stage0_detail="ERROR: /dev/kfd detected; Gate-1 offline runner must be CPU-only"
fi

amdclang_ver="$("${AMDCLANG}" --version 2>/dev/null | head -n 1 || echo "missing")"
python_ver="$(python3 --version 2>&1 || echo "missing")"
rocm_ver="7.2.4"
if [ -f /opt/rocm/.info/version ]; then
    rocm_ver="$(head -n 1 /opt/rocm/.info/version | tr -d '[:space:]')"
fi

python3 - "${PROVENANCE_JSON}" "${amdclang_ver}" "${python_ver}" "${rocm_ver}" "${no_dev_kfd}" "${GIT_SHA:-unknown}" "${CI:-false}" <<'PY'
import datetime as dt
import json
import platform
import sys
from pathlib import Path

out_path, amdclang_ver, python_ver, rocm_ver, no_kfd_s, git_sha, ci_s = sys.argv[1:8]
payload = {
    "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    "git_sha": git_sha,
    "ci": ci_s.lower() == "true",
    "rocm_version": rocm_ver,
    "amdclang_version": amdclang_ver,
    "python_version": python_ver,
    "platform": platform.platform(),
    "no_dev_kfd": no_kfd_s == "true",
}
Path(out_path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

# Install wheel into a writable per-user site directory so /opt/venv stays read-only
# even when invoked via `docker run --user "$(id -u):$(id -g)" -e HOME=/tmp`.
PKG_TARGET="${HOME:-/tmp}/rocm_box_site"
mkdir -p "${PKG_TARGET}"
python3 -m pip install --no-deps --no-build-isolation --target "${PKG_TARGET}" --upgrade .
pip_rc=$?
export PYTHONPATH="${PKG_TARGET}:${PYTHONPATH:-}"
export PATH="${PKG_TARGET}/bin:${PATH}"
if [ "${pip_rc}" -ne 0 ]; then
    stage0_rc="${pip_rc}"
    stage0_detail="Offline package pip install failed (rc=${pip_rc})"
fi

t1="$(now_sec)"
record_stage "stage_0" "Provenance & Package Install" "${stage0_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage0_detail}"

# ------------------------------------------------------------------
# Stage 1: Cross-Compile HIP Kernels -> .hsaco, .notes.txt, .asm
# ------------------------------------------------------------------
echo "[Stage 1] Cross-compiling HIP kernels for gfx942 & gfx950..."
t0="$(now_sec)"
stage1_rc=0
stage1_ok=0
stage1_total=0
stage1_failed_items=""

for kernel_name in engram_hbm_gather glm_loop_fused_pass negative_spill_trap; do
    for arch in gfx942 gfx950; do
        stage1_total=$((stage1_total + 1))
        hsaco="build/${kernel_name}_${arch}.hsaco"
        notes="build/${kernel_name}_${arch}.notes.txt"
        asm="build/${kernel_name}_${arch}.asm"
        echo "  -> Compiling kernels/${kernel_name}.hip -> ${hsaco}"
        "${AMDCLANG}" \
            -x hip \
            --offload-device-only \
            --no-gpu-bundle-output \
            --offload-arch="${arch}" \
            -O3 \
            -fno-gpu-flush-denormals-to-zero \
            -ffp-contract=off \
            -mcode-object-version=5 \
            --rocm-path=/opt/rocm \
            -Ikernels \
            "kernels/${kernel_name}.hip" \
            -o "${hsaco}"
        c_rc=$?
        if [ "${c_rc}" -eq 0 ]; then
            "${LLVM_READOBJ}" --notes "${hsaco}" > "${notes}"
            r_rc=$?
            "${LLVM_OBJDUMP}" -d --demangle --mcpu="${arch}" "${hsaco}" > "${asm}"
            d_rc=$?
            if [ "${r_rc}" -eq 0 ] && [ "${d_rc}" -eq 0 ]; then
                stage1_ok=$((stage1_ok + 1))
            else
                stage1_rc=1
                stage1_failed_items="${stage1_failed_items} ${kernel_name}_${arch}(dump)"
            fi
        else
            stage1_rc=1
            stage1_failed_items="${stage1_failed_items} ${kernel_name}_${arch}(compile:${c_rc})"
        fi
    done
done

stage1_detail="${stage1_ok}/${stage1_total} HSACO targets compiled with ELF notes & ISA asm"
if [ "${stage1_rc}" -ne 0 ]; then
    stage1_detail="${stage1_detail}; failures:${stage1_failed_items}"
fi
t1="$(now_sec)"
record_stage "stage_1" "HIP Cross-Compile (gfx942 & gfx950)" "${stage1_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage1_detail}"

# ------------------------------------------------------------------
# Stage 2: Build Host C++20 CPU Parity Shared Library
# ------------------------------------------------------------------
echo "[Stage 2] Building host C++ CPU parity bridge (build/librmb_cpu_parity.so)..."
t0="$(now_sec)"
"${HOST_CLANG}" \
    -x c++ \
    -std=c++20 \
    -O2 \
    -ffp-contract=off \
    -fno-fast-math \
    -shared \
    -fPIC \
    -fuse-ld=lld \
    -Ikernels \
    kernels/cpu_parity_bridge.cpp \
    -o build/librmb_cpu_parity.so
stage2_rc=$?
if [ "${stage2_rc}" -eq 0 ]; then
    stage2_detail="Built build/librmb_cpu_parity.so with -ffp-contract=off -fno-fast-math"
else
    stage2_detail="Host C++ parity build failed (rc=${stage2_rc})"
fi
t1="$(now_sec)"
record_stage "stage_2" "Host C++ CPU Parity Bridge" "${stage2_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage2_detail}"

# ------------------------------------------------------------------
# Stage 3: Positive ISA Audit (engram_hbm_gather & glm_loop_fused_pass)
# ------------------------------------------------------------------
echo "[Stage 3] Running positive ISA audit on gfx942 & gfx950 HSACOs..."
t0="$(now_sec)"
stage3_rc=0
stage3_ok=0
stage3_total=0
stage3_failures=""

for kernel_name in engram_hbm_gather glm_loop_fused_pass; do
    for arch in gfx942 gfx950; do
        stage3_total=$((stage3_total + 1))
        hsaco="build/${kernel_name}_${arch}.hsaco"
        out_json="reports/isa_audit_${kernel_name}_${arch}.json"
        if [ ! -f "${hsaco}" ]; then
            stage3_rc=1
            stage3_failures="${stage3_failures} ${kernel_name}_${arch}(missing_hsaco)"
            continue
        fi
        python3 -m rocm_box.verifier.isa_auditor \
            "${hsaco}" \
            --arch "${arch}" \
            --json "${out_json}"
        a_rc=$?
        if [ "${a_rc}" -eq 0 ] && [ -s "${out_json}" ]; then
            stage3_ok=$((stage3_ok + 1))
        else
            stage3_rc=1
            stage3_failures="${stage3_failures} ${kernel_name}_${arch}(rc=${a_rc})"
        fi
    done
done

stage3_detail="${stage3_ok}/${stage3_total} positive ISA audits passed"
if [ "${stage3_rc}" -ne 0 ]; then
    stage3_detail="${stage3_detail}; failures:${stage3_failures}"
fi
t1="$(now_sec)"
record_stage "stage_3" "Positive ISA Audit (4 targets)" "${stage3_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage3_detail}"

# ------------------------------------------------------------------
# Stage 4: Negative Spill Trap Audit (MUST fail with ISA-02)
# ------------------------------------------------------------------
echo "[Stage 4] Running negative spill trap audit (expect non-zero + ISA-02)..."
t0="$(now_sec)"
stage4_rc=0
stage4_ok=0
stage4_total=0
stage4_failures=""

for arch in gfx942 gfx950; do
    stage4_total=$((stage4_total + 1))
    hsaco="build/negative_spill_trap_${arch}.hsaco"
    out_json="reports/isa_audit_negative_spill_${arch}.json"
    if [ ! -f "${hsaco}" ]; then
        stage4_rc=1
        stage4_failures="${stage4_failures} ${arch}(missing_hsaco)"
        continue
    fi
    python3 -m rocm_box.verifier.isa_auditor \
        "${hsaco}" \
        --arch "${arch}" \
        --allow-no-vec \
        --json "${out_json}"
    neg_rc=$?

    check_ok="$(python3 - "${NEG_META_JSON}" "${arch}" "${neg_rc}" "${out_json}" <<'PY'
import json
import sys
from pathlib import Path

meta_path, arch, neg_rc_s, report_path_s = sys.argv[1:5]
neg_rc = int(neg_rc_s)
report_path = Path(report_path_s)

has_isa02 = False
failed_rules_found: list[str] = []
if report_path.is_file():
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        candidates = []
        if isinstance(data, dict):
            candidates.append(data)
            for key in ("kernels", "kernel_reports", "results"):
                sub = data.get(key)
                if isinstance(sub, list):
                    candidates.extend(item for item in sub if isinstance(item, dict))
        for item in candidates:
            for key_name in ("failed_rule_ids", "failed_rules"):
                fr = item.get(key_name)
                if isinstance(fr, list):
                    for rule in fr:
                        r_str = str(rule)
                        if r_str not in failed_rules_found:
                            failed_rules_found.append(r_str)
                        if r_str == "ISA-02" or r_str.startswith("ISA-02"):
                            has_isa02 = True
    except Exception:
        has_isa02 = False

verified = (neg_rc != 0) and has_isa02

meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
meta[arch] = {
    "exit_code": neg_rc,
    "audit_exit_nonzero": neg_rc != 0,
    "isa_02_caught": has_isa02,
    "failed_rules": failed_rules_found,
    "verified": verified,
}
Path(meta_path).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print("PASS" if verified else "FAIL")
PY
)"
    if [ "${check_ok}" = "PASS" ]; then
        stage4_ok=$((stage4_ok + 1))
    else
        stage4_rc=1
        stage4_failures="${stage4_failures} ${arch}(rc=${neg_rc},isa02=${check_ok})"
    fi
done

stage4_detail="${stage4_ok}/${stage4_total} negative spill traps caught ISA-02 with non-zero exit"
if [ "${stage4_rc}" -ne 0 ]; then
    stage4_detail="${stage4_detail}; failures:${stage4_failures}"
fi
t1="$(now_sec)"
record_stage "stage_4" "Negative Spill Trap Audit (ISA-02)" "${stage4_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage4_detail}"

# ------------------------------------------------------------------
# Stage 5: Full Pytest Suite
# ------------------------------------------------------------------
echo "[Stage 5] Running full pytest suite..."
t0="$(now_sec)"
ROCM_OFFLINE_CONTAINER=1 pytest -v --junitxml=reports/pytest_junit.xml
stage5_rc=$?
if [ "${stage5_rc}" -eq 0 ]; then
    stage5_detail="pytest suite passed (see reports/pytest_junit.xml)"
else
    stage5_detail="pytest suite failed (rc=${stage5_rc})"
fi
t1="$(now_sec)"
record_stage "stage_5" "Pytest Full Suite" "${stage5_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage5_detail}"

# ------------------------------------------------------------------
# Stage 6: Static Hygiene (ruff, mypy --strict, anti-mockup, SPDX)
# ------------------------------------------------------------------
echo "[Stage 6] Running static hygiene gates..."
t0="$(now_sec)"
stage6_rc=0
stage6_failures=""

ruff check src/ scripts/ tests/
r_rc=$?
if [ "${r_rc}" -ne 0 ]; then
    stage6_rc=1
    stage6_failures="${stage6_failures} ruff(rc=${r_rc})"
fi

mypy --strict src/ scripts/
m_rc=$?
if [ "${m_rc}" -ne 0 ]; then
    stage6_rc=1
    stage6_failures="${stage6_failures} mypy(rc=${m_rc})"
fi

python3 scripts/anti_mockup_check.py
a_rc=$?
if [ "${a_rc}" -ne 0 ]; then
    stage6_rc=1
    stage6_failures="${stage6_failures} anti_mockup(rc=${a_rc})"
fi

python3 scripts/check_spdx.py
s_rc=$?
if [ "${s_rc}" -ne 0 ]; then
    stage6_rc=1
    stage6_failures="${stage6_failures} spdx(rc=${s_rc})"
fi

if [ "${stage6_rc}" -eq 0 ]; then
    stage6_detail="ruff, mypy --strict, anti_mockup_check, check_spdx all passed"
else
    stage6_detail="Static hygiene failures:${stage6_failures}"
fi
t1="$(now_sec)"
record_stage "stage_6" "Static Hygiene (ruff / mypy / mockup / SPDX)" "${stage6_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage6_detail}"

# ------------------------------------------------------------------
# Stage 7: Deterministic Gate-1 JSON, Markdown & SHA-256 Attestation Generation
# ------------------------------------------------------------------
echo "[Stage 7] Generating reports/gate1_report.json, reports/gate1_summary.md & reports/gate1_attestation.json..."
python3 scripts/generate_gate1_report.py --reports-dir reports --repo-root "${REPO_ROOT}"
stage7_rc=$?
if [ "${stage7_rc}" -ne 0 ]; then
    overall_rc=1
fi

echo "=================================================================="
if [ "${overall_rc}" -eq 0 ]; then
    echo " Gate-1 Offline ROCm Verification: PASS (exit 0)"
else
    echo " Gate-1 Offline ROCm Verification: FAIL (exit ${overall_rc})"
fi
echo "=================================================================="

exit "${overall_rc}"
