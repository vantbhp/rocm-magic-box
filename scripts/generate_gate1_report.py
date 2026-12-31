# SPDX-License-Identifier: Apache-2.0
"""Generate deterministic Gate-1 JSON report and GitHub Step Summary Markdown from real CI artifacts."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

POSITIVE_TARGETS: tuple[tuple[str, str], ...] = (
    ("engram_hbm_gather", "gfx942"),
    ("engram_hbm_gather", "gfx950"),
    ("glm_loop_fused_pass", "gfx942"),
    ("glm_loop_fused_pass", "gfx950"),
)

NEGATIVE_ARCHS: tuple[str, ...] = ("gfx942", "gfx950")


def _load_json_file(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_stage_results(reports_dir: Path) -> list[dict[str, Any]]:
    jsonl_path = reports_dir / "stage_results.jsonl"
    if jsonl_path.is_file():
        stages: list[dict[str, Any]] = []
        for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            if isinstance(item, dict):
                stages.append(cast(dict[str, Any], item))
        return stages

    json_path = reports_dir / "stage_results.json"
    loaded = _load_json_file(json_path)
    if isinstance(loaded, list):
        return [cast(dict[str, Any], item) for item in loaded if isinstance(item, dict)]
    return []


def _pick_first(mapping: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _extract_kernel_entries(raw_report: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("kernels", "kernel_reports", "results"):
        sub = raw_report.get(key)
        if isinstance(sub, list) and sub:
            return [cast(dict[str, Any], item) for item in sub if isinstance(item, dict)]
    return [raw_report]


def _normalize_isa_row(
    fallback_kernel: str,
    arch: str,
    raw_report: dict[str, Any],
    entry: dict[str, Any],
) -> dict[str, Any]:
    raw_failed = _pick_first(
        entry,
        ("failed_rule_ids", "failed_rules"),
        _pick_first(raw_report, ("failed_rule_ids", "failed_rules"), []),
    )
    failed_rules = [str(r) for r in raw_failed] if isinstance(raw_failed, list) else []

    passed_val = _pick_first(entry, ("passed", "ok"), _pick_first(raw_report, ("passed", "ok")))
    if passed_val is None:
        status_str = str(
            _pick_first(entry, ("status",), _pick_first(raw_report, ("status",), ""))
        ).upper()
        passed = status_str == "PASS" if status_str else (len(failed_rules) == 0)
    else:
        passed = bool(passed_val)

    opcode_raw = entry.get("opcode_stats")
    opcode_stats = cast(dict[str, Any], opcode_raw) if isinstance(opcode_raw, dict) else {}

    vec_loads = _pick_first(
        opcode_stats,
        ("vector_global_loads", "vec_load_count"),
        _pick_first(
            entry,
            ("vec_load_count", "vectorized_loads", "vec_mem_ops", "vectorized_mem_ops"),
        ),
    )

    return {
        "kernel_name": str(
            _pick_first(entry, ("kernel_name", "name", "symbol"), fallback_kernel)
        ),
        "arch": str(
            _pick_first(entry, ("arch", "target_arch"), _pick_first(raw_report, ("arch",), arch))
        ),
        "vgpr_count": _pick_first(entry, ("vgpr_count", "vgprs", "vgpr")),
        "agpr_count": _pick_first(entry, ("agpr_count", "agprs", "agpr"), 0),
        "sgpr_count": _pick_first(entry, ("sgpr_count", "sgprs", "sgpr")),
        "lds_bytes": _pick_first(entry, ("group_segment_fixed_size", "lds_bytes", "lds")),
        "scratch_bytes": _pick_first(
            entry, ("private_segment_fixed_size", "scratch_bytes", "scratch")
        ),
        "waves_per_simd": _pick_first(
            entry,
            ("estimated_waves_per_simd", "waves_per_simd", "occupancy_waves_per_simd", "waves"),
        ),
        "vec_load_count": vec_loads,
        "failed_rules": failed_rules,
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
    }


def _collect_positive_isa_audits(reports_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for kernel_name, arch in POSITIVE_TARGETS:
        path = reports_dir / f"isa_audit_{kernel_name}_{arch}.json"
        raw = _load_json_file(path)
        if not isinstance(raw, dict):
            rows.append(
                {
                    "kernel_name": kernel_name,
                    "arch": arch,
                    "vgpr_count": None,
                    "agpr_count": None,
                    "sgpr_count": None,
                    "lds_bytes": None,
                    "scratch_bytes": None,
                    "waves_per_simd": None,
                    "vec_load_count": None,
                    "failed_rules": ["MISSING_REPORT"],
                    "status": "MISSING",
                    "passed": False,
                }
            )
            continue
        raw_dict = cast(dict[str, Any], raw)
        for entry in _extract_kernel_entries(raw_dict):
            rows.append(_normalize_isa_row(kernel_name, arch, raw_dict, entry))
    return rows


def _collect_negative_spill_audits(reports_dir: Path) -> list[dict[str, Any]]:
    meta_raw = _load_json_file(reports_dir / "negative_spill_checks.json")
    meta = cast(dict[str, Any], meta_raw) if isinstance(meta_raw, dict) else {}
    rows: list[dict[str, Any]] = []

    for arch in NEGATIVE_ARCHS:
        path = reports_dir / f"isa_audit_negative_spill_{arch}.json"
        raw = _load_json_file(path)
        arch_meta_raw = meta.get(arch)
        arch_meta = cast(dict[str, Any], arch_meta_raw) if isinstance(arch_meta_raw, dict) else {}

        scratch_bytes: Any = None
        vgpr_count: Any = None
        failed_rules: list[str] = []

        if isinstance(raw, dict):
            raw_dict = cast(dict[str, Any], raw)
            entries = _extract_kernel_entries(raw_dict)
            if entries:
                norm = _normalize_isa_row("negative_spill_trap", arch, raw_dict, entries[0])
                scratch_bytes = norm["scratch_bytes"]
                vgpr_count = norm["vgpr_count"]
                failed_rules = cast(list[str], norm["failed_rules"])
            for key_name in ("failed_rule_ids", "failed_rules"):
                top_failed = raw_dict.get(key_name)
                if isinstance(top_failed, list):
                    for item in top_failed:
                        s_item = str(item)
                        if s_item not in failed_rules:
                            failed_rules.append(s_item)

        isa02_caught = any(rule == "ISA-02" or rule.startswith("ISA-02") for rule in failed_rules)
        if "isa_02_caught" in arch_meta:
            isa02_caught = bool(arch_meta["isa_02_caught"])
        exit_nonzero = bool(arch_meta.get("audit_exit_nonzero", isa02_caught))
        verified = bool(arch_meta.get("verified", isa02_caught and exit_nonzero))

        rows.append(
            {
                "kernel_name": "negative_spill_trap",
                "arch": arch,
                "vgpr_count": vgpr_count,
                "scratch_bytes": scratch_bytes,
                "failed_rules": failed_rules,
                "isa_02_caught": isa02_caught,
                "audit_exit_nonzero": exit_nonzero,
                "status": "PASS" if verified else "FAIL",
                "verified": verified,
            }
        )
    return rows


def _parse_pytest_junit(junit_path: Path) -> dict[str, Any]:
    if not junit_path.is_file():
        return {
            "available": False,
            "tests": 0,
            "passed": 0,
            "failures": 0,
            "errors": 0,
            "skipped": 0,
            "duration_sec": 0.0,
        }

    tree = ET.parse(junit_path)
    root = tree.getroot()
    suites: list[ET.Element] = []
    if root.tag == "testsuite":
        suites.append(root)
    else:
        suites.extend(root.findall("testsuite"))

    total = 0
    failures = 0
    errors = 0
    skipped = 0
    duration = 0.0
    for suite in suites:
        total += int(suite.attrib.get("tests", "0"))
        failures += int(suite.attrib.get("failures", "0"))
        errors += int(suite.attrib.get("errors", "0"))
        skipped += int(suite.attrib.get("skipped", "0"))
        duration += float(suite.attrib.get("time", "0.0"))

    passed = max(0, total - failures - errors - skipped)
    return {
        "available": True,
        "tests": total,
        "passed": passed,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "duration_sec": round(duration, 3),
    }


def _fmt_cell(val: Any) -> str:
    return "-" if val is None else str(val)


def build_gate1_report(reports_dir: Path) -> dict[str, Any]:
    """Assemble the deterministic Gate-1 report dict from real artifacts in reports_dir."""
    provenance_raw = _load_json_file(reports_dir / "provenance.json")
    provenance = cast(dict[str, Any], provenance_raw) if isinstance(provenance_raw, dict) else {}
    stages = _load_stage_results(reports_dir)
    positive_isa = _collect_positive_isa_audits(reports_dir)
    negative_isa = _collect_negative_spill_audits(reports_dir)
    pytest_summary = _parse_pytest_junit(reports_dir / "pytest_junit.xml")

    stages_ok = bool(stages) and all(
        st.get("status") == "PASS" and int(st.get("exit_code", 1)) == 0 for st in stages
    )
    pos_ok = bool(positive_isa) and all(bool(row.get("passed")) for row in positive_isa)
    neg_ok = bool(negative_isa) and all(bool(row.get("verified")) for row in negative_isa)
    pytest_ok = (
        bool(pytest_summary["available"])
        and int(pytest_summary["tests"]) > 0
        and int(pytest_summary["failures"]) == 0
        and int(pytest_summary["errors"]) == 0
    )

    overall_pass = stages_ok and pos_ok and neg_ok and pytest_ok

    return {
        "schema_version": "1.0",
        "gate": "gate1_offline_rocm",
        "overall_status": "PASS" if overall_pass else "FAIL",
        "provenance": provenance,
        "stages": stages,
        "isa_audits": {
            "positive": positive_isa,
            "negative_spill_traps": negative_isa,
        },
        "pytest": pytest_summary,
        "verification_boundary": {
            "verified_in_gate1": [
                "CPU-only ROCm 7.2.4 LLVM HIP device compilation to gfx942 & gfx950 HSACO",
                "AMDHSA ELF notes & disassembly ISA audit (VGPR/AGPR/SGPR/LDS/Scratch/VecLoad)",
                "Negative spill-trap detection proving ISA-02 triggers on scratch spills",
                "Single-source host C++20 shared library numerical parity (librmb_cpu_parity.so)",
                "Dual-750B HBM/KV/xGMI topology planner, emitter, AITER CSV/log fallback guard, doctor & CLI E2E",
                "Static hygiene: ruff, mypy --strict, anti-mockup gate, Apache-2.0 SPDX check",
            ],
            "deferred_to_gate2_gate3_silicon": [
                "Physical GPU kernel execution & rocprofv3 hardware counters (MI300X / MI355X)",
                "HIP Graph capture & replay on live ROCm runtime",
                "8-GPU 4+4 xGMI/NUMA rccl-tests collective scaling",
                "Measured tok/s, TTFT, TPOT, and peak live HBM telemetry under real Dual-750B weights",
            ],
        },
    }


def render_gate1_markdown(report: dict[str, Any]) -> str:
    """Render a deterministic Markdown summary suitable for reports/gate1_summary.md and $GITHUB_STEP_SUMMARY."""
    prov = cast(dict[str, Any], report.get("provenance", {}))
    stages = cast(list[dict[str, Any]], report.get("stages", []))
    isa_audits = cast(dict[str, Any], report.get("isa_audits", {}))
    pos_rows = cast(list[dict[str, Any]], isa_audits.get("positive", []))
    neg_rows = cast(list[dict[str, Any]], isa_audits.get("negative_spill_traps", []))
    pt = cast(dict[str, Any], report.get("pytest", {}))

    lines: list[str] = [
        f"# rocm-magic-box Gate-1 Offline ROCm Verification — `{report['overall_status']}`",
        "",
        "## Toolchain Provenance (CPU-Only Offline Container)",
        "",
        f"- **ROCm Version:** `{prov.get('rocm_version', 'unavailable')}`",
        f"- **Compiler:** `{prov.get('amdclang_version', 'unavailable')}`",
        f"- **Python:** `{prov.get('python_version', 'unavailable')}`",
        f"- **Git SHA:** `{prov.get('git_sha', 'unknown')}`",
        f"- **Zero `/dev/kfd` Verified:** `{prov.get('no_dev_kfd', 'unverified')}`",
        "",
        "## Pipeline Stage Results",
        "",
        "| Stage | Name | Status | Exit Code | Duration (s) | Detail |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]

    if stages:
        for st in stages:
            lines.append(
                f"| `{st.get('stage', '-')}` | {st.get('name', '-')} | "
                f"**{st.get('status', '-')}** | {st.get('exit_code', '-')} | "
                f"{st.get('duration_sec', '-')} | {st.get('detail', '-')} |"
            )
    else:
        lines.append("| - | No stage results recorded | **FAIL** | - | - | `stage_results.jsonl` missing |")

    lines.extend(
        [
            "",
            "## Positive ISA Audit (`gfx942` CDNA 3 & `gfx950` CDNA 4)",
            "",
            "| Kernel | Arch | VGPR | AGPR | SGPR | LDS (B) | Scratch (B) | Waves/SIMD | Vec Loads | Status |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in pos_rows:
        lines.append(
            f"| `{row['kernel_name']}` | `{row['arch']}` | "
            f"{_fmt_cell(row['vgpr_count'])} | {_fmt_cell(row['agpr_count'])} | "
            f"{_fmt_cell(row['sgpr_count'])} | {_fmt_cell(row['lds_bytes'])} | "
            f"{_fmt_cell(row['scratch_bytes'])} | {_fmt_cell(row['waves_per_simd'])} | "
            f"{_fmt_cell(row['vec_load_count'])} | **{row['status']}** |"
        )

    lines.extend(
        [
            "",
            "## Negative Spill Trap Verification (`ISA-02` Self-Test)",
            "",
            "| Kernel | Arch | VGPR | Scratch (B) | Audit Exit Non-Zero | `ISA-02` Caught | Verification |",
            "| --- | --- | ---: | ---: | --- | --- | --- |",
        ]
    )
    for row in neg_rows:
        lines.append(
            f"| `{row['kernel_name']}` | `{row['arch']}` | "
            f"{_fmt_cell(row['vgpr_count'])} | {_fmt_cell(row['scratch_bytes'])} | "
            f"`{row['audit_exit_nonzero']}` | `{row['isa_02_caught']}` | **{row['status']}** |"
        )

    lines.extend(["", "## Pytest Results", ""])
    if pt.get("available"):
        lines.extend(
            [
                "| Total | Passed | Failed | Errors | Skipped | Duration (s) |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| {pt['tests']} | {pt['passed']} | {pt['failures']} | "
                f"{pt['errors']} | {pt['skipped']} | {pt['duration_sec']} |",
            ]
        )
    else:
        lines.append("_`reports/pytest_junit.xml` was not generated._")

    lines.extend(
        [
            "",
            "## Honest Gate-1 Verification Boundary",
            "",
            "> **CPU-Only Offline Scope:** All checks above executed inside a headless ROCm 7.2.4 LLVM container "
            "with zero physical GPUs (`/dev/kfd` absent). This report proves real `amdclang++` codegen to `gfx942`/`gfx950` "
            "`.hsaco`, static AMDHSA register/LDS/scratch/vectorization compliance, negative `ISA-02` spill detection, "
            "compiled C++ single-source numerical parity, and deterministic planner/fallback/CLI behavior.",
            ">",
            "> **Not Measured Here (Deferred to Gate 2 & Gate 3 Silicon):** Hardware `tok/s`, TTFT, TPOT, `rocprofv3` "
            "hardware counters, live HIP Graph replay, and 8-GPU `rccl-tests` scaling require physical AMD Instinct "
            "MI300X/MI325X/MI355X silicon (see `docs/AMD_GATE2_RUNBOOK.md`).",
            "",
        ]
    )

    return "\n".join(lines)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_gate1_attestation(
    report: dict[str, Any],
    reports_dir: Path,
    repo_root: Path,
) -> dict[str, Any]:
    """Build a deterministic SHA-256 Gate-1 attestation JSON covering reports, HSACOs, and lockfiles."""
    candidates: list[Path] = [
        reports_dir / "gate1_report.json",
        reports_dir / "gate1_summary.md",
        reports_dir / "pytest_junit.xml",
        repo_root / "uv.lock",
        repo_root / "docker" / "Dockerfile.rocm-offline",
        repo_root / "docker" / "requirements-gate1.txt",
    ]
    candidates.extend(sorted(reports_dir.glob("isa_audit_*.json")))
    build_dir = repo_root / "build"
    if build_dir.is_dir():
        candidates.extend(sorted(build_dir.glob("*.hsaco")))
        candidates.extend(sorted(build_dir.glob("librmb_cpu_parity.*")))

    artifacts: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen or not path.is_file():
            continue
        seen.add(resolved)
        try:
            rel_name = resolved.relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel_name = path.as_posix()
        artifacts.append(
            {
                "path": rel_name,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )

    prov = cast(dict[str, Any], report.get("provenance", {}))
    return {
        "schema_version": "magic-box-attestation/v1",
        "gate": "gate1_offline_rocm",
        "overall_status": report.get("overall_status", "FAIL"),
        "generated_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_sha": prov.get("git_sha", "unknown"),
        "rocm_version": prov.get("rocm_version", "unavailable"),
        "artifacts": artifacts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Gate-1 JSON, Markdown, and SHA-256 attestation reports")
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="Directory containing Gate-1 stage outputs and ISA audit JSONs",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory for locating build/ and supply-chain lockfiles",
    )
    args = parser.parse_args(argv)

    reports_dir: Path = args.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    repo_root: Path = args.repo_root.resolve()

    report = build_gate1_report(reports_dir)
    json_out = reports_dir / "gate1_report.json"
    md_out = reports_dir / "gate1_summary.md"
    attestation_out = reports_dir / "gate1_attestation.json"

    json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_out.write_text(render_gate1_markdown(report), encoding="utf-8")

    attestation = build_gate1_attestation(report, reports_dir, repo_root)
    attestation_out.write_text(json.dumps(attestation, indent=2) + "\n", encoding="utf-8")

    print(
        f"generate_gate1_report: wrote {json_out}, {md_out}, and {attestation_out} "
        f"(overall_status={report['overall_status']}, attested={len(attestation['artifacts'])})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
