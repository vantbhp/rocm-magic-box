# SPDX-License-Identifier: Apache-2.0
"""End-to-end CLI tests for `rocm-box` across plan, emit, doctor, check-fallback, and help."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from rocm_box.cli import app

REPO_ROOT = Path(__file__).resolve().parent.parent
STACK_MI355X = REPO_ROOT / "configs" / "stacks" / "dual_750b_mi355x.yaml"
STACK_MI325X = REPO_ROOT / "configs" / "stacks" / "dual_750b_mi325x.yaml"
STACK_MI300X = REPO_ROOT / "configs" / "stacks" / "dual_750b_mi300x.yaml"
AITER_CSV_DIR = REPO_ROOT / "configs" / "aiter_csv"

runner = CliRunner()


def test_cli_help_lists_all_subcommands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    for cmd in ("plan", "emit", "audit-isa", "check-fallback", "doctor", "export-mesh"):
        assert cmd in result.output


def test_cli_plan_mi355x_json_and_strict() -> None:
    result = runner.invoke(app, ["plan", str(STACK_MI355X), "--json", "--strict"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["sku"] == "MI355X"
    assert payload["gfx_arch"] == "gfx950"
    assert payload["feasible"] is True
    assert payload["has_degraded_compute"] is False
    assert len(payload["islands"]) == 2
    assert all(isl["status"] == "OPTIMAL" for isl in payload["islands"])


def test_cli_plan_mi325x_json_and_strict() -> None:
    result = runner.invoke(app, ["plan", str(STACK_MI325X), "--json", "--strict"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["sku"] == "MI325X"
    assert payload["gfx_arch"] == "gfx942"
    assert payload["feasible"] is True
    assert payload["has_degraded_compute"] is False
    assert all(isl["status"] == "FEASIBLE" for isl in payload["islands"])


def test_cli_plan_mi300x_json_and_strict_degraded() -> None:
    res_json = runner.invoke(app, ["plan", str(STACK_MI300X), "--json"])
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.stdout)
    assert payload["sku"] == "MI300X"
    assert payload["gfx_arch"] == "gfx942"
    assert payload["feasible"] is True
    assert payload["has_degraded_compute"] is True

    # Strict mode exits 2 when MI300X runs MXFP4 via software dequantization
    res_strict = runner.invoke(app, ["plan", str(STACK_MI300X), "--strict"])
    assert res_strict.exit_code == 2, res_strict.output


def test_cli_plan_fp8_stack_oom_on_mi300x_override() -> None:
    result = runner.invoke(app, ["plan", str(STACK_MI325X), "--sku", "MI300X", "--json"])
    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    assert payload["sku"] == "MI300X"
    assert payload["feasible"] is False


def test_cli_plan_rich_table_renders_binary_and_decimal() -> None:
    result = runner.invoke(app, ["plan", str(STACK_MI355X)])
    assert result.exit_code == 0, result.output
    assert "MI355X" in result.output
    assert "GiB" in result.output
    assert "GB" in result.output


def test_cli_emit_writes_artifacts_to_tmp_path(tmp_path: Path) -> None:
    out_dir = tmp_path / "emitted_mi355x"
    result = runner.invoke(
        app,
        [
            "emit",
            str(STACK_MI355X),
            "--out-dir",
            str(out_dir),
            "--format",
            "all",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out_dir / "plan.json").is_file()
    assert (out_dir / "00_partition_amd_smi.sh").is_file()
    assert (out_dir / "docker-compose.yml").is_file()
    assert (out_dir / "launch_island_a.sh").is_file()
    assert (out_dir / "launch_island_b.sh").is_file()


def test_cli_emit_refuses_oom_and_no_allow_degraded(tmp_path: Path) -> None:
    res_oom = runner.invoke(
        app,
        ["emit", str(STACK_MI325X), "--sku", "MI300X", "--out-dir", str(tmp_path / "oom")],
    )
    assert res_oom.exit_code == 1, res_oom.output

    res_deg = runner.invoke(
        app,
        [
            "emit",
            str(STACK_MI300X),
            "--out-dir",
            str(tmp_path / "deg"),
            "--no-allow-degraded",
        ],
    )
    assert res_deg.exit_code == 1, res_deg.output


def test_cli_doctor_mock_topology_mi355x_json() -> None:
    result = runner.invoke(
        app,
        ["doctor", "--mock-topology", "mi355x", "--stack", str(STACK_MI355X), "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["mode"] == "mock"
    assert payload["sku"] == "MI355X"
    assert payload["gfx_arch"] == "gfx950"
    assert payload["overall_status"] == "PASS"
    assert len(payload["checks"]) == 8


def test_cli_check_fallback_csv_json() -> None:
    result = runner.invoke(
        app,
        [
            "check-fallback",
            "--stack",
            str(STACK_MI355X),
            "--aiter-csv-dir",
            str(AITER_CSV_DIR),
            "--strict",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["csv_audit"]["total_shapes"] == 80
    assert payload["csv_audit"]["missed_shapes"] == 0
    assert payload["fallback_detected"] is False
    assert payload["passed"] is True


def test_cli_check_fallback_log_strict_exit_code(tmp_path: Path) -> None:
    bad_log = tmp_path / "sglang_fallback.log"
    bad_log.write_text(
        "WARNING: AITER shape not found tuned config in a8w8_blockscale_tuned_gemm.csv, "
        "falling back to triton\n",
        encoding="utf-8",
    )
    result = runner.invoke(
        app,
        [
            "check-fallback",
            "--log-file",
            str(bad_log),
            "--strict",
            "--json",
        ],
    )
    assert result.exit_code == 2, result.output
    payload = json.loads(result.stdout)
    assert payload["fallback_detected"] is True
    assert payload["log_scan"]["fallback_count"] >= 1
    assert payload["log_scan"]["passed"] is False
