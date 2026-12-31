# SPDX-License-Identifier: Apache-2.0
"""Command-line interface (`rocm-box`) for planning, emitting, auditing, and diagnosing AMD Instinct stacks."""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rocm_box.doctor import DoctorReport, run_doctor
from rocm_box.fallback.csv_auditor import CsvAuditReport, audit_stack_shapes
from rocm_box.fallback.log_scanner import LogAuditReport, scan_sglang_log
from rocm_box.planner.calculator import load_stack_config, plan_stack
from rocm_box.planner.emitter import emit_stack_artifacts
from rocm_box.planner.mesh_export import VALID_COST_TIERS, render_mesh_export_yaml
from rocm_box.planner.schema import (
    DEC_GB_TO_GIB,
    AcceleratorSKU,
    Diagnostic,
    PlanResult,
    Severity,
    VmStatus,
)
from rocm_box.verifier.isa_auditor import HsacoAuditReport, audit_hsaco

app = typer.Typer(
    name="rocm-box",
    help=(
        "VMware for AI Inference — GPU Hypervisor Planner (SPX/DPX/QPX/CPX), "
        "AITER Fallback Guard, Hardware Doctor & Offline ISA Auditor for AMD Instinct (gfx942 / gfx950)."
    ),
    no_args_is_help=True,
)

console = Console()
err_console = Console(stderr=True)


class EmitFormat(StrEnum):
    """Supported deployment artifact emission formats."""

    COMPOSE = "compose"
    SCRIPTS = "scripts"
    ALL = "all"


class TargetArch(StrEnum):
    """Supported AMD CDNA GPU ISA target architectures."""

    GFX942 = "gfx942"
    GFX950 = "gfx950"


VALID_MOCK_TOPOLOGIES: frozenset[str] = frozenset({"mi300x", "mi325x", "mi350x", "mi355x"})


def _status_style(status: str) -> str:
    upper = status.upper()
    if upper in {"OPTIMAL", "PASS", "PASSED", "OK", "CLEAN"}:
        return f"[bold green]{upper}[/bold green]"
    if upper in {"FEASIBLE", "INFO", "SKIP", "SKIPPED"}:
        return f"[cyan]{upper}[/cyan]"
    if upper in {"TIGHT", "WARN", "WARNING", "DEGRADED_COMPUTE"}:
        return f"[bold yellow]{upper}[/bold yellow]"
    return f"[bold red]{upper}[/bold red]"


def _severity_style(severity: Severity) -> str:
    if severity == Severity.ERROR:
        return "[bold red]ERROR[/bold red]"
    if severity == Severity.WARN:
        return "[bold yellow]WARN[/bold yellow]"
    return "[cyan]INFO[/cyan]"


def _to_emit_literal(fmt: EmitFormat) -> Literal["compose", "scripts", "all"]:
    if fmt == EmitFormat.COMPOSE:
        return "compose"
    if fmt == EmitFormat.SCRIPTS:
        return "scripts"
    return "all"


def _parse_batch_sizes(raw: str) -> list[int]:
    parts = [token.strip() for token in raw.split(",") if token.strip()]
    if not parts:
        raise ValueError("Batch sizes list cannot be empty.")
    values: list[int] = []
    for token in parts:
        val = int(token)
        if val <= 0:
            raise ValueError(f"Batch size must be positive, got {val}.")
        values.append(val)
    return values


def _collect_all_diagnostics(plan: PlanResult) -> list[Diagnostic]:
    seen: set[tuple[str, str, str | None, str]] = set()
    ordered: list[Diagnostic] = []
    for diag in plan.diagnostics:
        key = (diag.code, diag.severity.value, diag.island_id, diag.message)
        if key not in seen:
            seen.add(key)
            ordered.append(diag)
    for island in plan.islands:
        for diag in island.diagnostics:
            key = (diag.code, diag.severity.value, diag.island_id, diag.message)
            if key not in seen:
                seen.add(key)
                ordered.append(diag)
    return ordered


def _render_plan(plan: PlanResult) -> None:
    part_str = f"{plan.partition.compute_mode.value}+{plan.partition.memory_mode.value}"
    rec_part_str = (
        f"{plan.recommended_partition.compute_mode.value}+"
        f"{plan.recommended_partition.memory_mode.value}"
    )
    overall = "FEASIBLE" if plan.feasible else "INFEASIBLE / OOM"
    header = (
        f"[bold]Stack:[/bold] {plan.stack_name}  |  "
        f"[bold]Topology:[/bold] {plan.deployment_topology} ({plan.physical_gpus}x {plan.sku.value} / {plan.gfx_arch.value})  |  "
        f"[bold]Partition:[/bold] {part_str} (rec: {rec_part_str})  |  "
        f"[bold]XCDs:[/bold] {plan.allocated_xcds}/{plan.total_xcds} "
        f"({plan.allocated_logical_devices}/{plan.total_logical_devices} slices @ {plan.slice_hbm_gib:.1f} GiB)  |  "
        f"[bold]Overall:[/bold] {_status_style(overall)}"
    )
    console.print(Panel(header, title="rocm-box GPU Hypervisor Plan", expand=False))

    table = Table(show_header=True, header_style="bold")
    table.add_column("AI VM / Island")
    table.add_column("Quant / Role")
    table.add_column("Slices (XCDs)")
    table.add_column("HBM (GiB / GB)", justify="right")
    table.add_column("Weights (GiB / GB)", justify="right")
    table.add_column("Pre-KV %", justify="right")
    table.add_column("Avail KV (GiB)", justify="right")
    table.add_column("Max KV Tokens", justify="right")
    table.add_column("Status")

    for isl in plan.islands:
        total_gb_dec = isl.total_hbm_gib / DEC_GB_TO_GIB
        gpu_str = ",".join(str(g) for g in isl.gpu_indices)
        weight_note = f"{isl.total_weights_hbm_gib:.1f} / {isl.total_weights_gb_dec:.1f}"
        if isl.engram_host_ram_gib > 0.0:
            weight_note += f"\n(+{isl.engram_host_ram_gib:.1f} GiB host)"
        table.add_row(
            f"{isl.island_id}\n{isl.name}",
            f"{isl.weight_dtype.value}\n({isl.role})",
            f"[{gpu_str}] ({isl.xcd_slices_allocated} XCD, N{isl.numa_node})",
            f"{isl.total_hbm_gib:.1f} / {total_gb_dec:.1f}",
            weight_note,
            f"{isl.pre_kv_utilization_pct:.1f}%",
            f"{isl.available_kv_gib:.1f}",
            f"{isl.max_kv_tokens:,}",
            _status_style(isl.status.value),
        )

    console.print(table)

    diagnostics = _collect_all_diagnostics(plan)
    if diagnostics:
        diag_table = Table(title="Diagnostics", show_header=True, header_style="bold")
        diag_table.add_column("Severity")
        diag_table.add_column("Code")
        diag_table.add_column("Island")
        diag_table.add_column("Message")
        diag_table.add_column("Remediation")
        for diag in diagnostics:
            diag_table.add_row(
                _severity_style(diag.severity),
                diag.code,
                diag.island_id or "node",
                diag.message,
                diag.remediation or "-",
            )
        console.print(diag_table)


def _has_strict_plan_warnings(plan: PlanResult) -> bool:
    if plan.has_degraded_compute:
        return True
    return any(
        vm.status in (VmStatus.TIGHT, VmStatus.DEGRADED_COMPUTE) for vm in plan.vms
    )


def _is_plan_oom(plan: PlanResult) -> bool:
    if not plan.feasible:
        return True
    return any(vm.status in (VmStatus.OOM, VmStatus.INCOMPATIBLE) for vm in plan.vms)


@app.command("plan")
def plan_cmd(
    stack_yaml: Annotated[
        Path,
        typer.Argument(
            exists=True,
            readable=True,
            help="Path to a Dual-750B stack YAML configuration file.",
        ),
    ],
    sku: Annotated[
        AcceleratorSKU | None,
        typer.Option("--sku", case_sensitive=False, help="Override target AMD Instinct SKU."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit deterministic JSON output to stdout."),
    ] = False,
    strict: Annotated[
        bool,
        typer.Option(
            "--strict",
            help="Exit 2 when any island is TIGHT or DEGRADED_COMPUTE.",
        ),
    ] = False,
) -> None:
    """Compute deterministic HBM, KV-cache, and xGMI topology plan for an 8-GPU AMD Instinct node."""
    try:
        config = load_stack_config(stack_yaml)
        plan = plan_stack(config, sku_override=sku)
    except Exception as exc:
        err_console.print(f"[bold red]Plan error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(plan.model_dump_json(indent=2))
    else:
        _render_plan(plan)

    if _is_plan_oom(plan):
        raise typer.Exit(code=1)
    if strict and _has_strict_plan_warnings(plan):
        raise typer.Exit(code=2)


@app.command("emit")
def emit_cmd(
    stack_yaml: Annotated[
        Path,
        typer.Argument(
            exists=True,
            readable=True,
            help="Path to a Dual-750B stack YAML configuration file.",
        ),
    ],
    out_dir: Annotated[
        Path,
        typer.Option("--out-dir", help="Destination directory for emitted deployment artifacts."),
    ],
    sku: Annotated[
        AcceleratorSKU | None,
        typer.Option("--sku", case_sensitive=False, help="Override target AMD Instinct SKU."),
    ] = None,
    fmt: Annotated[
        EmitFormat,
        typer.Option(
            "--format",
            case_sensitive=False,
            help="Artifact format: compose, scripts, or all.",
        ),
    ] = EmitFormat.ALL,
    allow_degraded: Annotated[
        bool,
        typer.Option(
            "--allow-degraded/--no-allow-degraded",
            help="Permit emitting artifacts when an island has DEGRADED_COMPUTE status.",
        ),
    ] = True,
) -> None:
    """Emit isolated 4+4 Docker Compose manifests and launch scripts from a validated stack plan."""
    try:
        config = load_stack_config(stack_yaml)
        plan = plan_stack(config, sku_override=sku)
    except Exception as exc:
        err_console.print(f"[bold red]Config/plan error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if _is_plan_oom(plan):
        err_console.print(
            f"[bold red]Refusing to emit:[/bold red] Stack '{plan.stack_name}' is OOM / "
            f"infeasible on {plan.sku.value}."
        )
        for vm in plan.vms:
            if vm.status == VmStatus.OOM:
                err_console.print(
                    f"  - {vm.vm_id} ({vm.name}): avail KV = {vm.available_kv_gib:.1f} GiB"
                )
        raise typer.Exit(code=1)

    if not allow_degraded and plan.has_degraded_compute:
        err_console.print(
            f"[bold red]Refusing to emit:[/bold red] Stack '{plan.stack_name}' has "
            f"DEGRADED_COMPUTE islands on {plan.sku.value} and --no-allow-degraded was requested."
        )
        raise typer.Exit(code=1)

    try:
        emitted = emit_stack_artifacts(
            config,
            plan,
            out_dir,
            fmt=_to_emit_literal(fmt),
            allow_degraded=allow_degraded,
        )
    except Exception as exc:
        err_console.print(f"[bold red]Emit error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Emitted Artifacts ({plan.sku.value} / {fmt.value})", show_header=True)
    table.add_column("File")
    for path in emitted:
        table.add_row(str(path))
    console.print(table)


def _render_isa_audit(report: HsacoAuditReport) -> None:
    verdict = "PASS" if report.passed else "FAIL"
    console.print(
        Panel(
            f"[bold]HSACO:[/bold] {report.hsaco_path}  |  "
            f"[bold]Arch:[/bold] {report.arch.value}  |  "
            f"[bold]Verdict:[/bold] {_status_style(verdict)}",
            title="rocm-box Offline AMDHSA ISA Audit",
            expand=False,
        )
    )

    table = Table(show_header=True, header_style="bold")
    table.add_column("Kernel")
    table.add_column("VGPR", justify="right")
    table.add_column("AGPR", justify="right")
    table.add_column("SGPR", justify="right")
    table.add_column("LDS (B)", justify="right")
    table.add_column("Scratch (B)", justify="right")
    table.add_column("Waves/SIMD", justify="right")
    table.add_column("Vec Loads", justify="right")
    table.add_column("Failed Rules")

    for k in report.kernels:
        failed_str = ", ".join(k.failed_rule_ids) if k.failed_rule_ids else "-"
        table.add_row(
            k.kernel_name,
            str(k.vgpr_count),
            str(k.agpr_count),
            str(k.sgpr_count),
            str(k.group_segment_fixed_size),
            str(k.private_segment_fixed_size),
            str(k.estimated_waves_per_simd),
            str(k.opcode_stats.vector_global_loads),
            failed_str,
        )
    console.print(table)


@app.command("audit-isa")
def audit_isa_cmd(
    hsaco_path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            readable=True,
            help="Path to compiled AMDHSA .hsaco binary.",
        ),
    ],
    arch: Annotated[
        TargetArch,
        typer.Option("--arch", case_sensitive=False, help="Target AMD GPU ISA (gfx942 or gfx950)."),
    ],
    max_vgprs: Annotated[
        int,
        typer.Option("--max-vgprs", min=1, max=256, help="Maximum permitted VGPRs per lane."),
    ] = 128,
    min_waves: Annotated[
        int,
        typer.Option("--min-waves", min=1, max=16, help="Minimum required waves per SIMD."),
    ] = 4,
    allow_no_vec: Annotated[
        bool,
        typer.Option("--allow-no-vec", help="Allow kernels without vectorized global/buffer loads."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON output to stdout."),
    ] = False,
) -> None:
    """Audit compiled .hsaco ELF notes and ISA disassembly for register spills and occupancy."""
    try:
        report = audit_hsaco(
            hsaco_path,
            arch.value,
            max_vgprs=max_vgprs,
            min_waves_per_simd=min_waves,
            require_vector_load=not allow_no_vec,
        )
    except Exception as exc:
        err_console.print(f"[bold red]ISA audit error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        _render_isa_audit(report)

    if not report.passed:
        raise typer.Exit(code=1)


def _render_fallback_summary(
    csv_report: CsvAuditReport | None,
    log_report: LogAuditReport | None,
    fallback_detected: bool,
) -> None:
    verdict = "WARN" if fallback_detected else "PASS"
    label = "FALLBACK RISK DETECTED" if fallback_detected else "CLEAN"
    console.print(
        Panel(
            f"[bold]Fallback Guard Verdict:[/bold] {_status_style(verdict)} ({label})",
            title="rocm-box AITER Fallback Guard",
            expand=False,
        )
    )

    if csv_report is not None:
        csv_table = Table(title="AITER Tuned-Shape CSV Audit", show_header=True, header_style="bold")
        csv_table.add_column("Metric")
        csv_table.add_column("Value", justify="right")
        csv_table.add_row("Total Shapes", str(csv_report.total_shapes))
        csv_table.add_row("Matched Shapes", str(csv_report.matched_shapes))
        csv_table.add_row("Missed Shapes", str(csv_report.missed_shapes))
        csv_table.add_row("Hit Rate", f"{csv_report.hit_rate_pct:.2f}%")
        if csv_report.untuned_csv_path:
            csv_table.add_row("Untuned CSV Emitted", csv_report.untuned_csv_path)
        console.print(csv_table)

    if log_report is not None:
        log_table = Table(title="SGLang Runtime Log Scan", show_header=True, header_style="bold")
        log_table.add_column("Metric")
        log_table.add_column("Value", justify="right")
        log_table.add_row("Lines Scanned", str(log_report.lines_scanned))
        log_table.add_row("Hard Fallbacks", str(log_report.fallback_count))
        log_table.add_row("Confirmed AITER Hits", str(log_report.aiter_confirmed_hits))
        log_table.add_row(
            "Positive Confirmation",
            "PASS" if log_report.positive_confirmation_passed else "FAIL",
        )
        console.print(log_table)

        if log_report.findings:
            find_table = Table(title="Log Findings", show_header=True, header_style="bold")
            find_table.add_column("Line", justify="right")
            find_table.add_column("Severity")
            find_table.add_column("Rule")
            find_table.add_column("Excerpt")
            for f in log_report.findings:
                find_table.add_row(
                    str(f.line_no),
                    _status_style(f.severity),
                    f.rule_id,
                    f.excerpt,
                )
            console.print(find_table)


@app.command("check-fallback")
def check_fallback_cmd(
    stack: Annotated[
        Path | None,
        typer.Option(
            "--stack",
            exists=True,
            readable=True,
            help="Stack YAML config for static AITER tuned-shape CSV audit.",
        ),
    ] = None,
    aiter_csv_dir: Annotated[
        Path | None,
        typer.Option(
            "--aiter-csv-dir",
            exists=True,
            file_okay=False,
            help="Directory containing AITER tuned-shape CSV files.",
        ),
    ] = None,
    batch_sizes: Annotated[
        str,
        typer.Option(
            "--batch-sizes",
            help="Comma-separated batch sizes to audit against AITER CSVs.",
        ),
    ] = "1,2,4,8,16,32,64,128",
    emit_untuned_csv: Annotated[
        Path | None,
        typer.Option(
            "--emit-untuned-csv",
            help="Optional path to emit untuned GEMM/MoE shapes for AITER tuning.",
        ),
    ] = None,
    log_file: Annotated[
        Path | None,
        typer.Option(
            "--log-file",
            exists=True,
            readable=True,
            help="SGLang runtime log file to scan for silent Triton/PyTorch fallbacks.",
        ),
    ] = None,
    min_aiter_hits: Annotated[
        int,
        typer.Option(
            "--min-aiter-hits",
            min=0,
            help="Minimum required AITER dispatch confirmations in log scan.",
        ),
    ] = 0,
    strict: Annotated[
        bool,
        typer.Option(
            "--strict",
            help="Exit 2 when untuned shapes or runtime fallbacks are detected.",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON output to stdout."),
    ] = False,
) -> None:
    """Audit AITER tuned-shape CSV coverage and scan SGLang logs for silent fallback paths."""
    if (stack is None) != (aiter_csv_dir is None):
        err_console.print(
            "[bold red]Invalid options:[/bold red] --stack and --aiter-csv-dir must be provided together."
        )
        raise typer.Exit(code=1)

    if stack is None and log_file is None:
        err_console.print(
            "[bold red]Invalid options:[/bold red] Provide --stack + --aiter-csv-dir and/or --log-file."
        )
        raise typer.Exit(code=1)

    try:
        parsed_batches = _parse_batch_sizes(batch_sizes)
    except ValueError as exc:
        err_console.print(f"[bold red]Invalid --batch-sizes:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    csv_report: CsvAuditReport | None = None
    log_report: LogAuditReport | None = None
    fallback_detected = False

    if stack is not None and aiter_csv_dir is not None:
        try:
            config = load_stack_config(stack)
            csv_report = audit_stack_shapes(
                config,
                aiter_csv_dir,
                batch_sizes=parsed_batches,
                emit_untuned_csv=emit_untuned_csv,
            )
        except Exception as exc:
            err_console.print(f"[bold red]CSV audit error:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc
        if csv_report.missed_shapes > 0:
            fallback_detected = True

    if log_file is not None:
        try:
            log_text = log_file.read_text(encoding="utf-8", errors="replace")
            log_report = scan_sglang_log(log_text, min_aiter_hits=min_aiter_hits)
        except Exception as exc:
            err_console.print(f"[bold red]Log scan error:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc
        if not log_report.passed:
            fallback_detected = True

    csv_payload: dict[str, Any] | None = (
        csv_report.model_dump(mode="json") if csv_report is not None else None
    )
    log_payload: dict[str, Any] | None = None
    if log_report is not None:
        log_payload = log_report.model_dump(mode="json")
        log_payload["passed"] = log_report.passed

    combined: dict[str, Any] = {
        "csv_audit": csv_payload,
        "log_scan": log_payload,
        "fallback_detected": fallback_detected,
        "passed": not fallback_detected,
        "strict": strict,
    }

    if json_output:
        typer.echo(json.dumps(combined, indent=2))
    else:
        _render_fallback_summary(csv_report, log_report, fallback_detected)

    if strict and fallback_detected:
        raise typer.Exit(code=2)


def _render_doctor_report(report: DoctorReport) -> None:
    console.print(
        Panel(
            f"[bold]Mode:[/bold] {report.mode}  |  "
            f"[bold]SKU:[/bold] {report.sku} ({report.gfx_arch})  |  "
            f"[bold]Status:[/bold] {_status_style(report.overall_status)}",
            title="rocm-box Hardware & Topology Doctor",
            expand=False,
        )
    )

    table = Table(show_header=True, header_style="bold")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail")
    table.add_column("Remediation")
    for chk in report.checks:
        table.add_row(
            chk.check_id,
            _status_style(chk.status),
            chk.detail,
            chk.remediation or "-",
        )
    console.print(table)


@app.command("doctor")
def doctor_cmd(
    mock_topology: Annotated[
        str | None,
        typer.Option(
            "--mock-topology",
            help="Simulate an AMD Instinct topology (mi300x|mi325x|mi350x|mi355x).",
        ),
    ] = None,
    stack: Annotated[
        Path | None,
        typer.Option(
            "--stack",
            exists=True,
            readable=True,
            help="Optional stack/preset YAML to validate against the detected or mock topology.",
        ),
    ] = None,
    current_partition: Annotated[
        str | None,
        typer.Option(
            "--current-partition",
            help="Simulate or override current host XCD partition (e.g. 'SPX+NPS1' or 'CPX+NPS4').",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON output to stdout."),
    ] = False,
) -> None:
    """Audit AMD Instinct XCD partitions, NUMA/xGMI isolation, and runtime environment."""
    norm_mock: str | None = None
    if mock_topology is not None:
        norm_mock = mock_topology.strip().lower()
        if norm_mock not in VALID_MOCK_TOPOLOGIES:
            err_console.print(
                f"[bold red]Invalid --mock-topology:[/bold red] '{mock_topology}'. "
                f"Expected one of: {', '.join(sorted(VALID_MOCK_TOPOLOGIES))}."
            )
            raise typer.Exit(code=1)

    try:
        stack_cfg = load_stack_config(stack) if stack is not None else None
        report = run_doctor(
            mock_topology=norm_mock,
            stack_config=stack_cfg,
            current_partition=current_partition,
        )
    except Exception as exc:
        err_console.print(f"[bold red]Doctor error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        _render_doctor_report(report)

    if report.overall_status == "FAIL":
        raise typer.Exit(code=1)


@app.command("export-mesh")
def export_mesh_cmd(
    stack_yaml: Annotated[
        Path,
        typer.Argument(
            exists=True,
            readable=True,
            help="Path to a validated rocm-magic-box stack YAML file.",
        ),
    ],
    node_id: Annotated[
        str | None,
        typer.Option(
            "--node-id",
            help="Override mesh node_id slug (default: amd-<sku>-<partition>-01).",
        ),
    ] = None,
    tailscale_ip: Annotated[
        str,
        typer.Option(
            "--tailscale-ip",
            help="Private Tailscale CGNAT, RFC1918, or loopback IP for backend slice endpoints.",
        ),
    ] = "100.64.20.1",
    cost_tier: Annotated[
        str,
        typer.Option(
            "--cost-tier",
            help="Ordinal cost tier: spot_burst, economy, workhorse, or flagship.",
        ),
    ] = "workhorse",
    sku: Annotated[
        AcceleratorSKU | None,
        typer.Option("--sku", case_sensitive=False, help="Optional target AMD Instinct SKU override."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help="Optional destination YAML file path (prints to stdout if omitted).",
        ),
    ] = None,
    fragment: Annotated[
        bool,
        typer.Option(
            "--fragment",
            help="Emit a reusable magic-box-node/v1 fragment instead of standalone magic-box-mesh/v1 MeshConfig.",
        ),
    ] = False,
) -> None:
    """Export a validated AMD Instinct stack as a `magic-box-mesh/v1` or `magic-box-node/v1` YAML."""
    norm_cost = cost_tier.strip().lower()
    if norm_cost not in VALID_COST_TIERS:
        err_console.print(
            f"[bold red]Invalid --cost-tier:[/bold red] '{cost_tier}'. "
            f"Expected one of: {', '.join(sorted(VALID_COST_TIERS))}."
        )
        raise typer.Exit(code=1)

    try:
        config = load_stack_config(stack_yaml)
        rendered = render_mesh_export_yaml(
            config,
            sku_override=sku,
            node_id=node_id,
            tailscale_ip=tailscale_ip,
            cost_tier=norm_cost,
            fragment=fragment,
            stack_path=stack_yaml,
        )
    except Exception as exc:
        err_console.print(f"[bold red]Mesh export error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        console.print(f"[bold green]Exported mesh YAML:[/bold green] {output}")
    else:
        typer.echo(rendered, nl=False)
