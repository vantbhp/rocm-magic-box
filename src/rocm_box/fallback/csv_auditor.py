# SPDX-License-Identifier: Apache-2.0
"""Offline AITER tuned CSV shape auditor for Dual-750B & CPX Multi-Tenant ROCm stacks."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from rocm_box.planner.schema import HypervisorStackConfig, QuantFormat, StrictModel

A8W8_GEMM_CSV = "a8w8_blockscale_tuned_gemm.csv"
A4W4_GEMM_CSV = "a4w4_blockscale_tuned_gemm.csv"
BF16_GEMM_CSV = "bf16_tuned_gemm.csv"
AWQ_GEMM_CSV = "w4a16_awq_tuned_gemm.csv"
TUNED_FMOE_CSV = "tuned_fmoe.csv"

_FALLBACK_LIBTYPES: frozenset[str] = frozenset({"", "torch", "pytorch", "fallback", "none"})


class ShapeAuditEntry(StrictModel):
    """Audit result for a single TP-sharded GEMM or Fused MoE shape."""

    island_id: str
    op_kind: Literal["gemm", "fmoe"]
    op_name: str
    csv_file: str
    dtype: str
    m: int
    n: int | None = None
    k: int | None = None
    num_experts: int | None = None
    top_k: int | None = None
    inter_dim: int | None = None
    model_dim: int | None = None
    matched: bool
    matched_backend: str | None = None


class CsvAuditReport(StrictModel):
    """Aggregate coverage report across all audited GEMM and FMoE shapes."""

    total_shapes: int
    matched_shapes: int
    missed_shapes: int
    hit_rate_pct: float
    entries: tuple[ShapeAuditEntry, ...]
    untuned_csv_path: str | None = None


def _normalize_dtype_family(dtype: str) -> str:
    """Normalize AITER and planner dtype strings into canonical families."""
    raw = dtype.strip().lower()
    if raw in {"mxfp4", "fp4", "fp4_e2m1", "a4w4"}:
        return "mxfp4"
    if raw in {"awq", "awq_int4", "int4", "w4a16"}:
        return "awq"
    if raw in {
        "fp8",
        "fp8_fnuz",
        "fp8_ocp",
        "mxfp8",
        "fp8_e4m3",
        "ocp_e4m3",
        "fnuz_e4m3",
        "float8_e4m3fn",
        "float8_e4m3fnuz",
        "a8w8",
    }:
        return "fp8"
    if raw in {"bf16", "bfloat16", "torch.bfloat16"}:
        return "bf16"
    return raw


def _load_gemm_csv(csv_path: Path) -> dict[tuple[int, int, int, str], str]:
    """Load tuned GEMM shapes from an AITER blockscale/BF16/AWQ CSV file."""
    table: dict[tuple[int, int, int, str], str] = {}
    if not csv_path.is_file():
        return table
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                m_val = int((row.get("M") or "").strip())
                n_val = int((row.get("N") or "").strip())
                k_val = int((row.get("K") or "").strip())
            except ValueError:
                continue
            libtype = (row.get("libtype") or "").strip()
            if libtype.lower() in _FALLBACK_LIBTYPES:
                continue
            dtype_family = _normalize_dtype_family(row.get("dtype") or "")
            table[(m_val, n_val, k_val, dtype_family)] = libtype
    return table


def _load_fmoe_csv(csv_path: Path) -> dict[tuple[int, int, int, int, int, str], str]:
    """Load tuned fused-MoE shapes from an AITER tuned_fmoe.csv file."""
    table: dict[tuple[int, int, int, int, int, str], str] = {}
    if not csv_path.is_file():
        return table
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                token_num = int((row.get("token_num") or "").strip())
                experts = int((row.get("E") or "").strip())
                topk = int((row.get("topk") or "").strip())
                inter_dim = int((row.get("inter_dim") or "").strip())
                model_dim = int((row.get("model_dim") or "").strip())
            except ValueError:
                continue
            kernel_name = (row.get("kernel_name") or "").strip()
            if kernel_name.lower() in _FALLBACK_LIBTYPES:
                continue
            dtype_family = _normalize_dtype_family(row.get("dtype") or "")
            table[(token_num, experts, topk, inter_dim, model_dim, dtype_family)] = kernel_name
    return table


def _write_untuned_csv(entries: Sequence[ShapeAuditEntry], output_path: Path) -> str:
    """Write an AITER gradlib-ready CSV listing unique untuned GEMM and FMoE shapes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[object, ...]] = set()
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "M",
                "N",
                "K",
                "dtype",
                "op_kind",
                "op_name",
                "E",
                "topk",
                "inter_dim",
                "model_dim",
                "island_id",
            ]
        )
        for entry in entries:
            if entry.matched:
                continue
            dedup_key = (
                entry.op_kind,
                entry.m,
                entry.n,
                entry.k,
                entry.dtype,
                entry.num_experts,
                entry.top_k,
                entry.inter_dim,
                entry.model_dim,
            )
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            writer.writerow(
                [
                    entry.m,
                    "" if entry.n is None else entry.n,
                    "" if entry.k is None else entry.k,
                    entry.dtype,
                    entry.op_kind,
                    entry.op_name,
                    "" if entry.num_experts is None else entry.num_experts,
                    "" if entry.top_k is None else entry.top_k,
                    "" if entry.inter_dim is None else entry.inter_dim,
                    "" if entry.model_dim is None else entry.model_dim,
                    entry.island_id,
                ]
            )
    return str(output_path)


def audit_stack_shapes(
    config: HypervisorStackConfig,
    csv_dir: Path,
    batch_sizes: Sequence[int] = (1, 2, 4, 8, 16, 32, 64, 128),
    emit_untuned_csv: Path | None = None,
) -> CsvAuditReport:
    """Audit all TP-sharded GEMM and FMoE shapes of a stack against AITER tuned CSVs."""
    if any(bs <= 0 for bs in batch_sizes):
        raise ValueError("All batch_sizes must be positive integers.")

    a8w8_table = _load_gemm_csv(csv_dir / A8W8_GEMM_CSV)
    a4w4_table = _load_gemm_csv(csv_dir / A4W4_GEMM_CSV)
    bf16_table = _load_gemm_csv(csv_dir / BF16_GEMM_CSV)
    awq_table = _load_gemm_csv(csv_dir / AWQ_GEMM_CSV)
    fmoe_table = _load_fmoe_csv(csv_dir / TUNED_FMOE_CSV)

    entries: list[ShapeAuditEntry] = []

    for vm in config.vms:
        workload = vm.workload
        if workload.hidden_size is None:
            continue

        hidden = workload.hidden_size
        tp = vm.tp_size
        inter = workload.intermediate_size or workload.moe_intermediate_size or (2 * hidden)

        # Route each QuantFormat to its exact AITER tuned GEMM table
        if workload.weight_dtype == QuantFormat.MXFP4:
            gemm_csv_name = A4W4_GEMM_CSV
            gemm_table = a4w4_table
            dtype_family = "mxfp4"
        elif workload.weight_dtype in (QuantFormat.AWQ_INT4, QuantFormat.INT4):
            gemm_csv_name = AWQ_GEMM_CSV
            gemm_table = awq_table
            dtype_family = "awq"
        elif workload.weight_dtype == QuantFormat.BF16:
            gemm_csv_name = BF16_GEMM_CSV
            gemm_table = bf16_table
            dtype_family = "bf16"
        else:
            gemm_csv_name = A8W8_GEMM_CSV
            gemm_table = a8w8_table
            dtype_family = "fp8"

        # Compute exact GQA qkv_proj & o_proj shapes when num_key_value_heads is known
        if (
            workload.num_attention_heads is not None
            and workload.num_key_value_heads is not None
        ):
            head_dim = (
                workload.head_dim
                if workload.head_dim is not None
                else max(1, hidden // workload.num_attention_heads)
            )
            qkv_out_dim = (
                workload.num_attention_heads + 2 * workload.num_key_value_heads
            ) * head_dim
            qkv_n = max(1, qkv_out_dim // tp)
            o_proj_k = max(1, (workload.num_attention_heads * head_dim) // tp)
        else:
            qkv_n = max(1, (3 * hidden) // tp)
            o_proj_k = max(1, hidden // tp)

        gemm_shapes: tuple[tuple[str, int, int], ...] = (
            ("qkv_proj", qkv_n, hidden),
            ("o_proj", hidden, o_proj_k),
            ("gate_up_proj", max(1, (2 * inter) // tp), hidden),
            ("down_proj", hidden, max(1, inter // tp)),
        )

        moe_inter = workload.moe_intermediate_size or workload.intermediate_size
        has_moe = (
            workload.num_experts is not None
            and workload.top_k is not None
            and moe_inter is not None
        )

        for m_val in batch_sizes:
            for op_name, n_dim, k_dim in gemm_shapes:
                backend = gemm_table.get((m_val, n_dim, k_dim, dtype_family))
                # Allow fallback lookup in a4w4_blockscale_tuned_gemm.csv for AWQ when custom csv_dir omits AWQ_GEMM_CSV
                if backend is None and dtype_family == "awq":
                    backend = a4w4_table.get((m_val, n_dim, k_dim, "awq")) or a4w4_table.get(
                        (m_val, n_dim, k_dim, "mxfp4")
                    )
                entries.append(
                    ShapeAuditEntry(
                        island_id=vm.vm_id,
                        op_kind="gemm",
                        op_name=op_name,
                        csv_file=gemm_csv_name,
                        dtype=dtype_family,
                        m=m_val,
                        n=n_dim,
                        k=k_dim,
                        matched=backend is not None,
                        matched_backend=backend,
                    )
                )

            if has_moe:
                assert workload.num_experts is not None
                assert workload.top_k is not None
                assert moe_inter is not None
                fmoe_key = (
                    m_val,
                    workload.num_experts,
                    workload.top_k,
                    moe_inter,
                    hidden,
                    dtype_family,
                )
                kernel = fmoe_table.get(fmoe_key)
                entries.append(
                    ShapeAuditEntry(
                        island_id=vm.vm_id,
                        op_kind="fmoe",
                        op_name="fused_moe",
                        csv_file=TUNED_FMOE_CSV,
                        dtype=dtype_family,
                        m=m_val,
                        num_experts=workload.num_experts,
                        top_k=workload.top_k,
                        inter_dim=moe_inter,
                        model_dim=hidden,
                        matched=kernel is not None,
                        matched_backend=kernel,
                    )
                )

    total_shapes = len(entries)
    matched_shapes = sum(1 for item in entries if item.matched)
    missed_shapes = total_shapes - matched_shapes
    hit_rate_pct = round((matched_shapes / total_shapes) * 100.0, 2) if total_shapes > 0 else 0.0

    untuned_csv_path: str | None = None
    if emit_untuned_csv is not None and missed_shapes > 0:
        untuned_csv_path = _write_untuned_csv(entries, emit_untuned_csv)

    return CsvAuditReport(
        total_shapes=total_shapes,
        matched_shapes=matched_shapes,
        missed_shapes=missed_shapes,
        hit_rate_pct=hit_rate_pct,
        entries=tuple(entries),
        untuned_csv_path=untuned_csv_path,
    )
