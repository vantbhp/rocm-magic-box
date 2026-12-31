# SPDX-License-Identifier: Apache-2.0
"""Verify Apache-2.0 SPDX license headers across all source, test, script, kernel, and config files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SPDX_TOKEN = "SPDX-License-Identifier: Apache-2.0"
TARGET_DIRS: tuple[str, ...] = (
    "src",
    "tests",
    "scripts",
    "kernels",
    "configs",
    "docker",
    ".github",
)
TARGET_EXTENSIONS: frozenset[str] = frozenset(
    {".py", ".sh", ".hip", ".hpp", ".cpp", ".yaml", ".yml", ".txt"}
)
TARGET_EXACT_NAMES: frozenset[str] = frozenset({"Dockerfile.rocm-offline"})
SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "build",
        "reports",
        "dist",
    }
)
HEADER_LINE_WINDOW = 5


def check_spdx_headers(root: Path) -> tuple[int, list[str]]:
    """Return (checked_file_count, missing_relative_paths)."""
    checked = 0
    missing: list[str] = []

    for rel_dir in TARGET_DIRS:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(root).parts
            if any(part in SKIP_DIR_NAMES for part in rel_parts):
                continue
            if path.suffix.lower() not in TARGET_EXTENSIONS and path.name not in TARGET_EXACT_NAMES:
                continue
            checked += 1
            head_lines = path.read_text(encoding="utf-8").splitlines()[:HEADER_LINE_WINDOW]
            if not any(SPDX_TOKEN in line for line in head_lines):
                missing.append(path.relative_to(root).as_posix())

    return checked, missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check Apache-2.0 SPDX headers")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory",
    )
    args = parser.parse_args(argv)
    root: Path = args.root.resolve()

    checked, missing = check_spdx_headers(root)
    if missing:
        print(f"check_spdx: FAIL ({len(missing)} of {checked} file(s) missing '{SPDX_TOKEN}')")
        for rel in missing:
            print(f"  MISSING SPDX: {rel}")
        return 1

    print(f"check_spdx: PASS ({checked} file(s) verified with '{SPDX_TOKEN}')")
    return 0


if __name__ == "__main__":
    sys.exit(main())
