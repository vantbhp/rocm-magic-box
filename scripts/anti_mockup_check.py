# SPDX-License-Identifier: Apache-2.0
"""Repository-wide anti-mockup, secret-hygiene, and public-messaging gate."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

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

TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".sh",
        ".hip",
        ".hpp",
        ".cpp",
        ".h",
        ".c",
        ".yaml",
        ".yml",
        ".json",
        ".toml",
        ".md",
        ".txt",
        ".csv",
        ".cfg",
        ".ini",
    }
)

SCAN_DIRS_PLACEHOLDERS: tuple[str, ...] = (
    "src",
    "tests",
    "scripts",
    "kernels",
    "configs",
    "docker",
    ".github",
    "docs",
)
SCAN_FILES_PLACEHOLDERS: tuple[str, ...] = ("README.md", "CHANGELOG.md", "pyproject.toml")

SCAN_DIRS_ALL_TEXT: tuple[str, ...] = (
    "src",
    "tests",
    "scripts",
    "kernels",
    "configs",
    "docker",
    ".github",
    "docs",
)
SCAN_FILES_ALL_TEXT: tuple[str, ...] = (
    "README.md",
    "CHANGELOG.md",
    "pyproject.toml",
    ".gitleaks.toml",
)

# Build forbidden tokens dynamically so this file stays clean under self-scan.
_TOK_TODO = "TO" + "DO"
_TOK_FIXME = "FIX" + "ME"
_TOK_NOT_IMPL = "NotImplemented" + "Error"
_TOK_CYAN_HEX = "#00F" + "0FF"

PLACEHOLDER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PLACEHOLDER_TODO", re.compile(r"\b" + _TOK_TODO + r"\b")),
    ("PLACEHOLDER_FIXME", re.compile(r"\b" + _TOK_FIXME + r"\b")),
    ("PLACEHOLDER_NOT_IMPL", re.compile(r"\b" + _TOK_NOT_IMPL + r"\b")),
    ("DESIGN_HARDCODED_HEX", re.compile(re.escape(_TOK_CYAN_HEX), re.IGNORECASE)),
)

_SENSITIVE_W1 = "un" + "cens"
_SENSITIVE_W2 = "jail" + "break"
SENSITIVE_WORDING_PATTERN: re.Pattern[str] = re.compile(
    r"\b(" + _SENSITIVE_W1 + r"[a-z]*|" + _SENSITIVE_W2 + r"[a-z]*)\b",
    re.IGNORECASE,
)

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SECRET_GH_OAUTH", re.compile(r"\b" + "gh" + "o_" + r"[A-Za-z0-9_]{12,}")),
    ("SECRET_GH_PAT", re.compile(r"\b" + "gh" + "p_" + r"[A-Za-z0-9_]{12,}")),
    ("SECRET_AWS_KEY", re.compile(r"\b" + "AK" + "IA" + r"[0-9A-Z]{16}\b")),
    (
        "SECRET_PRIVATE_KEY",
        re.compile("BEGIN " + r"(RSA|EC|OPENSSH) PRIVATE KEY"),
    ),
    ("SECRET_API_SK", re.compile(r"\b" + "sk" + r"-[A-Za-z0-9]{20,}\b")),
)

UNCONDITIONAL_SKIP_RE: re.Pattern[str] = re.compile(r"^\s*@pytest\.mark\.skip\b(?!if)")
HARDWARE_MARKER_RE: re.Pattern[str] = re.compile(
    r"@pytest\.mark\.(rocm_offline_docker|gate2_silicon)\b"
)


@dataclass(frozen=True)
class Violation:
    """Single hygiene violation recorded during repository scan."""

    rule: str
    path: str
    line: int
    detail: str


def _iter_target_files(
    root: Path,
    dirs: tuple[str, ...],
    top_files: tuple[str, ...],
) -> list[Path]:
    found: list[Path] = []
    for name in top_files:
        candidate = root / name
        if candidate.is_file():
            found.append(candidate)

    for rel_dir in dirs:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if any(part in SKIP_DIR_NAMES for part in path.relative_to(root).parts):
                continue
            if path.suffix.lower() in TEXT_EXTENSIONS or path.name == "Dockerfile.rocm-offline":
                found.append(path)

    return sorted(set(found))


def _check_unconditional_pytest_skip(rel_path: str, lines: list[str]) -> list[Violation]:
    violations: list[Violation] = []
    for idx, line in enumerate(lines):
        if not UNCONDITIONAL_SKIP_RE.search(line):
            continue
        # Collect contiguous decorator block surrounding this line.
        start = idx
        while start > 0 and lines[start - 1].lstrip().startswith("@"):
            start -= 1
        end = idx
        while end + 1 < len(lines) and lines[end + 1].lstrip().startswith("@"):
            end += 1
        block = "\n".join(lines[start : end + 1])
        if not HARDWARE_MARKER_RE.search(block):
            violations.append(
                Violation(
                    rule="UNCONDITIONAL_PYTEST_SKIP",
                    path=rel_path,
                    line=idx + 1,
                    detail="Unconditional @pytest.mark.skip without rocm_offline_docker or gate2_silicon marker",
                )
            )
    return violations


def run_anti_mockup_check(root: Path) -> tuple[int, list[Violation]]:
    """Scan repository files and return (scanned_file_count, violations)."""
    placeholder_files = set(
        _iter_target_files(root, SCAN_DIRS_PLACEHOLDERS, SCAN_FILES_PLACEHOLDERS)
    )
    all_text_files = _iter_target_files(root, SCAN_DIRS_ALL_TEXT, SCAN_FILES_ALL_TEXT)
    violations: list[Violation] = []

    for path in all_text_files:
        rel_path = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        lines = text.splitlines()

        check_placeholders = path in placeholder_files
        is_test_py = path.suffix == ".py" and rel_path.startswith("tests/")

        for line_no, line in enumerate(lines, start=1):
            if check_placeholders:
                for rule, pattern in PLACEHOLDER_PATTERNS:
                    if pattern.search(line):
                        violations.append(
                            Violation(
                                rule=rule,
                                path=rel_path,
                                line=line_no,
                                detail=f"Forbidden token matched {rule}",
                            )
                        )

            if SENSITIVE_WORDING_PATTERN.search(line):
                violations.append(
                    Violation(
                        rule="SENSITIVE_PUBLIC_WORDING",
                        path=rel_path,
                        line=line_no,
                        detail="Sensitive public-repo wording detected",
                    )
                )

            for rule, pattern in SECRET_PATTERNS:
                if pattern.search(line):
                    violations.append(
                        Violation(
                            rule=rule,
                            path=rel_path,
                            line=line_no,
                            detail=f"Potential secret pattern matched {rule}",
                        )
                    )

        if is_test_py:
            violations.extend(_check_unconditional_pytest_skip(rel_path, lines))

    return len(all_text_files), violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Anti-mockup and public-hygiene gate")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory",
    )
    args = parser.parse_args(argv)
    root: Path = args.root.resolve()

    scanned_count, violations = run_anti_mockup_check(root)
    if violations:
        print(
            f"anti_mockup_check: FAIL ({len(violations)} violation(s) across {scanned_count} file(s))"
        )
        for v in violations:
            print(f"  [{v.rule}] {v.path}:{v.line} - {v.detail}")
        return 1

    print(f"anti_mockup_check: PASS (0 violations across {scanned_count} scanned file(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
