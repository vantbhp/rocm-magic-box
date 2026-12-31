# SPDX-License-Identifier: Apache-2.0
"""Module entrypoint enabling `python -m rocm_box`."""

from __future__ import annotations

from rocm_box.cli import app

if __name__ == "__main__":
    app()
