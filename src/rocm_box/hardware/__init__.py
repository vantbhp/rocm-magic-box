# SPDX-License-Identifier: Apache-2.0
"""AMD Instinct hardware profiles and reference comparison baselines."""

from rocm_box.hardware.profiles import (
    HARDWARE_PROFILES,
    REFERENCE_BASELINES,
    HardwareProfile,
    ReferenceBaseline,
    get_hardware_profile,
)

__all__ = [
    "HARDWARE_PROFILES",
    "REFERENCE_BASELINES",
    "HardwareProfile",
    "ReferenceBaseline",
    "get_hardware_profile",
]
