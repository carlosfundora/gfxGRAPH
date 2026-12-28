"""Early gfx1031 -> gfx1030 HSA target normalization for supported RDNA2 cards.

This module intentionally uses only the Python standard library so it can run before
PyTorch or the HIP runtime is imported/initialized.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

_HSA_OVERRIDE = "HSA_OVERRIDE_GFX_VERSION"
_GFX1030_OVERRIDE = "10.3.0"
_AMD_VENDOR = "0x1002"
# Keep this aligned with the native/Rust policy: RX 6700 XT (Navi 22) plus Navi 21 IDs.
_GFX1030_OVERRIDE_DEVICE_IDS = {"0x73df", "0x73a5", "0x73a0", "0x73bf"}
_late_runtime_initialization = False


def _read_lower(path: Path) -> str:
    try:
        return path.read_text().strip().lower()
    except OSError:
        return ""


def physical_gpu_needs_gfx1030_override(drm_root: Path = Path("/sys/class/drm")) -> bool:
    """Return True for the AMD PCI IDs intentionally deployed as gfx1030."""
    for card in drm_root.glob("card*/device"):
        if _read_lower(card / "vendor") != _AMD_VENDOR:
            continue
        if _read_lower(card / "device") in _GFX1030_OVERRIDE_DEVICE_IDS:
            return True
    return False


def _torch_hip_runtime_initialized() -> bool:
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    cuda = getattr(torch, "cuda", None)
    if cuda is None:
        return False
    is_initialized = getattr(cuda, "is_initialized", None)
    if not callable(is_initialized):
        return False
    try:
        return bool(is_initialized())
    except Exception:
        return False


def prepare_gfx1030_hsa_override() -> bool:
    """Set the default override before HIP initialization when needed and still safe.

    Returns True only when this call set the environment variable. An existing user
    value is never replaced.
    """
    global _late_runtime_initialization
    if _HSA_OVERRIDE in os.environ:
        return False
    if not physical_gpu_needs_gfx1030_override():
        return False
    if _torch_hip_runtime_initialized():
        _late_runtime_initialization = True
        return False
    os.environ[_HSA_OVERRIDE] = _GFX1030_OVERRIDE
    return True


def require_gfx1030_hsa_override_ready() -> None:
    """Fail if a required override was discovered only after HIP initialized."""
    prepare_gfx1030_hsa_override()
    if _late_runtime_initialization:
        raise RuntimeError(
            "gfxGRAPH detected a Navi 21/22 GPU after the HIP runtime was already initialized "
            "without HSA_OVERRIDE_GFX_VERSION. Restart the process with "
            "HSA_OVERRIDE_GFX_VERSION=10.3.0 set before importing/initializing PyTorch or HIP."
        )
