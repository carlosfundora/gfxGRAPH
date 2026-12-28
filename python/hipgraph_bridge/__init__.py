"""
gfxGRAPH — CUDA Graph → HIP Graph translation layer for gfx1030 RDNA2

Provides drop-in bridge for all 4 CUDA Graph parity gaps on AMD ROCm.
"""

__version__ = "0.3.4"

from hipgraph_bridge.environment import (
    prepare_gfx1030_hsa_override as _prepare_gfx1030_hsa_override,
    require_gfx1030_hsa_override_ready as _require_gfx1030_hsa_override_ready,
)

_prepare_gfx1030_hsa_override()

from hipgraph_bridge._C import lib as _lib
from hipgraph_bridge.graph_manager import BridgedCUDAGraph
from hipgraph_bridge.shape_bucketing import ShapeBucketPool

__all__ = ["BridgedCUDAGraph", "ShapeBucketPool"]


def init():
    """Initialize the native bridge library."""
    _require_gfx1030_hsa_override_ready()
    rc = _lib.hgb_init()
    if rc != 0:
        raise RuntimeError(f"gfxGRAPH native bridge initialization failed with HIP error {rc}")


def shutdown():
    """Release all native bridge resources."""
    _lib.hgb_shutdown()
