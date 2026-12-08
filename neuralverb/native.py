"""Block processor using the C++ engine (engine/build.sh builds the DLL)."""

import ctypes
from pathlib import Path

import numpy as np

DLL = Path(__file__).resolve().parent.parent / "engine" / "build" / "nv_engine.dll"


def _library():
    lib = ctypes.CDLL(str(DLL))
    floats = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    handle = ctypes.c_void_p
    lib.nv_create.restype = handle
    lib.nv_create.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.nv_destroy.argtypes = [handle]
    lib.nv_reset.argtypes = [handle]
    lib.nv_hop.argtypes = [handle]
    lib.nv_latent.argtypes = [handle]
    lib.nv_process.argtypes = [handle, floats, floats, ctypes.c_int, floats, floats]
    return lib


class NativeProcessor:
    """Same interface and live controls as NeuralProcessor."""

    def __init__(self, weights):
        """`weights` is the bytes produced by export.export_bytes."""
        self._lib = _library()
        self._handle = self._lib.nv_create(weights, len(weights))
        if not self._handle:
            raise ValueError("the engine rejected the weight data")
        self.hop = self._lib.nv_hop(self._handle)
        latent = self._lib.nv_latent(self._handle)
        self.latent_scale = np.ones(latent, dtype=np.float32)
        self.latent_offset = np.zeros(latent, dtype=np.float32)

    def __del__(self):
        if getattr(self, "_handle", None):
            self._lib.nv_destroy(self._handle)

    def reset(self):
        self._lib.nv_reset(self._handle)

    def process(self, block):
        if len(block) % self.hop:
            raise ValueError(f"block length must be a multiple of {self.hop}")
        block = np.ascontiguousarray(block, dtype=np.float32)
        out = np.empty_like(block)
        self._lib.nv_process(self._handle, block, out, len(block),
                             self.latent_scale, self.latent_offset)
        return out
