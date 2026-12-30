"""Optional station search accelerator. Build once before starting capture."""

import ctypes
from pathlib import Path

import numpy as np

from as2_agent import ROOT


def load():
    lib = ROOT / "build/route_search.so"
    try:
        if lib.stat().st_mtime_ns <= Path(__file__).with_suffix(".cpp").stat().st_mtime_ns:
            return None
        search = ctypes.CDLL(str(lib)).station_astar
    except (OSError, AttributeError):
        return None
    vector = np.ctypeslib.ndpointer
    integer = vector(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    real = vector(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    search.argtypes = [ctypes.c_int]*5 + [integer]*3 + [real]*3 + [integer]
    search.restype = ctypes.c_int

    def solve(graph, start, end, corners, lengths, lower, weights):
        n, m = graph.shape[0], graph.nnz
        if (graph.indptr.shape != (n+1,) or graph.indices.shape != (m,)
                or corners.shape != (m,2) or lengths.shape != (m,)
                or lower.shape != (n,) or weights.shape != (n,)):
            raise ValueError("inconsistent station graph")
        path = np.empty(n, dtype=np.int32)
        count = search(n, m, start, end, weights.dtype == np.float32, graph.indptr, graph.indices, corners, lengths,
                       lower, np.ascontiguousarray(weights, dtype=np.float64), path)
        if count < 0:
            return None
        return path[:count]

    return solve
