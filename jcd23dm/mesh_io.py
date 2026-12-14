"""Reliable route: read STL/OBJ exported from JewelCAD."""
from __future__ import annotations

import struct

import numpy as np


def read_obj(path):
    v, f = [], []
    for line in open(path, encoding="utf-8", errors="ignore"):
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            v.append([float(x) for x in p[1:4]])
        elif p[0] == "f":
            idx = [int(t.split("/")[0]) for t in p[1:]]
            idx = [i - 1 if i > 0 else len(v) + i for i in idx]
            for k in range(1, len(idx) - 1):
                f.append([idx[0], idx[k], idx[k + 1]])
    return np.array(v), np.array(f, dtype=np.int64)


def read_stl(path):
    data = open(path, "rb").read()
    n = struct.unpack("<I", data[80:84])[0] if len(data) >= 84 else -1
    if 84 + n * 50 == len(data):  # binary
        dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        tri = np.frombuffer(data, dt, count=n, offset=84)["v"].reshape(-1, 3).astype(np.float64)
    else:
        tri = np.array(
            [
                [float(x) for x in ln.split()[1:4]]
                for ln in data.decode("ascii", "ignore").splitlines()
                if ln.strip().startswith("vertex")
            ]
        )
    uniq, inv = np.unique(np.round(tri, 6), axis=0, return_inverse=True)
    return uniq, inv.reshape(-1, 3)
