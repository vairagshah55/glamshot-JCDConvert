"""Synthetic stand-in for a .jcd: UV-sphere float32 verts + uint32 faces, zlib-compressed.

This is NOT a real JewelCAD file; it only exercises the scanner and writer.
"""
import sys
import zlib

import numpy as np

nu, nv = 16, 12
V = [(0, 0, 4)]
for i in range(1, nv):
    for j in range(nu):
        t, p = np.pi * i / nv, 2 * np.pi * j / nu
        V.append((4 * np.sin(t) * np.cos(p), 4 * np.sin(t) * np.sin(p), 4 * np.cos(t)))
V.append((0, 0, -4))
F = [(0, 1 + j, 1 + (j + 1) % nu) for j in range(nu)]
for i in range(nv - 2):
    for j in range(nu):
        a = 1 + i * nu + j
        b = 1 + i * nu + (j + 1) % nu
        F += [(a, a + nu, b), (b, a + nu, b + nu)]
last = len(V) - 1
F += [(last, last - nu + (j + 1) % nu, last - nu + j) for j in range(nu)]

payload = (
    b"JEWELCAD-FAKE\x00ring_shank\x00\x00\x00"
    + np.array(V, "<f4").tobytes()
    + b"\x00" * 7
    + np.array(F, "<u4").tobytes()
)
with open(sys.argv[1], "wb") as fh:
    fh.write(b"JCD\x01\x00\x00" + zlib.compress(payload))
