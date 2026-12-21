"""Structured .jcd reader: boolean groups. Builds a small SILKIDEA scene in memory (layout as in jcd.py)."""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from jcd23dm import jcd, solid  # noqa: E402

EYE = np.eye(4, dtype="<f4").tobytes()


def head(typ, state=1):
    return b":" + struct.pack("<IHH", typ, state, 0) + EYE + struct.pack("<I", 0) + EYE


def group(kind, state=1):
    return head(jcd.GROUP, state) + struct.pack("<I", 0) + EYE + struct.pack("<H", kind)


def tube(cx, cy, r, z0, z1, closes=0):
    """A prism along z: 2 rows of 8 points, closed around. `closes` = groups that end after it."""
    a = np.arange(8) * np.pi / 4
    net = np.array([[(cx + r * np.cos(t), cy + r * np.sin(t), z, 0) for t in a] for z in (z0, z1)], "<f4")
    body = struct.pack("<I", 4) + b"GOLD" + struct.pack("<I", 16) + net.tobytes() + struct.pack("<2I", 2, 8)
    body += struct.pack("<10I", 0, 0, 0, 8, 8, 0, 0, 1, 8, 8) + struct.pack("<i", -1)
    return head(jcd.SURFACE) + body + struct.pack("<Hi", 2, -1) + b"%" * closes


def volume(model, tree):
    model.tree = tree
    pieces, stats = solid.cut(model)
    v, f = solid.merged(pieces)
    t = v[f]
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6), stats


body, c1, c2 = (0, 0, 3, -1, 1), (1.5, 0, 0.5, -2, 2), (-1.5, 0, 0.5, -2, 2)

# one body, two cutters in one boolean group: both are subtracted
raw = jcd.MAGIC + b"SIGN" + group(jcd.BOOL_SUBTRACT, 0) + tube(*body) + tube(*c1) + tube(*c2, closes=1)
m = jcd.read_jcd(raw)
assert m is not None and len(m.items) == 3, m
assert m.layers == ["Metal_Components", "Cutters", "Cutters"], m.layers
assert m.tree == [("d", ("s", 0), ("u", [("s", 1), ("s", 2)]))], m.tree
assert any("more than one cutter" in n for n in m.notes), m.notes
if solid.AVAILABLE:
    got, st = volume(m, m.tree)
    whole, _ = volume(m, [("s", 0)])
    hole, _ = volume(m, [("d", ("s", 0), ("s", 1))])
    assert st["subtractions"] == 1 and abs((whole - got) - 2 * (whole - hole)) < 1e-6 * whole, (got, whole, hole)
    assert got < hole < whole
    print("3 children: body %.3f, one hole %.3f, two holes %.3f mm3" % (whole, hole, got))

# the usual two children read as before
raw2 = jcd.MAGIC + b"SIGN" + group(jcd.BOOL_SUBTRACT, 0) + tube(*body) + tube(*c1, closes=1)
m2 = jcd.read_jcd(raw2)
assert m2.layers == ["Metal_Components", "Cutters"] and m2.tree == [("d", ("s", 0), ("s", 1))], (m2.layers, m2.tree)
assert not any("more than one cutter" in n for n in m2.notes)

# a plain group joins its children
raw3 = jcd.MAGIC + b"SIGN" + group(2, 0) + tube(*body) + tube(*c1) + tube(*c2, closes=1)
m3 = jcd.read_jcd(raw3)
assert m3.layers == ["Metal_Components"] * 3 and m3.tree == [("u", [("s", 0), ("s", 1), ("s", 2)])], (m3.layers, m3.tree)
print("JCD CHECKS PASSED")
