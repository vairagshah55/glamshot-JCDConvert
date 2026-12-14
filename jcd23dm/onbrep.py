"""Write an openNURBS Brep (Rhino polysurface) from plain lists.

rhino3dm can store and check a Brep but has no call to build a trimmed one, so the object is
written here in openNURBS' own binary layout and handed to rhino3dm, which then validates it
with the same code Rhino uses.
"""
from __future__ import annotations

import base64
import re
import struct
import zlib

import rhino3dm

T_ANON, T_CLASS, T_UUID, T_DATA, T_END = 0x40008000, 0x00027FFA, 0x0002FFFB, 0x0002FFFC, 0x80027FFF
BREP_UUID = bytes.fromhex("c5dbb56060e6d311bfe40010830122f0")
UNSET = -1.23432101234321e308
BOUNDARY, MATED, SEAM, SINGULAR = 1, 2, 3, 4
NOT_ISO, X_ISO, Y_ISO, W_ISO, S_ISO, E_ISO, N_ISO = 0, 1, 2, 3, 4, 5, 6
OUTER, INNER = 1, 2
LIKE = {"version": 10000, "archive3dm": 60, "opennurbs": -1869833980}


def chunk(tcode, parts):
    """parts: bytes written directly in this chunk, or ('child', bytes) for a nested chunk.
    The CRC of a chunk covers only its own direct bytes."""
    body, crc = [], 0
    for p in parts:
        if isinstance(p, tuple):
            body.append(p[1])
        else:
            body.append(p)
            crc = zlib.crc32(p, crc)
    body = b"".join(body)
    if tcode & 0x8000:
        body += struct.pack("<I", crc)
    return struct.pack("<Iq", tcode, len(body)) + body


def obj_array(blobs):
    """ON_CurveArray / ON_SurfaceArray: version 1.0, count, then (flag, object) each."""
    parts = [b"\x10" + struct.pack("<i", len(blobs))]
    for b in blobs:
        parts.append(struct.pack("<i", 1))
        parts.append(("child", b))
    return chunk(T_ANON, parts)


def _ints(a):
    return struct.pack("<i%di" % len(a), len(a), *a)


def encode_brep(c2, c3, srf, verts, edges, trims, loops, faces):
    """All arguments are lists.
    c2, c3, srf: encoded objects (bytes of a whole class chunk, see blob())
    verts:  (point xyz, [edge indexes], tolerance)
    edges:  (c3 index, (t0, t1), (v0, v1), [trim indexes], tolerance)
    trims:  (c2 index, (t0, t1), edge index or -1, (v0, v1), rev3d, type, iso, loop index)
    loops:  ([trim indexes], type, face index)       type 1 = outer, 2 = inner
    faces:  ([loop indexes], surface index, rev)
    """
    V = [b"\x10" + struct.pack("<i", len(verts))]
    for i, (p, ei, tol) in enumerate(verts):
        V.append(struct.pack("<i3d", i, *p) + _ints(ei) + struct.pack("<d", tol))
    E = [b"\x10" + struct.pack("<i", len(edges))]
    for i, (ci, dom, vi, ti, tol) in enumerate(edges):
        E.append(struct.pack("<3i2d2i", i, ci, 0, dom[0], dom[1], vi[0], vi[1]) + _ints(ti)
                 + struct.pack("<3d", tol, dom[0], dom[1]))
    T = [b"\x10" + struct.pack("<i", len(trims))]
    for i, (ci, dom, ei, vi, rev, typ, iso, li) in enumerate(trims):
        T.append(struct.pack("<2i2di2i4i2d", i, ci, dom[0], dom[1], ei, vi[0], vi[1], int(rev), typ, iso, li, 0.0, 0.0))
        T.append(struct.pack("<8d", dom[0], dom[1], 0.0, 0.0, 0.0, 0.0, UNSET, UNSET))
    L = [b"\x10" + struct.pack("<i", len(loops))]
    for i, (ti, typ, fi) in enumerate(loops):
        L.append(struct.pack("<i", i) + _ints(ti) + struct.pack("<2i", typ, fi))
    F = [b"\x11" + struct.pack("<i", len(faces))]
    for i, (li, si, rev) in enumerate(faces):
        F.append(struct.pack("<i", i) + _ints(li) + struct.pack("<3i", si, int(rev), 0))
    F.append(bytes(16 * len(faces)))  # face ids
    nomesh = chunk(T_ANON, [bytes(len(faces))])
    data = [b"\x33",
            ("child", obj_array(c2)), ("child", obj_array(c3)), ("child", obj_array(srf)),
            ("child", chunk(T_ANON, [b"".join(V)])), ("child", chunk(T_ANON, [b"".join(E)])),
            ("child", chunk(T_ANON, [b"".join(T)])), ("child", chunk(T_ANON, [b"".join(L)])),
            ("child", chunk(T_ANON, [b"".join(F)])),
            struct.pack("<6d", 1, 0, 0, -1, 0, 0),  # bounding box left unset: computed when read
            ("child", nomesh), ("child", nomesh),
            struct.pack("<i", 0),  # solid orientation unknown: computed when asked
            ("child", chunk(T_ANON, [struct.pack("<2i", 1, 1) + b"\x00"]))]
    return chunk(T_CLASS, [("child", chunk(T_UUID, [BREP_UUID])), ("child", chunk(T_DATA, data)),
                           ("child", struct.pack("<Iq", T_END, 0))])


def blob(obj):
    """Encoded bytes of a rhino3dm curve or surface, as wanted in c2 / c3 / srf."""
    return base64.b64decode(obj.Encode()["data"])


def decode_brep(raw):
    d = dict(LIKE)
    d["data"] = base64.b64encode(raw).decode()
    return rhino3dm.CommonObject.Decode(d)


def validity(brep):
    """(ok, text of openNURBS' own report)."""
    log = brep.IsValidWithLog
    log = log() if callable(log) else log
    if isinstance(log, tuple):
        return bool(log[0]), str(log[1])
    return bool(brep.IsValid), str(log)


def make_brep(c2, c3, srf, verts, edges, trims, loops, faces, max_fix=400):
    """-> (rhino3dm.Brep or None, ok, report). Trim iso flags are corrected from openNURBS' own report."""
    trims = [list(t) for t in trims]
    brep, ok, log = None, False, ""
    for _ in range(max_fix):
        brep = decode_brep(encode_brep(c2, c3, srf, verts, edges, trims, loops, faces))
        if brep is None:
            return None, False, "could not be read back"
        ok, log = validity(brep)
        if ok:
            break
        m = re.search(r"m_T\[(\d+)\]\.m_iso = (\d+) and it should be (\d+)", log)
        if m:
            trims[int(m.group(1))][6] = int(m.group(3))
            continue
        # a closed edge: which way round its 3d curve runs against the trim is told by openNURBS
        m = re.search(r"m_T\[(\d+)\]\.m_bRev3d = (true|false), but closed curve directions are opposite", log)
        if not m:
            break
        ti = int(m.group(1))
        # the two uses of a closed edge run opposite ways round: flip both together
        for tj, t in enumerate(trims):
            if t[2] == trims[ti][2] and t[2] >= 0:
                t[4] = not t[4]
    return brep, ok, log
