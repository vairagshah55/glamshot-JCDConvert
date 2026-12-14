"""Heuristic scanner for proprietary JewelCAD .jcd files.

The .jcd format is undocumented. This module does NOT parse it by spec; it
(1) finds embedded zlib streams, and (2) hunts raw/decompressed buffers for
runs of plausible XYZ float vertices and index triples. Results are best-effort.
"""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field

import numpy as np

ZLIB_HEADS = (b"\x78\x01", b"\x78\x5e", b"\x78\x9c", b"\x78\xda")
MAX_COORD = 5000.0  # JewelCAD works in mm; anything beyond is noise


@dataclass
class Buffer:
    name: str
    data: bytes


@dataclass
class Mesh:
    source: str
    vertices: np.ndarray  # (n,3) float64
    faces: np.ndarray | None  # (m,3) int, or None -> point cloud
    note: str = ""


@dataclass
class Report:
    size: int
    magic: bytes
    buffers: list[Buffer] = field(default_factory=list)
    strings: list[str] = field(default_factory=list)
    meshes: list[Mesh] = field(default_factory=list)
    curves: list[tuple[str, np.ndarray]] = field(default_factory=list)  # (material name, (n,3) points)


def find_buffers(raw: bytes) -> list[Buffer]:
    bufs = [Buffer("raw", raw)]
    for head in ZLIB_HEADS:
        for m in re.finditer(re.escape(head), raw):
            off = m.start()
            try:
                d = zlib.decompressobj().decompress(raw[off:])
            except zlib.error:
                continue
            if len(d) >= 64:
                bufs.append(Buffer(f"zlib@0x{off:x}", d))
    return bufs


def find_strings(raw: bytes, minlen: int = 6, limit: int = 60) -> list[str]:
    out = [m.group().decode("ascii") for m in re.finditer(rb"[\x20-\x7e]{%d,}" % minlen, raw)]
    out += [m.group().decode("utf-16le") for m in re.finditer(rb"(?:[\x20-\x7e]\x00){%d,}" % minlen, raw)]
    return out[:limit]


def _runs(mask: np.ndarray, minlen: int):
    """Yield (start, end) of True-runs at least minlen long."""
    if not mask.any():
        return
    d = np.diff(np.concatenate(([0], mask.view(np.int8), [0])))
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if e - s >= minlen:
            yield int(s), int(e)


def scan_vertices(buf: bytes, min_verts: int = 12):
    """Return candidate vertex blocks as (byte_offset, dtype, (n,3) array)."""
    found = []
    for dt, width in ((np.float32, 4), (np.float64, 8)):
        for align in range(0, width, 1 if width == 4 else 4):
            n = (len(buf) - align) // width
            if n < min_verts * 3:
                continue
            a = np.frombuffer(buf, dtype=dt, count=n, offset=align)
            with np.errstate(invalid="ignore"):
                ab = np.abs(a)
                ok = np.isfinite(a) & (ab < MAX_COORD) & ((ab > 1e-30) | (a == 0))
            for s, e in _runs(ok, min_verts * 3):
                cnt = (e - s) // 3
                v = a[s : s + cnt * 3].reshape(-1, 3).astype(np.float64)
                if len(np.unique(v, axis=0)) < cnt * 0.5:
                    continue  # padding / repeated values
                if np.count_nonzero(v) < v.size * 0.5:
                    continue
                found.append((align + s * width, dt, v))
    return found


def scan_faces(buf: bytes, nverts: int, min_tris: int = 8):
    """Find the best index-triple array referencing nverts vertices."""
    best = None
    for dt, width in ((np.uint32, 4), (np.uint16, 2)):
        for align in range(width):
            n = (len(buf) - align) // width
            if n < min_tris * 3:
                continue
            a = np.frombuffer(buf, dtype=dt, count=n, offset=align)
            for s, e in _runs(a < nverts, min_tris * 3):
                cnt = (e - s) // 3
                f = a[s : s + cnt * 3].reshape(-1, 3).astype(np.int64)
                nondeg = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
                f = f[nondeg]
                if len(f) < min_tris:
                    continue
                coverage = len(np.unique(f)) / nverts
                score = coverage * len(f)
                if coverage > 0.5 and (best is None or score > best[0]):
                    best = (score, f)
    return None if best is None else best[1]


_NAME = re.compile(rb"[\x03-\x18]\x00\x00\x00[A-Za-z][A-Za-z0-9_ ]{2,23}")


def extract_curves(raw: bytes, min_pts: int = 3):
    """SILKIDEA files store parts as: u32 len, name, u32 count, count x (x,y,z,w) float32."""
    out = []
    for m in _NAME.finditer(raw):
        t = m.group()
        ln = t[0]
        name = t[4 : 4 + ln]
        if len(name) != ln or not name.isascii():
            continue
        p = m.start() + 4 + ln
        if p + 4 > len(raw):
            continue
        n = int.from_bytes(raw[p : p + 4], "little")
        if not (min_pts <= n < 5000) or p + 4 + n * 16 > len(raw):
            continue
        a = np.frombuffer(raw, "<f4", count=n * 4, offset=p + 4).reshape(n, 4)
        if not np.isfinite(a).all() or np.abs(a[:, :3]).max() > MAX_COORD or np.any(a[:, 3] != 0):
            continue
        out.append((name.decode("ascii"), a[:, :3].astype(np.float64)))
    return out


def analyze(raw: bytes, min_verts: int = 12) -> Report:
    rep = Report(size=len(raw), magic=raw[:8])
    rep.buffers = find_buffers(raw)
    rep.strings = find_strings(raw)
    rep.curves = extract_curves(raw)
    for b in rep.buffers:
        blocks = scan_vertices(b.data, min_verts)
        blocks.sort(key=lambda t: -len(t[2]))
        for off, dt, v in blocks[:5]:
            faces = scan_faces(b.data, len(v))
            note = f"{dt.__name__} @0x{off:x}, {len(v)} verts" + (
                f", {len(faces)} tris" if faces is not None else ", no faces (point cloud)"
            )
            rep.meshes.append(Mesh(b.name, v, faces, note))
    rep.meshes.sort(key=lambda m: -(len(m.faces) if m.faces is not None else 0) - len(m.vertices) * 1e-3)
    return rep
