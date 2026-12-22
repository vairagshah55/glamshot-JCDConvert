from __future__ import annotations

import math

import numpy as np
import rhino3dm

from . import RHINO_FILE_VERSION


def _apply_doc_settings(f: rhino3dm.File3dm) -> None:
    f.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Millimeters
    f.Settings.ModelAbsoluteTolerance = 0.001
    f.Settings.ModelAngleToleranceRadians = math.radians(1.0)


def mesh_to_rhino(vertices: np.ndarray, faces: np.ndarray) -> rhino3dm.Mesh:
    m = rhino3dm.Mesh()
    add_v, add_f = m.Vertices.Add, m.Faces.AddFace
    for x, y, z in np.asarray(vertices, float).tolist():  # plain Python numbers: much faster than numpy scalars
        add_v(x, y, z)
    for a, b, c in np.asarray(faces, np.int64).tolist():
        add_f(a, b, c)
    m.Normals.ComputeNormals()
    m.Compact()
    return m


def write_3dm(path: str, meshes, version: int = RHINO_FILE_VERSION) -> None:
    """meshes: iterable of (name, vertices, faces|None). Units set to mm."""
    f = rhino3dm.File3dm()
    _apply_doc_settings(f)
    for i, (name, v, faces) in enumerate(meshes):
        attr = rhino3dm.ObjectAttributes()
        attr.Name = name or f"jcd_{i}"
        if faces is None:
            pc = rhino3dm.PointCloud()
            for x, y, z in v:
                pc.Add(rhino3dm.Point3d(float(x), float(y), float(z)))
            f.Objects.AddPointCloud(pc, attr)
        else:
            f.Objects.AddMesh(mesh_to_rhino(v, faces), attr)
    if not f.Write(path, version):
        raise IOError(f"could not write {path}")


def write_curves_3dm(path: str, curves, version: int = RHINO_FILE_VERSION) -> None:
    """curves: iterable of (material_name, (n,3) points). One layer per material, polylines in mm."""
    f = rhino3dm.File3dm()
    _apply_doc_settings(f)
    layers = {}
    for name, pts in curves:
        if name not in layers:
            lyr = rhino3dm.Layer()
            lyr.Name = name
            layers[name] = f.Layers.Add(lyr)
        attr = rhino3dm.ObjectAttributes()
        attr.LayerIndex = layers[name]
        pl = rhino3dm.Point3dList()
        for x, y, z in pts:
            pl.Add(float(x), float(y), float(z))
        f.Objects.AddCurve(rhino3dm.PolylineCurve(pl), attr)
    if not f.Write(path, version):
        raise IOError(f"could not write {path}")
