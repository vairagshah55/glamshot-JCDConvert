"""Verify all .3dm writers default to Rhino 5 (archive version 50) and round-trip cleanly."""
import math
import os
import sys
import tempfile

import numpy as np
import rhino3dm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(here))
sys.path.insert(0, here)

import make_fake_igs  # noqa: E402
from jcd23dm import RHINO_FILE_VERSION, iges, writer  # noqa: E402


def _check_rhino5(path: str, expected_objects: int, expected_layers: list[str], expected_vis: dict[str, bool] | None = None):
    with open(path, "rb") as fh:
        header = fh.read(32)
    assert header.startswith(b"3D Geometry File Format"), header
    assert header.strip().endswith(b"50"), f"expected archive version 50 in header, got {header!r}"

    f = rhino3dm.File3dm.Read(path)
    assert f is not None, f"could not read back {path}"
    assert f.ArchiveVersion == 50, f"expected ArchiveVersion 50, got {f.ArchiveVersion}"
    assert f.Settings.ModelUnitSystem == rhino3dm.UnitSystem.Millimeters, f.Settings.ModelUnitSystem
    assert abs(f.Settings.ModelAbsoluteTolerance - 0.001) < 1e-12, f.Settings.ModelAbsoluteTolerance
    assert abs(math.degrees(f.Settings.ModelAngleToleranceRadians) - 1.0) < 1e-9, f.Settings.ModelAngleToleranceRadians

    assert len(f.Objects) == expected_objects, f"expected {expected_objects} objects, got {len(f.Objects)}"
    layer_names = [lyr.Name for lyr in f.Layers]
    assert layer_names == expected_layers, f"expected layers {expected_layers}, got {layer_names}"
    if expected_vis is not None:
        for lyr in f.Layers:
            assert lyr.Visible == expected_vis[lyr.Name], f"layer {lyr.Name}: {lyr.Visible} != {expected_vis[lyr.Name]}"


assert RHINO_FILE_VERSION == 5, RHINO_FILE_VERSION

with tempfile.TemporaryDirectory() as td:
    # 1. iges.to_3dm
    igs_path = os.path.join(td, "sample.igs")
    with open(igs_path, "w", newline="\n") as fh:
        fh.write(make_fake_igs.build())
    m = iges.read_iges(igs_path)
    m.layers = ["Final_Solid"] * len(m.items)
    out_igs = os.path.join(td, "igs_v5.3dm")
    iges.to_3dm(m, out_igs)
    _check_rhino5(out_igs, expected_objects=len(m.items), expected_layers=["Final_Solid"], expected_vis={"Final_Solid": True})

    # 2. iges.to_3dm with hidden layer
    m2 = iges.read_iges(igs_path)
    m2.layers = ["Metal_Components"] + ["Cutters"] * (len(m2.items) - 1)
    out_layers = os.path.join(td, "layers_v5.3dm")
    iges.to_3dm(m2, out_layers)
    _check_rhino5(
        out_layers,
        expected_objects=len(m2.items),
        expected_layers=["Metal_Components", "Cutters"],
        expected_vis={"Metal_Components": True, "Cutters": False},
    )

    # 3. writer.write_3dm (rhino3dm materializes a Default layer when none are added)
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]])
    out_mesh = os.path.join(td, "mesh_v5.3dm")
    writer.write_3dm(out_mesh, [("tri", verts, faces)])
    _check_rhino5(out_mesh, expected_objects=1, expected_layers=["Default"])

    # 4. writer.write_curves_3dm
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    out_crv = os.path.join(td, "curves_v5.3dm")
    writer.write_curves_3dm(out_crv, [("Cutters", pts), ("Curves", pts)])
    _check_rhino5(out_crv, expected_objects=2, expected_layers=["Cutters", "Curves"])

print("ALL RHINO 5 CHECKS PASSED")
