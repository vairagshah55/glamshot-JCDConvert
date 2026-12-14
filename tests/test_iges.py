"""Checks IGES -> 3dm against known geometry from tests/make_fake_igs.py."""
import os
import sys
import tempfile

import numpy as np
import rhino3dm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(here))
sys.path.insert(0, here)
import make_fake_igs  # noqa: E402
from jcd23dm import iges  # noqa: E402

igs = os.path.join(tempfile.gettempdir(), "fake.igs")
open(igs, "w", newline="\n").write(make_fake_igs.build())
m = iges.read_iges(igs)
print("converted:", dict(m.counts), "skipped:", dict(m.skipped), "units:", m.units)
assert dict(m.counts) == {110: 1, 100: 2, 126: 1, 144: 1, 106: 1, 116: 1}, m.counts
assert dict(m.skipped) == {186: 1}

out = os.path.join(tempfile.gettempdir(), "fake_igs.3dm")
iges.to_3dm(m, out)
f = rhino3dm.File3dm.Read(out)
objs = [o.Geometry for o in f.Objects]
print("3dm objects:", [type(g).__name__ for g in objs])
assert len(objs) == 7  # line, arc, circle, nurbs curve, surface, polyline, point

line = next(g for g in objs if isinstance(g, rhino3dm.PolylineCurve) and g.PointCount == 2)
assert abs(line.Point(0).X - 100) < 1e-9 and abs(line.Point(1).X - 110) < 1e-9, "transform not applied"
nc = next(g for g in objs if isinstance(g, rhino3dm.NurbsCurve) and len(g.Points) == 3 and abs(g.Points[0].X - 1) < 1e-9)
p = nc.PointAt((nc.Domain.T0 + nc.Domain.T1) / 2)
assert abs(p.X - 0.70710678) < 1e-6 and abs(p.Y - 0.70710678) < 1e-6, p
srf = next(g for g in objs if isinstance(g, rhino3dm.NurbsSurface))
q = srf.PointAt(0.5, 0.5)
assert abs(q.X - 5) < 1e-9 and abs(q.Y - 5) < 1e-9 and abs(q.Z - 1.25) < 1e-9, q

v, fcs, lines = iges.preview(m)
print("preview:", len(v), "verts,", len(fcs), "tris,", len(lines), "polylines")
assert len(fcs) > 0 and len(lines) >= 5
# preview of the rational quarter circle must stay on the unit circle
nc_item = next(it for it in m.items if it[0] == "ncurve")
pts = iges._eval_curve(*nc_item[1:])
assert np.allclose(np.linalg.norm(pts[:, :2], axis=1), 1.0, atol=1e-9)
print("ALL IGES CHECKS PASSED")
