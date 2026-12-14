import argparse
import os
import sys

from . import iges, jcd, mesh_io, nurbscut, scan, solid, writer


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="jcd23dm",
        description="Best-effort JewelCAD .jcd -> Rhino .3dm (also STL/OBJ -> .3dm).",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect", help="report what the scanner finds in a .jcd")
    i.add_argument("file")
    i.add_argument("--min-verts", type=int, default=12)
    c = sub.add_parser("convert", help="convert .jcd (heuristic), .igs/.iges, or .stl/.obj to .3dm")
    c.add_argument("file")
    c.add_argument("-o", "--out")
    c.add_argument("--all", action="store_true", help="write every candidate mesh, not just the best")
    c.add_argument("--min-verts", type=int, default=12)
    s = sub.add_parser("serve", help="open the converter in your browser")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "serve":
        from .web import serve
        serve(a.port, not a.no_browser)
        return 0

    ext = os.path.splitext(a.file)[1].lower()
    if a.cmd == "convert" and ext == ".jcd":
        with open(a.file, "rb") as fh:
            scene = jcd.read_jcd(fh.read())
        if scene is not None:  # structured read: exact NURBS surfaces
            solid.apply(scene)
            print("building the NURBS polysurfaces (about a minute for a ring with many stones) ...")
            nurbscut.apply(scene)
            out = a.out or os.path.splitext(a.file)[0] + ".3dm"
            iges.to_3dm(scene, out)
            print(f"converted: {len(scene.items)} NURBS surfaces")
            for n in scene.notes:
                print("note:", n)
            print("wrote", out)
            return 0
    if a.cmd == "inspect" or ext == ".jcd":
        with open(a.file, "rb") as fh:
            rep = scan.analyze(fh.read(), a.min_verts)
        if a.cmd == "inspect":
            print(f"size: {rep.size} bytes\nmagic: {rep.magic!r}\nbuffers: {[b.name for b in rep.buffers]}")
            print("strings:", *rep.strings[:20], sep="\n  ")
            print(f"curves (SILKIDEA records): {len(rep.curves)}")
            print(f"candidate meshes: {len(rep.meshes)}")
            for m in rep.meshes:
                print(f"  [{m.source}] {m.note}")
            return 0
        if rep.curves and not any(m.faces is not None for m in rep.meshes):
            out = a.out or os.path.splitext(a.file)[0] + ".3dm"
            writer.write_curves_3dm(out, rep.curves)
            print(f"no triangle mesh found; wrote {len(rep.curves)} curves as polylines (wireframe) to {out}")
            return 0
        if not rep.meshes:
            print(
                "No mesh-like data found. The .jcd may use an unknown compression/encryption.\n"
                "Fallback: in JewelCAD use File > Export (STL/OBJ/IGES), then run this tool on that file.",
                file=sys.stderr,
            )
            return 1
        pick = rep.meshes if a.all else rep.meshes[:1]
        items = [(f"jcd_{k}", m.vertices, m.faces) for k, m in enumerate(pick)]
        for m in pick:
            print("using:", m.note)
    elif ext in (".igs", ".iges"):
        model = iges.read_iges(a.file)
        out = a.out or os.path.splitext(a.file)[0] + ".3dm"
        if not model.items:
            print("No supported geometry found. Skipped entity types:", dict(model.skipped), file=sys.stderr)
            return 1
        iges.to_3dm(model, out)
        print("converted:", {iges.NAMES.get(k, k): n for k, n in model.counts.items()})
        if model.skipped:
            print("skipped (unsupported):", dict(model.skipped))
        for n in sorted(set(model.notes)):
            print("note:", n)
        print("wrote", out)
        return 0
    elif ext in (".stl", ".obj"):
        v, f = (mesh_io.read_stl if ext == ".stl" else mesh_io.read_obj)(a.file)
        items = [(os.path.splitext(os.path.basename(a.file))[0], v, f)]
    else:
        print(f"unsupported extension {ext}", file=sys.stderr)
        return 2
    out = a.out or os.path.splitext(a.file)[0] + ".3dm"
    writer.write_3dm(out, items)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
