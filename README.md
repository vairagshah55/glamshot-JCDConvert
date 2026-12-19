# jcd23dm

Open a JewelCAD `.jcd` file without JewelCAD and convert it to Rhino `.3dm` (for Rhino or MatrixGold users).

> **Experimental.** `.jcd` is a proprietary, undocumented format. The `.jcd` reader is a heuristic scanner, not a spec-based parser, and it has only been tested on a synthetic file. For reliable results, export STL/OBJ from JewelCAD and convert that (see below).

## Install

Requires Python 3.9+.

```
pip install -r requirements.txt
```

## Usage

Run from the project folder.

### Open in your browser

```
jcd23dm serve
```

This opens `http://localhost:8000`. Drag a `.jcd`, `.igs`, `.stl`, `.obj` or `.3dm` file onto the page. A three.js viewer shows the geometry of the `.3dm` that will be downloaded (orbit, pan, zoom, Iso/Top/Front/Right views, wireframe, grid, a Display menu with Rhino Shaded and Rhino Wireframe looks; Z is up), then click **Download**. Dropping a `.3dm` previews that file itself. NURBS surfaces are tessellated for display only; the saved file keeps true NURBS. The viewer libraries are bundled in `jcd23dm/static`, so it works offline. Press Ctrl+C in the terminal to stop. Options: `--port 9000`, `--no-browser`. The server only listens on your own computer.

### Convert IGES (.igs / .iges) to .3dm

```
jcd23dm convert part.igs -o part.3dm
```

Also works by dropping the file on the `jcd23dm serve` page, with a preview.

| IGES entity | Result in Rhino |
| --- | --- |
| 110 line, 106 polyline | polyline curve |
| 100 arc / circle | arc (NURBS) / exact NURBS circle |
| 126 NURBS curve | NURBS curve (weights and knots kept) |
| 128 NURBS surface | NURBS surface |
| 102 composite curve | its member curves |
| 143 / 144 trimmed surface | the full underlying surface, **trims ignored** |
| 116 point, 124 transformation | point; transformations are applied |

Not supported (skipped, and listed in the output): solids/B-reps (186, 514), ruled/revolved/tabulated surfaces (118, 120, 122), curves on surfaces (142), annotations. Units (mm, inch, ...) are carried over. If your IGES contains mostly trimmed or solid geometry, opening it in Rhino and saving as `.3dm` will be more accurate.

### Inspect a .jcd

```
python -m jcd23dm inspect part.jcd
```

Prints file size, magic bytes, embedded zlib streams, readable strings, and candidate meshes (vertex/triangle counts).

### Convert .jcd to .3dm (best effort)

```
python -m jcd23dm convert part.jcd -o part.3dm
```

| Option | Meaning |
| --- | --- |
| `-o, --out` | Output path (default: same name with `.3dm`) |
| `--all` | Write every candidate mesh found, not just the best one |
| `--min-verts N` | Minimum vertices for a candidate block (default 12). Lower it for tiny parts |

If the scanner finds vertices but no triangles, it writes a point cloud. If it finds nothing, it exits with code 1.

### Reliable route: STL / OBJ to .3dm

1. In JewelCAD: **File > Export** and choose STL or OBJ.
2. Convert:

```
python -m jcd23dm convert part.stl -o part.3dm
python -m jcd23dm convert part.obj -o part.3dm
```

Output is in millimetres, written as a mesh (not NURBS). In Rhino/MatrixGold you can use `MeshToNURBS` or rebuild surfaces if you need solids.

## How the .jcd scan works

1. Find and decompress embedded zlib streams.
2. In the raw file and each decompressed buffer, look for long runs of plausible XYZ floats (float32/float64, coordinates under 5000).
3. Look for uint32/uint16 index triples that reference those vertices.
4. Rank candidates and write the best to `.3dm` with `rhino3dm`.

It will fail on files that use other compression, encryption, or store geometry as curves/NURBS rather than meshes.

## Testing

```
python tests/make_fake_jcd.py tests/fake.jcd
python -m jcd23dm convert tests/fake.jcd -o tests/fake.3dm
```

`fake.jcd` is a synthetic stand-in (a compressed sphere), not a real JewelCAD file.

## Improving support

If you have a real `.jcd`, run `inspect` on it and use the output (magic bytes, offsets, counts) to extend `jcd23dm/scan.py`.

## Layout

```
jcd23dm/
  cli.py      command line
  scan.py     heuristic .jcd scanner
  iges.py     IGES reader + .3dm writer
  preview3dm.py  reads any .3dm back and tessellates it for the viewer
  web.py      local server + three.js page
  static/     bundled three.js, OrbitControls, RoomEnvironment
  mesh_io.py  STL/OBJ readers
  writer.py   .3dm writer (rhino3dm)
tests/make_fake_jcd.py, make_fake_igs.py, test_iges.py, test_web.py
```
