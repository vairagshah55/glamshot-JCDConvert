# Stage E Investigation Report — `33OO-KALPANA_stageD_rhino5.3dm` (`Final_Solid`)

Read-only diagnostic investigation. **No geometry modified, no pipeline code changed, no commits made.**

- **Input**: `output/33OO-KALPANA_stageD_rhino5.3dm` (`ArchiveVersion = 50`, `Millimeters`, `AbsTol = 0.001 mm`, `RelTol = 0.01`, `AngTol = 1.0°`)
- **Object**: `Final_Solid` / `polysurface 1` (`Brep`, `IsValid = True`, `IsSolid = True`, `IsManifold = True`)
- **Topology**: `514` faces, `543` loops, `3,514` trims (`3,030` MATED, `382` SEAM, `102` SINGULAR, `0` BOUNDARY), `1,706` edges (`1,515` interior shared between two distinct faces, `191` same-face seam edges), `1,200` vertices, `292` underlying surfaces
- **Note on access**: `rhino3dm 8.35.0` does not expose `BrepEdge.Tolerance` or `BrepTrim` UV curves directly in Python, so all Brep topology, `c2`/`c3` curves, surfaces, and stored tolerances were decoded directly from `Final_Solid.Encode()` (read-only binary openNURBS chunk parse matching `jcd23dm/rendermesh.py`).

### Ring Coordinate & Region Reference

Derived from the 11 `Metal_Components` bounding boxes (ring sits in XZ plane, shank radius ~10 mm):

| Region Label | Corresponding Components | Spatial Span |
| --- | --- | --- |
| `shank` | `Component_02` / `05` | Lower/outer band (`z` down to `-10.54`, `|y| ≤ 1.96`) |
| `bead/shank` | `Component_01`/`04` ∩ `Component_02`/`05` | Shoulder side-stone seats / bead walls (`x ≈ ±[0.36, 10.03]`, `z ∈ [-1.67, 10.40]`) |
| `gallery` | `Component_03` | Center bridge / collet plate (`z ∈ [13.90, 15.25]`, `|x| ≤ 4.23`, `|y| ≤ 2.1`) |
| `gallery/shank` | `Component_02`/`05` ∩ `Component_08`–`11` | Upper shoulder / head transition (`z ∈ [10.20, 14.20]`) |
| `prong` | `Component_06`–`11` | 6 outer petal/prong blades (`z ∈ [10.20, 19.72]`, `|y|` up to `±11.82`) |

---

## A. Edge Gap Analysis (`1,515` Interior Shared Edges)

### Method
For each of the `1,515` interior shared edges (`f0 ≠ f1`; `191` seam edges reported separately):
- Sampled the 3D edge curve `c3` at `20` evenly spaced parameters.
- Computed **geometric closest-point distance** from each sample to both adjacent faces' 3D trim curves `S(c2(u))` (`trim_gap`, golden-section refined on `c2`) and to both adjacent underlying surfaces `S(u, v)` (`srf_gap`, damped Gauss-Newton with 17×17 grid fallback if `> 1e-4 mm`).
- Extracted stored `edge.Tolerance` (all `1,706` edges) and `vert.Tolerance` (all `1,200` vertices).
- Also checked **200-sample trim-to-trim** (`t2t_gap`) and endpoint alignment (`ep_gap`), and then performed an **exact polyline-vertex / segment-midpoint / knot-span verification** on the worst `deg=1` and `deg=3` edges (exposing where uniform sampling either missed a spike or cut corners of a `deg=1` polyline).
- Note on `c3` curve degrees across the `1,515` interior edges: `1,383` are `deg=3` NURBS curves and `132` are `deg=1` polylines (`271` `deg=1` across all `1,706` edges).

### Summary & Histogram (Units: mm)

| Metric | Count | Min | Median | 95th pct | Max | `<0.001` | `0.001–0.005` | `0.005–0.01` | `0.01–0.05` | `>0.05` | `>0.001` | `>0.002` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `edge.Tolerance` (all) | 1,706 | `1.00e-6` | `1.11e-5` | `2.07e-4` | `9.45e-2` | 1,685 | 17 | 2 | 1 | 1 | 21 | 18 |
| `edge.Tolerance` (interior) | 1,515 | `1.00e-6` | `1.27e-5` | `2.26e-4` | `9.45e-2` | 1,494 | 17 | 2 | 1 | 1 | 21 | 18 |
| `edge.Tolerance` (seam) | 191 | `1.00e-6` | `1.00e-6` | `8.87e-5` | `1.13e-4` | 191 | 0 | 0 | 0 | 0 | 0 | 0 |
| `vert.Tolerance` | 1,200 | `1.00e-6` | `1.00e-6` | `1.00e-6` | `4.52e-3` | 1,196 | 4 | 0 | 0 | 0 | 4 | 4 |
| `trim_gap` (20-pt, geo) | 1,515 | `1.90e-15` | `6.29e-6` | `1.59e-4` | `6.15e-2` | 1,493 | 20 | 0 | 1 | 1 | 22 | 17 |
| `srf_gap` (20-pt, geo) | 1,515 | `1.90e-15` | `3.05e-6` | `6.21e-5` | `6.15e-2` | 1,504 | 10 | 0 | 0 | 1 | 11 | 9 |
| `ep_gap` (endpoint match) | 1,515 | `0.00e+0` | `5.40e-15` | `9.74e-11` | `4.82e-3` | 1,503 | 12 | 0 | 0 | 0 | 12 | 8 |
| `t2t_gap` (200-pt uniform)* | 1,515 | `0.00e+0` | `1.83e-5` | `5.99e-3` | `1.21e-1` | 1,326 | 102 | 55 | 31 | 1 | 189 | 149 |
| `param_trim_gap` (naive `t`)** | 1,515 | `3.23e-15` | `3.39e-2` | `4.86e-1` | `1.51e+0` | 222 | 148 | 99 | 404 | 642 | 1,293 | 1,244 |
| `trim_gap` (seam, 20-pt) | 191 | `6.94e-15` | `2.56e-5` | `2.15e-4` | `1.23e-3` | 190 | 1 | 0 | 0 | 0 | 1 | 0 |
| `srf_gap` (seam, 20-pt) | 191 | `6.94e-15` | `2.56e-5` | `2.15e-4` | `1.23e-3` | 190 | 1 | 0 | 0 | 0 | 1 | 0 |

- \* **Important sampling note on `t2t_gap`**: Uniform 200-point sampling cuts across corners of dense `deg=1` polylines (`235–427` vertices, `seg_max ≈ 0.09–0.11 mm` at `n=200`), inflating apparent `t2t_gap` on several edges (`e=523`/`1325` read `0.034 mm` at `n=200`, `0.0078 mm` at `n=400`, and `0.0058–0.0061 mm` exact midpoint deviation with `0.000000 mm` vertex gap). Conversely, sparse 20-sample checks miss localized knot-span excursions like `e=503` (`trim_gap=0.000025 mm` at 20 pts vs `0.013268 mm` at knot midpoints, matching stored `edge.Tolerance=0.013268 mm`). Therefore **stored `edge.Tolerance` is the most reliable full-curve indicator** among the metrics above.
- \** `param_trim_gap` compares `c3(t)` to `S(c2(u_lin))` without reparameterization and reflects UV-vs-3D parameterization mismatch, not geometric gap.

### Region Breakdown of Interior Edges Exceeding `0.001 mm`

| Region | `trim_gap > 0.001` | `srf_gap > 0.001` | `t2t_gap (200-pt) > 0.001` |
| --- | ---: | ---: | ---: |
| `bead/shank` | 13 | 8 | 126 |
| `gallery/shank` | 3 | 1 | 20 |
| `prong` | 3 | 2 | 15 |
| `shank` | 3 | 0 | 24 |
| `gallery` | 0 | 0 | 4 |
| **Total edges** | **22** (34 faces) | **11** (17 faces) | **189** (234 faces) |

By stored `edge.Tolerance`: `21` interior edges `> 0.001 mm` (affecting `25` faces); `18` interior edges `> 0.002 mm` (affecting `22` faces).

### Worst 20 Interior Edges — Ranked by 20-Point `trim_gap`

*(All adjacent surfaces are non-rational degree 3×3 `NURBS(NR, d3x3)`.)*

| # | Edge | `trim_gap` | `srf_gap` | `t2t_gap`* | `edge.Tol` | Len | Faces `(f0, f1)` | Areas (mm²) | Surface Types | Midpoint XYZ | Region |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| 1 | `528` | `0.061505` | `0.061493` | `0.121025` | `0.094533` | 3.131 | `(136, 177)` | `(35.39, 2.75)` | `17x17, 10x23` | `(4.15, 1.58, 11.44)` | `gallery/shank` |
| 2 | `1329` | `0.015190` | `0.000002` | `0.011354` | `0.000086` | 2.616 | `(384, 439)` | `(46.22, 2.69)` | `17x17, 10x23` | `(-4.49, 1.60, 11.78)` | `gallery/shank` |
| 3 | `700` | `0.004282` | `0.000002` | `0.009115` | `0.000247` | 1.989 | `(183, 199)` | `(2.03, 21.75)` | `10x23, 21x11` | `(10.01, 0.45, 3.40)` | `bead/shank` |
| 4 | `1320` | `0.004216` | `0.000001` | `0.013595` | `0.000132` | 3.342 | `(384, 450)` | `(46.22, 2.18)` | `17x17, 10x23` | `(-7.88, 1.43, 7.38)` | `bead/shank` |
| 5 | `1660` | `0.003282` | `0.000067` | `0.003260` | `0.000825` | 5.158 | `(500, 502)` | `(11.39, 57.07)` | `17x12, 14x17` | `(-0.03, 11.79, 17.87)` | `prong` |
| 6 | `455` | `0.003231` | `0.000002` | `0.006353` | `0.000207` | 4.006 | `(135, 190)` | `(20.90, 2.61)` | `17x17, 10x23` | `(6.07, -1.51, 9.34)` | `bead/shank` |
| 7 | `1325` | `0.003004` | `0.000171` | `0.034076` | `0.005140` | 3.927 | `(384, 452)` | `(46.22, 2.57)` | `17x17, 10x23` | `(-5.91, 1.51, 9.50)` | `bead/shank` |
| 8 | `523` | `0.003001` | `0.000171` | `0.034096` | `0.005731` | 3.927 | `(136, 191)` | `(35.39, 2.57)` | `17x17, 10x23` | `(5.91, 1.51, 9.50)` | `bead/shank` |
| 9 | `450` | `0.002827` | `0.000433` | `0.005771` | `0.002356` | 3.919 | `(135, 179)` | `(20.90, 2.71)` | `17x17, 10x23` | `(4.13, -1.58, 11.47)` | `gallery/shank` |
| 10 | `1109` | `0.002692` | `0.002450` | `0.003365` | `0.002723` | 0.064 | `(328, 436)` | `(1.57, 1.62)` | `11x10, 9x15` | `(-3.56, -0.80, 8.60)` | `bead/shank` |
| 11 | `58` | `0.002692` | `0.002450` | `0.003365` | `0.002723` | 0.064 | `(17, 162)` | `(1.57, 1.62)` | `11x10, 9x15` | `(3.56, 0.80, 8.60)` | `bead/shank` |
| 12 | `917` | `0.002692` | `0.002450` | `0.003365` | `0.002723` | 0.064 | `(266, 424)` | `(1.57, 1.62)` | `11x10, 9x15` | `(-3.56, 0.80, 8.60)` | `bead/shank` |
| 13 | `250` | `0.002692` | `0.002450` | `0.003365` | `0.002723` | 0.064 | `(79, 174)` | `(1.57, 1.62)` | `11x10, 9x15` | `(3.56, -0.80, 8.60)` | `bead/shank` |
| 14 | `1489` | `0.002527` | `0.002450` | `0.004501` | `0.002723` | 0.632 | `(408, 436)` | `(15.22, 1.62)` | `19x11, 9x15` | `(-3.75, -0.82, 8.82)` | `bead/shank` |
| 15 | `616` | `0.002527` | `0.002450` | `0.004501` | `0.002723` | 0.632 | `(144, 174)` | `(15.22, 1.62)` | `19x11, 9x15` | `(3.75, -0.82, 8.82)` | `bead/shank` |
| 16 | `1444` | `0.002527` | `0.002450` | `0.004501` | `0.002723` | 0.632 | `(402, 424)` | `(20.30, 1.62)` | `19x11, 9x15` | `(-3.75, 0.82, 8.82)` | `bead/shank` |
| 17 | `571` | `0.002527` | `0.002450` | `0.004501` | `0.002723` | 0.632 | `(139, 162)` | `(20.29, 1.62)` | `19x11, 9x15` | `(3.75, 0.82, 8.82)` | `bead/shank` |
| 18 | `410` | `0.001588` | `0.000048` | `0.000093` | `0.000063` | 4.745 | `(128, 377)` | `(5.66, 93.29)` | `16x15, 16x15` | `(-2.00, 1.10, -9.07)` | `shank` |
| 19 | `435` | `0.001587` | `0.000026` | `0.000058` | `0.000063` | 4.737 | `(132, 381)` | `(93.39, 4.97)` | `16x15, 16x15` | `(2.00, 1.10, -9.07)` | `shank` |
| 20 | `1670` | `0.001502` | `0.001362` | `0.002350` | `0.003792` | 5.151 | `(503, 505)` | `(11.39, 57.08)` | `17x12, 14x17` | `(-0.32, -11.73, 17.76)` | `prong` |

### Worst 20 Interior Edges — Ranked by Stored `edge.Tolerance`

*(Captures `e=503` and the 4-way symmetric `bead/shank` cluster missed/under-ranked by 20-pt uniform sampling.)*

| # | Edge | `edge.Tol` | `trim_gap` (20-pt) | `srf_gap` (20-pt) | `ep_gap` | Faces `(f0, f1)` | Areas (mm²) | Midpoint XYZ | Region |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| 1 | `528` | `0.094533` | `0.061505` | `0.061493` | `2.04e-15` | `(136, 177)` | `(35.39, 2.75)` | `(4.15, 1.58, 11.44)` | `gallery/shank` |
| 2 | `503` | `0.013268` | `0.000025` | `0.000002` | `5.53e-15` | `(136, 185)` | `(35.39, 1.84)` | `(11.00, 1.02, 2.16)` | `shank` |
| 3 | `523` | `0.005731` | `0.003001` | `0.000171` | `3.51e-15` | `(136, 191)` | `(35.39, 2.57)` | `(5.91, 1.51, 9.50)` | `bead/shank` |
| 4 | `1325` | `0.005140` | `0.003004` | `0.000171` | `3.90e-15` | `(384, 452)` | `(46.22, 2.57)` | `(-5.91, 1.51, 9.50)` | `bead/shank` |
| 5 | `1670` | `0.003792` | `0.001502` | `0.001362` | `1.12e-14` | `(503, 505)` | `(11.39, 57.08)` | `(-0.32, -11.73, 17.76)` | `prong` |
| 6–9 | `58, 250, 917, 1109` | `0.002723` | `0.002692` | `0.002450` | `3.37e-3` | `(17,162)` etc. | `(1.57, 1.62)` | `(±3.56, ±0.80, 8.60)` | `bead/shank` |
| 10–13 | `571, 616, 1444, 1489` | `0.002723` | `0.002527` | `0.002450` | `4.82e-3` | `(139,162)` etc. | `(15.22–20.30, 1.62)` | `(±3.75, ±0.82, 8.82)` | `bead/shank` |
| 14 | `450` | `0.002356` | `0.002827` | `0.000433` | `2.81e-15` | `(135, 179)` | `(20.90, 2.71)` | `(4.13, -1.58, 11.47)` | `gallery/shank` |
| 15–18 | `57, 249, 916, 1108` | `0.002106` | `0.000709` | `0.000681` | `1.56e-3` | `(17,139)` etc. | `(1.57, 15.22–20.30)` | `(±3.86–3.98, ±0.80, 8.42–8.48)` | `bead/shank` |
| 19 | `1671` | `0.001562` | `0.001332` | `0.001182` | `1.13e-14` | `(504, 505)` | `(0.001, 57.08)` | `(-0.39, -11.70, 17.76)` | `prong` |
| 20 | `538` | `0.001122` | `0.000399` | `0.000367` | `2.34e-11` | `(136, 497)` | `(35.39, 2.94)` | `(3.25, 1.66, 13.63)` | `gallery/shank` |

*(Edge `#21` also exceeds `0.001 mm` and lies in `[0.001, 0.001122] mm`.)*

### Exact Vertex / Segment-Midpoint / Knot-Span Verification of Top Defects

| Edge | Deg | `edge.Tol` | Exact Findings |
| ---: | ---: | ---: | --- |
| `528` | `1` (427 pts) | `0.094533` | **Genuine severe gap**: `vtx_t0−t1 = 0.231130 mm`, `mid_t0−t1 = 0.167505 mm`, `t→e = (0.063820, 0.094533)`, curve `t0↔t1 = (0.114210, 0.150837) mm` (matches the pipeline's `max 0.15 mm` note). Worst point at `(4.038, 1.597, 11.834)`. Adjacent face `f=177` also contains intra-face mesh defects right nearby at `(3.966, 1.592, 11.718)`. |
| `503` | `3` (knot check) | `0.013268` | **Localized knot-span excursion**: missed by 20-pt uniform sampling (`0.000025 mm`), but knot+midpoint check yields `t1→e = 0.013268 mm`, exact match to `edge.Tolerance` (`t0→e = 0.000050 mm`, `t0→t1 = 0.000585 mm`). |
| `523` | `1` (237 pts) | `0.005731` | Vertices coincide (`0.000000 mm`), **midpoint chord bow** across curved surface: `mid_t0−t1 = 0.005754 mm`, `mid_t1−e = 0.005754 mm`. |
| `1325` | `1` (235 pts) | `0.005140` | Mirror of `e=523`: vertices coincide (`0.000000 mm`), `mid_t0−t1 = 0.005927 mm`, `mid_t1−e = 0.006065 mm`. |
| `1670` | `1` (159 pts) | `0.003792` | `t1` reversed; aligned vertices coincide (`0.000000 mm`), midpoint chord bow `mid_t0−e = 0.001607`, `mid_t1−e = 0.003166`, `mid_t0−t1 = 0.002182 mm`. |

### Question A Answer: Will Rhino `Join` at `abs_tol = 0.001 mm` succeed after `Explode`?
**No.** Rhino `Join` joins two naked edges from exploded single-face Breps only when edge deviation stays within `2 × abs_tol = 0.002 mm` (with matching endpoint tolerance).
- **`18` interior edges** have stored `edge.Tolerance > 0.002 mm` (affecting **`22` faces**), and **`21` interior edges** exceed `0.001 mm` (`25` faces).
- **`17` interior edges** exceed `0.002 mm` even on the sparse 20-point `trim_gap` check (`22 > 0.001 mm`).
- **`4` vertices** (the symmetric cluster at `(±3.56, ±0.80, 8.60)`) have `vert.Tolerance = 0.004516 mm` (`> 2 × 0.001 mm`), and **`8` interior edges** have endpoint gap `ep_gap > 0.002 mm` (`max = 0.004818 mm`).
- **`e=528`** alone (`edge.Tolerance = 0.0945 mm`, curve-to-curve `0.151 mm`, vertex-to-vertex `0.231 mm`) exceeds the `0.002 mm` join threshold by **~47×–115×**, guaranteeing naked edges at `(4.04, 1.60, 11.83)` plus additional failures along the symmetric `bead/shank` cluster (`e=58/250/917/1109`, `e=571/616/1444/1489`, `e=57/249/916/1108`), `e=503`, `e=523`/`1325`, `e=450`, and `e=1670`.
- Note: **`1,494 / 1,515` (`98.6%`)** of interior edges already have `edge.Tolerance < 0.001 mm` (and `191 / 191` seam edges do). Naked edges after `Explode`+`Join` are concentrated in **~18–21 defective edges** (dominated by `e=528`, `e=503`, `e=523/1325`, `e=1670`, and the 4-way symmetric `bead/shank` cluster around `(±3.56–3.98, ±0.80, 8.42–8.82)`).

---

## B. Mesh Weld Trial (`Final_Solid` Render Meshes)

Combined render mesh extracted from all `514` faces: **`66,992` vertices**, **`69,054` triangles** (`0` quads), total surface area **`1,347.02 mm²`**, signed volume **`495.43 mm³`**.

### Before-Weld & Exact-0 Weld Diagnosis

| State | Verts | Tris (Valid) | Zero-Area (exact / `<1e-12`) | Open Edges | Non-Manifold Edges | Orient Conflicts | Vertex Comps | Edge Comps | Watertight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Before weld (raw) | 66,992 | 69,054 | 0 / 0 | 61,021 | 1 | 2 | 3,002 | 7,181 | **No** |
| Exact `0.0 mm` float32 merge | 51,433 | 69,054 | 0 / 0 | 33,810 | 10 | 13 | 395 | 593 | **No** |

**Key root-cause finding (two separate mechanisms)**:
1. **Intra-face crease splitting (`27,211` of `61,021` open edges)**: `jcd23dm/rendermesh.py` splits vertices wherever `dot(face_normal, vertex_normal) < 0.75`, producing `15,559` exact duplicate vertices inside faces. Merging only bit-identical coordinates (`0.0 mm`) immediately drops open edges `61,021 → 33,810` and `vertex_components` `3,002 → 395`.
   - The `1` raw non-manifold edge (`f=177` at `[3.966, 1.592, 11.718]`) and `9` more revealed by exact-0 merge all sit inside just **`3` faces**: `f=177` (`4` nm, `5` orient), `f=240` (`4` nm, `5` orient), and `f=502` (`2` nm, `3` orient).
2. **Inter-face T-junctions (`33,810` remaining open edges)**: Adjacent faces are tessellated independently in `(u, v)` without shared boundary edge vertices. Sampling `2,000` of the `33,810` post-exact-0 open edges:
   - Distance from open-edge midpoint to **nearest other-face triangle**: median **`0.000808 mm`**, p95 **`0.011004 mm`** (`1,110/2,000 = 55.5%` `< 0.001 mm`, `1,758/2,000 = 87.9%` `< 0.005 mm`, `1,895/2,000 = 94.8%` `< 0.01 mm`).
   - Distance from open-edge midpoint to **nearest other-face vertex**: median **`0.025063 mm`**, p95 **`0.110993 mm`**, max `4.218 mm` (`1,964/2,000 = 98.2%` `> 0.001 mm`, `1,502/2,000 = 75.1%` `> 0.01 mm`, `1,143/2,000 = 57.2%` `> 0.02 mm`).
   - That gap ratio (`0.00081 mm` to triangle vs `0.0251 mm` to vertex = **~31×**) is the signature of **non-conforming T-junctions**.

### Vertex Weld Results (Spatial-Hash Radius Graph + Centroid Collapse)

| Weld Tol (mm) | Scope | Verts | Valid Tris | Collapsed Tris | Zero-Area | Open Edges | Non-Manifold | Orient Conflicts | Vertex Comps | Edge Comps | Max Move (mm) | p95 Move (mm) | Area (mm²) | Vol (mm³) | Watertight |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `0.000` (raw) | before | 66,992 | 69,054 | 0 | 0 | 61,021 | 1 | 2 | 3,002 | 7,181 | `0.000000` | `0.000000` | 1,347.02 | 495.43 | **No** |
| `0.001` | requested | 47,336 | 67,991 | 1,063 (1.5%) | 0 | 30,997 | 56 | 96 | 1 | 301 | `0.002115` | `0.000001` | 1,347.02 | 495.42 | **No** |
| `0.005` | requested | 42,427 | 63,679 | 5,375 (7.8%) | 0 | 27,634 | 95 | 150 | 1 | 112 | `0.014507` | `0.002723` | 1,346.91 | 495.37 | **No** |
| `0.010` | requested | 37,953 | 60,381 | 8,673 (12.6%) | 0 | 23,190 | 467 | 836 | 1 | 49 | `0.073333` | `0.007488` | 1,346.86 | 495.24 | **No** |
| `0.020` | requested | 31,482 | 53,350 | 15,704 (22.7%) | 0 | 17,341 | 848 | 1,514 | 1 | 35 | `0.127189` | `0.030637` | 1,345.62 | 495.22 | **No** |
| `0.050` | extra ref | 21,299 | 39,736 | 29,318 (42.5%) | 0 | 7,720 | 984 | 1,793 | 1 | 7 | `0.485091` | `0.144394` | 1,337.41 | 493.53 | **No** |
| `0.100` | extra ref | 12,351 | 23,800 | 45,254 (65.5%) | 0 | 1,850 | 254 | 453 | 1 | 7 | `1.071161` | `0.373294` | 1,337.50 | 497.09 | **No** |

*(Note: chaining inside union-find radius clusters causes `max_vertex_movement > tol` at larger tolerances.)*

### Question B Answer: Smallest weld tolerance giving a watertight single-component mesh for ZBrush OBJ?
**None of the tested tolerances (`0.001`, `0.005`, `0.01`, `0.02` mm — nor even `0.05` or `0.10` mm) yields a watertight mesh.**
- Vertex-connected components drop to `1` immediately at `0.001 mm`, but **edge-connected components remain fragmented** (`301` at `0.001 mm`, `35` at `0.02 mm`, `7` at `0.10 mm`) with tens of thousands of open edges and escalating non-manifold/orientation corruption.
- At `0.02 mm`, welding destroys **22.7% of triangles** (`15,704` collapsed) and moves vertices up to **`0.127 mm`** (exceeding the ring's `0.12 mm` thin-wall threshold) while still leaving **`17,341` open edges**, **`848` non-manifold edges**, and **`1,514` orientation conflicts**.
- Root cause: **T-junctions require conforming edge-shared tessellation (or direct export from the watertight boolean manifold / remeshing)** — vertex welding cannot close T-junctions without collapsing the mesh.

---

## C. Face Fragmentation (`514` Faces)

### Area Distribution

Total area: **`1,347.02 mm²`** | Min: **`0.000011 mm²`** | Median: **`0.411 mm²`** | 95th pct: **`8.492 mm²`** | Max: **`93.391 mm²`**

| Cumulative Threshold | Count | % of 514 | Disjoint Bucket | Count | % of 514 |
| --- | ---: | ---: | --- | ---: | ---: |
| `< 0.01 mm²` | **57** | 11.1% | `[0, 0.01) mm²` | 57 | 11.1% |
| `< 0.1 mm²` | **131** | 25.5% | `[0.01, 0.1) mm²` | 74 | 14.4% |
| `< 1.0 mm²` | **290** | 56.4% | `[0.1, 1.0) mm²` | 159 | 30.9% |
| All faces | 514 | 100.0% | `[1.0, ∞) mm²` | 224 | 43.6% |

### Regional Breakdown (Which Region Creates the Most Tiny Faces?)

| Region | Faces | Total Area (mm²) | `< 0.01 mm²` | `< 0.1 mm²` | `< 1.0 mm²` | `≥ 1.0 mm²` | Share of `< 0.1 mm²` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`bead/shank`** | **370** | 542.82 | **40** | **90** | 206 | 164 | **68.7%** |
| `shank` | 65 | 245.57 | 5 | 18 | 35 | 30 | 13.7% |
| `gallery/shank` | 48 | 60.14 | 5 | 11 | 34 | 14 | 8.4% |
| `gallery` | 16 | 155.72 | 4 | 9 | 12 | 4 | 6.9% |
| `prong` | 15 | 342.77 | 3 | 3 | 3 | 12 | 2.3% |
| **Total** | **514** | **1,347.02** | **57** | **131** | **290** | **224** | **100.0%** |

- **`bead/shank`** overwhelmingly dominates face fragmentation: **40 of 57 faces `< 0.01 mm²` (`70.2%`)** and **90 of 131 faces `< 0.1 mm²` (`68.7%`)**.
- By surface family, **`NURBS(NR, d3x3, 10x9)`** alone accounts for **160 / 514 total faces (`31.1%`)**, **36 / 57 faces `< 0.01 mm²` (`63.2%`)**, and **80 / 131 faces `< 0.1 mm²` (`61.1%`)** — all located in the shoulder bead/side-setting band (`|x| ∈ [0.77, 9.81]`, `|y| ∈ [1.17, 1.52]`, `z ∈ [-0.01, 10.12]`).
- Full surface-type counts for `< 0.1 mm²` (`131` faces): `10x9` (`80`), `21x11` (`14`), `14x15` (`9`), `10x15` (`8`), `16x15` (`6`), `19x15` (`4`), `12x11` (`4`), `10x19` (`2`), `17x12` (`2`), `10x23` (`1`), `17x17` (`1`).

### Smallest 20 Faces

*(All are `NURBS(NR, d3x3)` with `1` loop.)*

| # | Face | Area (mm²) | Tris | Trims | Surface `(nu×nv)` | Centroid XYZ | BBox `(dx×dy×dz)` | Region | Nearest Components |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| 1 | `204` | `0.000011` | 1 | 3 | `21x11` | `(8.90, -0.62, 7.68)` | `0.018×0.001×0.026` | `bead/shank` | `Comp_01, Comp_02` |
| 2 | `467` | `0.000011` | 1 | 3 | `21x11` | `(-8.90, -0.62, 7.68)` | `0.018×0.001×0.026` | `bead/shank` | `Comp_04, Comp_05` |
| 3 | `247` | `0.000036` | 1 | 3 | `14x15` | `(-2.30, 1.58, 13.93)` | `0.008×0.009×0.000` | `gallery` | `Comp_03, Comp_05, Comp_09, Comp_02` |
| 4 | `245` | `0.000052` | 1 | 3 | `14x15` | `(-2.29, -1.58, 13.93)` | `0.010×0.011×0.000` | `gallery` | `Comp_03, Comp_05, Comp_10, Comp_02` |
| 5 | `248` | `0.000168` | 1 | 2 | `14x15` | `(0.00, -8.84, 15.24)` | `0.000×0.276×0.009` | `prong` | `Comp_03, Comp_07` |
| 6 | `133` | `0.000344` | 29 | 2 | `16x15` | `(0.00, -0.43, -8.78)` | `0.002×2.028×0.295` | `shank` | `Comp_02, Comp_05` |
| 7 | `130` | `0.000379` | 11 | 2 | `16x15` | `(-0.27, -1.11, -9.81)` | `0.891×0.000×0.049` | `shank` | `Comp_02, Comp_05` |
| 8 | `378` | `0.000982` | 30 | 2 | `16x15` | `(-0.00, 0.01, -8.73)` | `0.002×2.022×0.289` | `shank` | `Comp_02, Comp_05` |
| 9 | `504` | `0.000993` | 5 | 2 | `17x12` | `(-0.41, -11.69, 17.75)` | `0.071×0.038×0.021` | `prong` | `Comp_07` |
| 10 | `194` | `0.001162` | 4 | 3 | `12x11` | `(4.77, 0.85, 12.61)` | `0.249×0.029×0.301` | `gallery/shank` | `Comp_02, Comp_08` |
| 11 | `455` | `0.001162` | 4 | 3 | `12x11` | `(-4.77, 0.85, 12.61)` | `0.249×0.029×0.301` | `gallery/shank` | `Comp_05, Comp_09` |
| 12 | `454` | `0.001373` | 4 | 4 | `12x11` | `(-5.15, 0.72, 12.16)` | `0.258×0.148×0.290` | `gallery/shank` | `Comp_05, Comp_09` |
| 13 | `193` | `0.001378` | 4 | 4 | `12x11` | `(5.15, 0.72, 12.16)` | `0.258×0.148×0.290` | `gallery/shank` | `Comp_02, Comp_08` |
| 14 | `501` | `0.001540` | 6 | 2 | `17x12` | `(0.42, 11.69, 17.76)` | `0.083×0.043×0.034` | `prong` | `Comp_06` |
| 15 | `178` | `0.005520` | 4 | 2 | `10x23` | `(4.46, 1.59, 12.24)` | `0.167×0.053×0.154` | `gallery/shank` | `Comp_02, Comp_08` |
| 16 | `239` | `0.005903` | 1 | 3 | `14x15` | `(2.82, -1.69, 13.93)` | `0.195×0.064×0.000` | `gallery` | `Comp_02, Comp_03, Comp_11` |
| 17 | `117` | `0.008147` | 6 | 3 | `10x9` | `(8.96, -1.29, 1.39)` | `0.330×0.026×0.063` | `bead/shank` | `Comp_01, Comp_02` |
| 18 | `365` | `0.008147` | 6 | 3 | `10x9` | `(-8.96, -1.29, 1.39)` | `0.330×0.026×0.063` | `bead/shank` | `Comp_04, Comp_05` |
| 19 | `55` | `0.008175` | 6 | 3 | `10x9` | `(8.96, 1.29, 1.39)` | `0.330×0.026×0.063` | `bead/shank` | `Comp_01, Comp_02` |
| 20 | `304` | `0.008175` | 6 | 3 | `10x9` | `(-8.96, 1.29, 1.39)` | `0.330×0.026×0.063` | `bead/shank` | `Comp_04, Comp_05` |

Notice the symmetric sliver pairs created at boolean component boundaries (e.g., `204/467` at `(±8.90, -0.62, 7.68)`, `133/378` razor slivers across `x=0` where `Comp_02` and `Comp_05` meet, `194/455` and `193/454` at `(±4.77..5.15, 0.72..0.85, 12.16..12.61)`, and `117/365/55/304` at `(±8.96, ±1.29, 1.39)`).

---

## Conclusions for Stage E Remediation Planning

1. **Explode + Join naked edges (CAD Brep problem — separate from mesh)**:
   - The online converter was **not** the cause. Our own Rhino 5 `.3dm` already has `21` interior edges with `edge.Tolerance > 0.001 mm` (`18 > 0.002 mm`) and `4` vertices at `0.0045 mm`, so `Explode` + `Join` at `0.001 mm` will fail on those edges.
   - Top priority targets: **`e=528`** (`0.0945 mm` edge tol / `0.151 mm` curve gap / `0.231 mm` vertex gap at `(4.04, 1.60, 11.83)`, adjacent to defective face `f=177`), **`e=503`** (`0.0133 mm` knot excursion), **`e=523`/`1325`** (`0.0057`/`0.0051 mm` `deg=1` midpoint bow), **`e=1670`** (`0.0038 mm`), and the 4-way symmetric **`bead/shank` cluster** at `(±3.56–3.98, ±0.80, 8.42–8.82)` (`12` edges, `0.0021–0.0027 mm`).
   - Also inspect the `57` sliver faces `< 0.01 mm²` (notably `f=204/467`, `f=247/245/248`, `f=133/130/378` razor strips).
2. **Fragmented ZBrush OBJ (Render mesh problem — separate from Brep edge tolerances)**:
   - Driven overwhelmingly by **(a)** intra-face crease vertex splitting in `rendermesh.py` (`27,211` open edges at `0.0 mm` distance) and **(b)** independent per-face UV tessellation creating **`33,810` non-conforming T-junction open edges** (median `0.00081 mm` to neighbor triangle vs `0.0251 mm` to neighbor vertex).
   - **Vertex welding cannot solve this** at any geometry-safe tolerance. Stage E should produce OBJ meshes via conforming shared-edge Brep tessellation (no crease-splitting) or directly export a watertight manifold mesh from the boolean engine, and eliminate the intra-face fold/non-manifold defect in faces `177`, `240`, and `502`.
3. **Tiny face fragmentation**:
   - Concentrated in **`bead/shank`** (`90/131` faces `< 0.1 mm²`, dominated by `80` faces of `NURBS(NR, d3x3, 10x9)`) plus symmetric razor slivers along `Component_02`/`05` and `gallery/shank` boolean seams.
