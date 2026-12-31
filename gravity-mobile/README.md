# Gravity Mobile

A 480 mm (18.9 in) hanging solar system. Each body sits in a well in a curved mesh, and the mesh depth is calculated from gravitational potential. Planet angles are real for 2027-01-01.

**Status (2026-12-31): not physically printed.** Checked in software only.

![Top view](map.png)

| File | Purpose |
|---|---|
| `Gravity Mobile Viewer.html` | Interactive 3D model with the numbers for each body |
| `Gravity Mobile Guide.docx` | Calculation, printing, assembly, and hanging |
| `print/*.3mf` | Eight plates for a 256 mm bed. Start with plate 1. |
| `print/stl/` | The same plates as STL, one file per color |
| `src/` | Parametric model and checks |

## Depth law

`depth = 18 mm x sum over the nine bodies of log10(1 + GM / (s x 10 MJ/kg))`

`s` is the distance to each body. Orbit radii, ball sizes, and the area around each planet are compressed or widened by fixed formulas; see `src/field.py` and the guide.

## Rebuild and check

Requires Python 3 with `numpy scipy trimesh manifold3d contourpy ephem global-land-mask rtree`. Run from `src/`:

- `make_print.py` writes the plates
- `check_field.py` compares the exported panels with the depth law
- `check_fit.py` checks interference and cup insertion
- `check_print.py panel1` checks for unsupported areas (also `panel2` to `panel4`, `cups`, `balls`, `control`)
- `hang.py` calculates mass, balance, cord lengths, and sag

To use another date, change it in `src/field.py`. Moved planets change the panels, so rerun every check.
