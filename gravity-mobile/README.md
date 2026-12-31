# Gravity Mobile (revision B)

A 480 mm (18.9 in) hanging solar system. One continuous mesh follows Newton's gravitational potential, so heavier bodies make deeper and wider wells. Planet angles are real for 2027-01-01.

**Status (2026-12-31): not physically printed.** Checked in software only.

![Overview](overview.png)
![Each planet's well at the same scale](wells.png)

| File | Purpose |
|---|---|
| `Gravity Mobile Viewer.html` | Interactive 3D model with the numbers for each body |
| `Gravity Mobile Guide.docx` | Calculation, printing, assembly, and hanging |
| `print/*.3mf` | Nine plates for a 256 mm bed. Start with plate 1. |
| `print/stl/` | The same plates as STL, one file per color |
| `src/` | Parametric model and checks |

## Physics

`height = -38 mm2 x sum over the nine bodies of m / d`, with `m = (mass / Earth mass)^(1/3)` and `d` the distance across the model in mm.

- **One scaling rule:** every real mass, orbit distance, and radius enters as its cube root. At true scale, with the same Sun well, Earth's well would be 0.05 mm deep.
- **One exaggeration:** balls are 1.7 times their cube-root size.
- **Check:** fitting Newton's law to the exported STL surface, with all nine masses unknown, returns the real masses to within 0.5%.

Revision B replaces a logarithmic depth law that flattened the differences between planets.

## Rebuild and check

Requires Python 3 with `numpy scipy trimesh manifold3d contourpy ephem global-land-mask rtree`. Run from `src/`:

- `make_print.py` writes the plates
- `check_field.py` compares the exported parts with Newton's law and recovers the masses
- `check_fit.py` checks interference and funnel insertion
- `check_print.py panel1` checks for unsupported areas (also `panel2` to `panel4`, `funnel`, `balls`, `control`)
- `hang.py` calculates mass, balance, cord lengths, and sag

To use another date, change `DATE` in `src/field.py` and rerun every check.
