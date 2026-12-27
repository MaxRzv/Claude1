# Eclipse Engine

A hand-cranked, 3D-printed mechanical computer for a 256 x 256 mm printer such as the Bambu Lab P1S. One crank drives a Sun hand, a Moon hand with a variable-speed (pin-and-slot) drive, a Moon phase ball, and a retrograde node ring that marks when solar and lunar eclipses can happen.

No supports, bearings, screws, or other metal hardware. The Moon ball halves are joined with two offcuts of 1.75 mm filament.

**Status (2026-12-27): not physically printed.** All results below are from software checks.

## Files

| File | Purpose |
|---|---|
| `Eclipse Engine Simulator.html` | Interactive 3D model driven by the real tooth counts; works offline |
| `Eclipse Engine Assembly Guide.docx` | Printing, assembly, setting, use, troubleshooting |
| `print/plate_0` to `plate_8` `.3mf` | Nine plates, grouped by color. Print `plate_0_fit_test` first |
| `print/stl/` | Every part as an STL, in print orientation |
| `src/engine.py` | Parametric model and kinematics |
| `src/check_*.py`, `src/make_print.py` | Verification scripts and plate export |

## Gear trains

| Output | Train | Result |
|---|---|---|
| Moon to Sun | 62/20 x 69/16 | 13.36875 : 1 |
| Sun to perigee turntable | 68/35 x 82/18 | 8.85 years per turn |
| Sun to node ring | 68/35 x 115/12, internal ring | 18.6 years per turn, retrograde |
| Lunar anomaly | 42-14-42 on the turntable, pin radius 20 mm, offset 2.195 mm | 6.29 degree equation of the center |
| Phase ball | 16:16 bevel | Sun-Moon angle |

## Print settings

PLA, 0.4 mm nozzle, 0.20 mm layers, 3 walls, 15 % gyroid infill, no supports. Slicer estimate: 469 g, 25 h 47 min. Add a brim to `frame_pin`, `arbor_b_lower`, and `ball_shaft`.

## Checks

Run from `src/` with numpy, scipy, trimesh, manifold3d, shapely, matplotlib, and ephem installed.

| Script | Checks |
|---|---|
| `check_mesh.py 0 1` | Part interference in 22 poses over about 18 years, with half-tooth-out controls |
| `check_motion.py sweep`, `check_motion.py path` | Full rotations and the assembly path, with wrong-order controls |
| `check_print.py 0 1` | Unsupported spans in print orientation, with an upside-down control |
| `check_sky.py` | Hands and eclipse windows against the PyEphem ephemeris |

Friction, crank torque, taper grip, and printed tolerances are not verified.
