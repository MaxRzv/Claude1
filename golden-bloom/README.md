# Golden Bloom

A two-part kinetic sculpture for a 256 x 256 mm printer such as the Bambu Lab P1S. A 233-petal flower balances on a needle post. Spin it and film it, and at certain speeds the petals appear to pour endlessly out of the center.

No supports, bearings, magnets, glue, or hardware.

## Files

| File | Purpose |
|---|---|
| `print/golden-bloom_plate.3mf` | Both parts on one plate, for a single-color print |
| `print/golden-bloom_rotor.stl` | Flower, 115 x 114 x 65 mm (4.5 x 4.5 x 2.6 in) |
| `print/golden-bloom_stand.stl` | Stand, 126 x 126 x 53 mm (5.0 x 5.0 x 2.1 in) |
| `Golden Bloom Assembly Guide.docx` | Illustrated step-by-step guide: prepare, assemble, spin, film, troubleshoot |
| `golden-bloom_simulator.html` | Interactive preview with adjustable speed, frame rate, and shutter; works offline |
| `golden-bloom_preview.mp4` | Rendered preview at the main speed |
| `src/bloom.py`, `src/verify.py` | Parametric source and checks |

## Print settings (starting point)

| Setting | Value |
|---|---|
| Material / nozzle | PLA, 0.4 mm |
| Layer height | 0.16 mm |
| Walls | 4 |
| Infill | 25 % gyroid; 50 % for a heavier stand |
| Supports | Off |
| Orientation | As supplied |

For two colors, print the parts as two separate jobs. On one plate, an automatic filament changer would swap colors on every shared layer.

## Use

1. Remove any strings from the cup inside the flower and any blob from the post tip.
2. Lower the flower onto the post. It should hang level and swing back when tipped.
3. Hold the saucer rim, twist the central bud clockwise (seen from above), and let go.
4. Film from above at an angle, in bright light. Lock the camera to a fixed frame rate and use a shutter of 1/1000 s or faster.

| Apparent motion (clockwise spin) | Turn per frame | 24 fps | 30 fps | 60 fps |
|---|---|---|---|---|
| Blooms outward, strongest | 137.5 deg | 550 rpm | 688 rpm | 1375 rpm |
| Folds inward | 85.0 deg | 340 rpm | 425 rpm | 850 rpm |
| Blooms outward | 52.5 deg | 210 rpm | 263 rpm | 525 rpm |
| Folds inward, faint | 32.5 deg | 130 rpm | 162 rpm | 325 rpm |

The flower passes through these speeds as it slows down, so the motion reverses by itself.

Flashing light can trigger seizures in people with photosensitive epilepsy. Filming does not need a strobe light; do not use one around anyone at risk.

## How it works

- Petal *n* sits at *n* x 137.508 deg, the golden angle. Turning the flower by that angle puts every petal almost exactly where its neighbor was, one step nearer or farther from the center.
- Petal opening follows a wave 34 petals long, so the petals also appear to open and close.
- The pivot is above the center of mass, so the flower rights itself.
- Its spin inertia is greater than its tilt inertia about the pivot, so spinning faster does not make it lean more.

The effect was pioneered by the artist John Edmark in his "Blooms" sculptures. This geometry is an independent design.

## Verification status

Checked in software: closed single-body meshes, overhangs, tilt clearance to 14 deg, slicing in PrusaSlicer, balance computed from the sliced toolpaths, and the apparent motion. Not yet physically printed, and not sliced in Bambu Studio.

To rebuild: `pip install numpy scipy trimesh manifold3d shapely networkx lxml`, then `python3 src/bloom.py`.
