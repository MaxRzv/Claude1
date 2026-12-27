"""Slice-by-slice overhang audit of every part in print orientation (plus an upside-down control)."""
import numpy as np, sys, shapely
from shapely.ops import unary_union
import engine as E
o = E.for_print(E.build())
def poly(q, z):
    c = q.slice(z); P = [shapely.Polygon(p) for p in c.to_polygons() if len(p) > 2]
    s = shapely.Polygon()
    for p in sorted(P, key=lambda p: -p.area): s = s.symmetric_difference(p.buffer(0))
    return s
def audit(q, lh=.2):
    b = q.bounding_box(); zs = np.arange(b[2] + lh / 2, b[5], lh); prev = None; isl = 0; worst = (0, 0)
    for z in zs:
        s = poly(q, float(z))
        if prev is not None:
            for g in getattr(s, "geoms", [s]):
                if g.area > .1 and not g.intersects(prev): isl += 1
            free = s.difference(prev.buffer(lh * 1.5))
            # reach = how far unsupported plastic sits from support
            for g in getattr(free, "geoms", [free]):
                if g.area > .3:
                    reach = max(prev.distance(shapely.Point(p)) for p in g.exterior.coords)
                    if reach > worst[0]: worst = (reach, z)
        prev = s
    return isl, worst
names = [n for n in o if n not in ("dial_marks", "node_marks")]
w, nw = int(sys.argv[1]), int(sys.argv[2])
for n in names[w::nw]:
    i, (r, z) = audit(o[n]); print(f"{n:15s} islands {i}  longest unsupported reach {r:4.1f} mm at z {z:.1f}")
if w == 0:
    i, (r, z) = audit(o["sun_gear"].rotate([180, 0, 0])); print(f"CONTROL sun_gear upside down: islands {i} reach {r:.1f} mm")
