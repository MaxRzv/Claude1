"""Layer-by-layer support check. usage: check_print.py panel1|...|panel4|cups|balls|control"""
import sys, numpy as np, mobile as M, field as F
from manifold3d import CrossSection as CS, JoinType
def stand(p, q): return p.rotate([0, 0, -90 * q]).rotate([90, 0, 0])
def check(name, q, dz=.2, show=True):
    b = q.bounding_box(); z0 = b[2]; prev = q.slice(z0 + dz / 2); isl = 0; worst = (0, 0); big = []; steep = 0.0
    for i in range(1, int((b[5] - z0) / dz)):
        z = z0 + (i + .5) * dz; cur = q.slice(z)
        near = prev.offset(.35, JoinType.Round, 2, 16)
        for c in cur.decompose():
            if c.area() < .15: continue
            if (c ^ prev.offset(.05, JoinType.Round, 2, 12)).area() < .02: 
                g = next((d for d in (.1, .2, .3, .5, .8, 1.2, 2, 4) if not (c ^ prev.offset(d, JoinType.Round, 2, 12)).is_empty()), 9)
                if g > .3 and c.area() > .5: isl += 1              # nearer or smaller specks fuse to the line beside them
                big.append(("ISLAND" if g > .3 and c.area() > .5 else "speck", round(z - z0, 1), "gap", g, "area", round(c.area(), 1))); continue
            for f in (c - near).decompose():
                if f.area() < .3: continue
                lo, hi = 0, 12.0                                      # reach of unsupported material past the layer below
                for _ in range(7):
                    m = (lo + hi) / 2
                    if (f - prev.offset(m, JoinType.Round, 2, 16)).area() > .02: lo = m
                    else: hi = m
                if lo > .55: steep += f.area() * dz                      # beyond about 70 degrees from vertical
                if lo > worst[0]: worst = (lo, z - z0)
                if lo > 2.5: big.append((round(lo, 1), round(z - z0, 1), [round(v, 1) for v in f.bounds()]))
        prev = cur
    print(f"{name:12s} islands {isl:3d}  longest unsupported reach {worst[0]:.1f} mm at {worst[1]:.1f}  over 2.5 mm: {sum(b[0] not in ('ISLAND', 'speck') for b in big)}  specks {sum(b[0] == 'speck' for b in big)}  steep volume {steep:.0f} mm3", [b for b in big if b[0] == 'ISLAND'][:6] if show else "", flush=True)
if __name__ == "__main__":
    a = sys.argv[1]
    if a.startswith("panel"): i = int(a[5]) - 1; check(a, stand(M.panels(True)[i], i))
    if a == "control": check("CONTROL panel 1 printed lying flat", M.panels(False)[0], show=False)
    if a == "cups":
        for n in F.NAMES: check("cup_" + n, M.level(n, M.cup(n)))
    if a == "balls":
        for n in F.NAMES:
            for k in (True, False): check(n + (" N" if k else " S"), M.union(M.half(n, k).values()), .12)
