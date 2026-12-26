"""Printability, clearance and toolpath-mass checks.
usage: verify.py overhang <stl> | tilt | gcode <file> <stl>"""
import re, sys
import numpy as np, trimesh, shapely
from shapely.ops import unary_union
import bloom as B
FLIP = "--flip" in sys.argv

def layers(path, lh=.16):
    m = trimesh.load(path)
    if FLIP:                              # control: upside down must fail
        m.apply_transform(np.diag([1, -1, -1, 1])); m.apply_translation([0, 0, -m.bounds[0][2]])
    zs = np.arange(lh / 2, m.bounds[1][2], lh)
    out = []
    for s in m.section_multiplane([0, 0, 0], [0, 0, 1], zs):
        out.append(unary_union([p.buffer(0) for p in s.polygons_full]) if s is not None else shapely.Polygon())
        if s is not None:
            T = s.metadata.get("to_3D", np.eye(4))
            out[-1] = shapely.affinity.affine_transform(out[-1], [*T[0, :2], *T[1, :2], T[0, 3], T[1, 3]])
    return zs, out

def overhang(path, lh=.16):
    zs, P = layers(path, lh)
    isl = []; worst = []
    for i in range(1, len(P)):
        for g in getattr(P[i], "geoms", [P[i]]):
            if g.area > .02 and not g.intersects(P[i - 1]):
                isl.append((round(zs[i], 2), round(g.area, 2), np.round(g.centroid.coords[0], 1).tolist()))
        # anything reaching past 45 deg (one layer height) and past 60 deg
        o45 = P[i].difference(P[i - 1].buffer(lh * 1.05)).area
        o60 = P[i].difference(P[i - 1].buffer(lh * 1.75))
        d = max((p.hausdorff_distance(P[i - 1].intersection(p.buffer(2))) for p in getattr(o60, "geoms", [o60]) if p.area > .05), default=0)
        worst.append((o60.area, zs[i], o45, d))
    print(path.split("/")[-1], "UPSIDE-DOWN CONTROL" if FLIP else "", "islands:", len(isl), isl[:4])
    w = sorted(worst, reverse=True)[:6]
    print(" area beyond 60 deg, worst layers (mm2, z, area beyond 45, reach mm):", [tuple(round(float(v), 2) for v in x) for x in w])
    print(" total beyond 45:", round(sum(x[2] for x in worst), 1), "of", round(sum(p.area for p in P), 0), "mm2")

def tilt():
    rot, st = (trimesh.load(f"{B.OUT}/golden-bloom_{n}.stl") for n in ("rotor", "stand"))
    tip = st.bounds[1][2]; lift = tip - B.cup_z()
    from manifold3d import Manifold, Mesh
    mk = lambda t: Manifold(Mesh(t.vertices.astype(np.float32), t.faces.astype(np.uint32)))
    R, S = mk(rot), mk(st)
    print("lift", lift, "tip", tip)
    ANG = (0, 3, 6, 8, 10, 12, 14, 30)  # 30 is a control that must collide
    for a in ANG:
        v = []
        for az in (0, 90, 200):
            r = R.translate([0, 0, lift + .02]).translate([0, 0, -(tip - B.TIP_R)]).rotate([0, 0, az]).rotate([a, 0, 0]).translate([0, 0, tip - B.TIP_R])
            v.append((r ^ S).volume())
        print(f" lean {a:2d} deg: interference mm3", np.round(v, 3))

def gcode(path, stl):
    x = y = z = e = 0.; seg = []; rel = False
    for L in open(path):
        if L.startswith("M83"): rel = True
        if L.startswith("M82"): rel = False
        if L.startswith("G92"): 
            m = re.search(r"E([-\d.]+)", L); e = float(m[1]) if m else e
        if not L.startswith(("G1 ", "G0 ")): continue
        w = {k: float(v) for k, v in re.findall(r"([XYZE])(-?[\d.]+)", L.split(";")[0])}
        nx, ny, z = w.get("X", x), w.get("Y", y), w.get("Z", z)
        if "E" in w:
            d = w["E"] if rel else w["E"] - e
            e = w["E"]
            if d > 0 and (nx != x or ny != y): seg.append(((x + nx) / 2, (y + ny) / 2, z, d))
        x, y = nx, ny
    s = np.array(seg); m = s[:, 3] * np.pi * 1.75 ** 2 / 4 * B.RHO
    # bed position -> model frame, from the slicer's bounding-box centring
    b = trimesh.load(stl).bounds.mean(0)
    q = s[:, :3] - [128 - b[0], 128 - b[1], .08]
    M = m.sum(); c = (q * m[:, None]).sum(0) / M
    piv = B.cup_z() - B.TIP_R
    p = q - [0, 0, piv]
    I = (m * (p ** 2).sum(1)).sum() * np.eye(3) - (p * m[:, None]).T @ p
    D = dict(mass=M, com=c, Ip=I, drop=piv - c[2])
    print(f"toolpath mass {M:.1f} g  com {np.round(c,3)}  below pivot {D['drop']:.1f} mm")
    print(f" Ispin {I[2,2]:.0f} g mm2  Ispin/Itilt {I[2,2]/((I[0,0]+I[1,1])/2):.3f}  Ixz,Iyz {I[0,2]:.0f},{I[1,2]:.0f}")
    print(" lean deg:", {r: round(float(B.tilt_deg(D, r)), 3) for r in (100, 263, 425, 688)})

if __name__ == "__main__":
    c, *a = [q for q in sys.argv[1:] if q != "--flip"]
    dict(overhang=overhang, tilt=tilt, gcode=gcode)[c](*a)
