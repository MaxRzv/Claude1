"""Write STLs and plated 3MF files."""
import os, zipfile, numpy as np, trimesh
import engine as E
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "print")
o = E.for_print(E.build())
def coupon():
    """Fit test: two posts at the planet spacing, one cap, two meshing gears."""
    c = 1.25 * (14 + 16) / 2
    base = E.ext(E.CS.hull(E.circ(9) + E.circ(9).translate([c, 0])), 0, 3)
    pst = E.cyl(3.5, 2, 9) + E.tip(9)
    return {"fit_base": base + pst + pst.translate([c, 0, 0]),
            **{f"fit_gear_{z}": E.disc(E.gear(z, 1.25), 0, 5) - E.cyl(3.5 + E.RUN, -1, 9) for z in (14, 16)}}
o.update(coupon())
PLATES = {   # name: [(part, x, y, rotation)], centres on a 256 mm bed
 "0_fit_test": [("fit_base", 110, 128, 0), ("fit_gear_14", 160, 118, 0), ("fit_gear_16", 160, 146, 0), ("cap", 85, 155, 0), ("frame_pin", 110, 155, 0)],
 "1_back_plate_dark": [("back_plate", 128, 128, 0)],
 "2_bezel_dark": [("bezel_frame", 128, 128, 0), ("crank_arm", 128, 160, 0)] + [("cap", 98 + 15 * i, 135, 0) for i in range(4)] + [("cap_low", 158, 135, 0)] + [("frame_pin", 95 + 26 * (i % 3), 115 - 12 * (i // 3), 0) for i in range(4)] + [("crank_knob", 128, 185, 0), ("ball_dark", 160, 100, 0)],
 "3_dial_two_color": [("dial", 128, 128, 0)],
 "4_node_ring_two_color": [("node_ring", 128, 128, 0), ("ball_light", 128, 128, 0)],
 "5_gears_large_gold": [("turntable", 62, 62, 0), ("sun_gear", 172, 58, 0), ("arbor_a_lower", 56, 170, 0), ("arbor_b_upper", 152, 152, 0), ("pin_gear", 223, 131, 0), ("arbor_b_lower", 112, 222, 0), ("planet", 145, 222, 0), ("crank_arbor", 184, 222, 0)],
 "6_gears_small_gold": [("moon_tube", 60, 60, 0), ("moon_gear", 130, 60, 0), ("moon_hand", 100, 170, 0), ("ball_shaft", 100, 200, 0), ("arbor_a_upper", 185, 95, 0), ("ball_gear", 180, 60, 0)],
 "7_sun_hand_red": [("sun_hand", 128, 128, 0)],
 "8_plinth_dark": [("plinth", 128, 128, 0)],
}
PAIR = {"dial": "dial_marks", "node_ring": "node_marks"}
def tm(q):
    m = q.to_mesh(); t = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False); t.merge_vertices(); return t
def write(path, items):
    ns, ids, objs, build = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02", {}, [], []
    def mesh(n):
        if n in ids: return ids[n]
        t = T[n]; i = ids[n] = len(ids) + 1
        v = "".join('<vertex x="%.4f" y="%.4f" z="%.4f"/>' % tuple(p) for p in t.vertices)
        f = "".join('<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(p) for p in t.faces)
        objs.append(f'<object id="{i}" name="{n}" type="model"><mesh><vertices>{v}</vertices><triangles>{f}</triangles></mesh></object>'); return i
    for n, x, y, r in items:
        if n in PAIR:
            a, b = mesh(n), mesh(PAIR[n]); i = ids[n + "+"] = len(ids) + 1
            objs.append(f'<object id="{i}" name="{n}_assembly" type="model"><components><component objectid="{a}"/><component objectid="{b}"/></components></object>')
        else: i = mesh(n)
        build.append(f'<item objectid="{i}" transform="1 0 0 0 1 0 0 0 1 {x} {y} 0"/>')
    h = '<?xml version="1.0" encoding="UTF-8"?>\n'; p = "http://schemas.openxmlformats.org/package/2006/"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", h + f'<Types xmlns="{p}content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        z.writestr("_rels/.rels", h + f'<Relationships xmlns="{p}relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", h + f'<model unit="millimeter" xml:lang="en-US" xmlns="{ns}"><metadata name="Title">Eclipse Engine</metadata><resources>{"".join(objs)}</resources><build>{"".join(build)}</build></model>')
T = {n: tm(q) for n, q in o.items()}
bad = [n for n, t in T.items() if not t.is_watertight]
print("not watertight:", bad or "none")
os.makedirs(OUT + "/stl", exist_ok=True)
for n, t in T.items(): t.export(f"{OUT}/stl/{n}.stl")
from itertools import combinations
import shapely
for name, items in PLATES.items():
    H = [(n, shapely.affinity.translate(shapely.MultiPoint(T[n].vertices[:, :2]).convex_hull, x, y)) for n, x, y, r in items]
    for n, h in H:
        b = h.bounds
        if min(b) < 4 or max(b) > 252: print("OFF BED", name, n, np.round(b))
    for (a, p), (b, q) in combinations(H, 2):
        if p.distance(q) < 2 and not {"bezel_frame", "node_ring"} & {a, b}: print("CLOSE", name, a, b, round(p.distance(q), 1))
    write(f"{OUT}/plate_{name}.3mf", items)
from collections import Counter
need, have = Counter(E.placed(E.build(), E.State(9861.5).pose(0)).keys()), Counter(n for it in PLATES.values() for n, *_ in it)
print("caps needed 4, plated", have["cap"] - 1, "| pins needed 4, plated", have["frame_pin"] - 1, "| unplated:", [n for n in o if n not in have and n not in PAIR.values()])
