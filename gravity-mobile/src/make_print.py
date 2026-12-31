"""Plated 3MF files (one object per plate, one part per colour) and STLs."""
import os, zipfile, numpy as np, field as F, mobile as M, view as V
from check_print import stand
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "print"); os.makedirs(OUT + "/stl", exist_ok=True)
HEX = dict(black="#1E2328", gray="#A9B1B7", yellow="#F7B51C", orange="#D9652B", beige="#E3C79A", white="#F5F5F2", blue="#2458B8", green="#3C9A4A", cyan="#7FD0DC")
def put(q, x, y, r=0):
    q = q.rotate([0, 0, r]); b = q.bounding_box(); return q.translate([x - (b[0] + b[3]) / 2, y - (b[1] + b[4]) / 2, -b[2]])
def group(d, x, y):                                 # dict of colours moved together
    b = np.array([q.bounding_box() for q in d.values()]); lo, hi = b[:, :3].min(0), b[:, 3:].max(0)
    return {k: q.translate([x - (lo[0] + hi[0]) / 2, y - (lo[1] + hi[1]) / 2, -lo[2]]) for k, q in d.items()}
def merge(items):
    o = {}
    for d in items:
        for k, q in d.items(): o.setdefault(k, []).append(q)
    return {k: M.union(v) for k, v in o.items()}
def plates():
    P = {}
    for i, p in enumerate(M.panels(True)): P[f"{i+1}_panel_{'ABCD'[i]}_black"] = {"black": put(stand(p, i), 128, 128)}
    c = {n: M.level(n, M.cup(n)) for n in F.NAMES}; at = dict(Sun=(62, 62), Jupiter=(150, 45), Saturn=(210, 40), Uranus=(136, 100), Neptune=(180, 95), Venus=(220, 90), Earth=(25, 130), Mars=(55, 130), Mercury=(82, 130))
    g = [{"gray": put(c[n], *at[n])} for n in F.NAMES] + [{"gray": put(M.half("Mercury", k)["gray"], 105 + 14 * i, 132)} for i, k in enumerate((True, False))]
    g += [{"gray": put(M.canopy().rotate([180, 0, 0]), 60, 195)}] + [{"gray": put(M.slider(), 130 + 34 * (i % 2), 165 + 14 * (i // 2))} for i in range(4)]
    P["5_wells_gray"] = merge(g)
    P["6_sun_yellow"] = merge([group(M.half("Sun", True), 95, 128), group(M.half("Sun", False), 155, 128), {"yellow": put(M.peg("Sun"), 125, 165)}])
    h = lambda n, k, x, y: group(M.half(n, k), x, y); pg = lambda n, col, x, y: {col: put(M.peg(n), x, y)}
    P["7_planets_warm"] = merge([h("Jupiter", 1, 95, 110), h("Jupiter", 0, 125, 110), h("Saturn", 1, 155, 110), h("Saturn", 0, 183, 110), group(M.saturn_ring(), 105, 155),
                                 h("Venus", 1, 140, 135), h("Venus", 0, 156, 135), h("Mars", 1, 140, 152), h("Mars", 0, 156, 152), pg("Jupiter", "beige", 172, 138), pg("Saturn", "beige", 184, 138)])
    P["8_planets_cool"] = merge([h("Uranus", 1, 100, 115), h("Uranus", 0, 124, 115), h("Neptune", 1, 148, 115), h("Neptune", 0, 172, 115), h("Earth", 1, 112, 135), h("Earth", 0, 130, 135),
                                 pg("Uranus", "cyan", 148, 135), pg("Neptune", "blue", 160, 135)])
    return P
def write(path, d):
    h = '<?xml version="1.0" encoding="UTF-8"?>\n'; p = "http://schemas.openxmlformats.org/package/2006/"; mats = "".join(f'<base name="{k}" displaycolor="{HEX[k]}FF"/>' for k in d); ob, co = [], []
    for i, (k, q) in enumerate(d.items()):
        t = V.tm(q, .004); assert t.is_watertight, (path, k)
        ob.append(f'<object id="{i+2}" name="{k}" type="model" pid="1" pindex="{i}"><mesh><vertices>' + "".join('<vertex x="%.4f" y="%.4f" z="%.4f"/>' % tuple(v) for v in t.vertices) + "</vertices><triangles>" + "".join('<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(f) for f in t.faces) + "</triangles></mesh></object>"); co.append(f'<component objectid="{i+2}"/>')
    one = len(d) == 1; top = 2 if one else len(d) + 2
    cfg = "".join(f'<part id="{i+2}" subtype="normal_part"><metadata key="name" value="{k}"/><metadata key="extruder" value="{i+1}"/></part>' for i, k in enumerate(d))
    if not one: ob.append(f'<object id="{top}" name="{os.path.basename(path)[:-4]}" type="model"><components>{"".join(co)}</components></object>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", h + f'<Types xmlns="{p}content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        z.writestr("_rels/.rels", h + f'<Relationships xmlns="{p}relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        if not one: z.writestr("Metadata/model_settings.config", h + f'<config><object id="{top}"><metadata key="name" value="planets"/><metadata key="extruder" value="1"/>{cfg}</object></config>')
        z.writestr("3D/3dmodel.model", h + f'<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><metadata name="Title">Gravity Mobile</metadata><resources><basematerials id="1">{mats}</basematerials>{"".join(ob)}</resources><build><item objectid="{top}"/></build></model>')
if __name__ == "__main__":
    for n, d in plates().items():
        b = np.array([q.bounding_box() for q in d.values()]); lo, hi = b[:, :3].min(0), b[:, 3:].max(0)
        write(f"{OUT}/plate_{n}.3mf", d)
        for k, q in d.items(): V.tm(q, .004).export(f"{OUT}/stl/plate_{n}" + ("" if len(d) == 1 else "_" + k) + ".stl")
        sw = 0; last = None                         # colour changes, best ordering
        if len(d) > 1:
            z = .06
            while z < hi[2]:
                c = [k for k, q in d.items() if not q.slice(z).is_empty()]
                if last in c: c.remove(last); c.insert(0, last)
                sw += len(c) - (1 if last is None or c[0] == last else 0); last = c[-1]; z += .12
        print(n, list(d), "bed", lo.round(1), hi.round(1), "OK" if lo[0] > 3 and lo[1] > 3 and hi[0] < 253 and hi[1] < 253 and hi[2] < 250 else "OFF BED", "colour changes", sw, flush=True)
