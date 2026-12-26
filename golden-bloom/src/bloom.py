"""GOLDEN BLOOM - parametric source. Units: mm, degrees. Run: python3 bloom.py
Needs: numpy scipy trimesh manifold3d lxml networkx

Rotor : 45-degree-friendly flower whose petal n sits at n * 137.508 deg.
Stand : weighted base with a needle post. The rotor hangs on the post tip,
        with its centre of mass BELOW the pivot, so it rights itself.
"""
import json, os
import numpy as np, trimesh
from manifold3d import CrossSection, Manifold, Mesh, OpType

GA = 180 * (3 - 5 ** .5)                 # golden angle, 137.5078 deg
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "print")
RHO = 1.24e-3                            # g/mm3, nominal PLA

# ---- rotor body ------------------------------------------------------------
RIM_R, TOP_Z = 45.0, 38.0                # dome radius, dome height
CAV_R, CAV_APEX = 38.0, 36.0             # cavity mouth radius, cone apex height
CAP_R = 3.0                              # spherical cup radius at the cone apex
# ---- petals ----------------------------------------------------------------
R_IN, S_IN, S_OUT = 10.6, 4.1, 8.9      # first petal radius, petal pitch in/out
WAVE = 34                                # petals per travelling wave
# ---- stand -----------------------------------------------------------------
TIP_R, BASE_R, BASE_H, HOVER = 1.5, 63.0, 9.0, 9.0


def revolve(pts, seg=180):
    return Manifold.revolve(CrossSection([np.asarray(pts, float)]), seg)


def dome_profile(k=400):
    """(r, z) outer dome curve, rim to apex. Superellipse above a short wall."""
    t = np.linspace(0, np.pi / 2, k)
    z0 = 4.0
    return np.c_[RIM_R * np.cos(t) ** .86, z0 + (TOP_Z - z0) * np.sin(t) ** .95]


def cup_z():
    """Height of the cup ceiling, where the post tip bears."""
    return CAV_APEX - CAP_R * 2 ** .5 + CAP_R


def cavity():
    # 45-degree cone closing into a tangent spherical cap
    a = np.linspace(np.pi / 4, 0, 14)
    zc = CAV_APEX - CAP_R * 2 ** .5
    cap = np.c_[CAP_R * np.sin(a), zc + CAP_R * np.cos(a)]
    z_m = CAV_APEX - CAV_R
    pts = [[0, -1], [CAV_R, -1]]
    if z_m > -1:
        pts.append([CAV_R, z_m])
    else:
        pts[1] = [CAV_APEX + 1, -1]
    return revolve(pts + cap[:-1].tolist() + [[0, cap[-1, 1]]], 180)


def petal_sites():
    """March down the dome; advance one petal per equal share of area."""
    p = dome_profile()[::-1]
    p = np.r_[p, np.c_[np.full(40, RIM_R), np.linspace(3.9, -3.2, 40)]]
    arc = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    r, z = p.T
    size = S_IN + (S_OUT - S_IN) * np.clip((r - R_IN) / (RIM_R - R_IN), 0, 1)
    dens = np.where(r >= R_IN, 2 * np.pi * r / size ** 2, 0)
    cnt = np.r_[0, np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(arc))]
    n = np.arange(int(cnt[-1]))
    s = np.interp(n + 1e-6, cnt, arc)
    return n, np.interp(s, arc, r), np.interp(s, arc, z), np.interp(s, arc, size)


def petal(n, r, z, s, rings=22, m=9):
    """One keeled, cupped leaf. Openness rides a wave of period WAVE."""
    openness = .5 + .5 * np.sin(2 * np.pi * n / WAVE)
    f = (r - R_IN) / (RIM_R - R_IN)
    e0 = np.radians(80 - 12 * f - (22 - 4 * f) * openness)   # start elevation
    e1 = np.radians(90 - 2 * f - 30 * openness)              # tip elevation
    L = s * (1.75 + 1.0 * openness)
    t = np.linspace(0, 1, rings)
    e = e0 + (e1 - e0) * t
    step = L / (rings - 1)
    x = r - 2.4 * np.cos(e0) + np.r_[0, np.cumsum(np.cos((e[1:] + e[:-1]) / 2))] * step
    h = z - 2.4 * np.sin(e0) + np.r_[0, np.cumsum(np.sin((e[1:] + e[:-1]) / 2))] * step
    half = .5 * s * 1.18 * (.66 + 1.05 * t) * (1 - t ** 2.1) ** .82 + .45
    th = 1.9 - .8 * t                                        # wall thickness
    u = np.linspace(-1, 1, m)
    V = []
    for i in range(rings):
        T = np.array([np.cos(e[i]), 0, np.sin(e[i])])
        N = np.array([-np.sin(e[i]), 0, np.cos(e[i])])       # toward the axis
        c = np.array([x[i], 0, h[i]])
        cup = .30 * half[i] * u ** 2
        edge = np.sqrt(np.clip(1 - .72 * u ** 2, 0, 1))
        keel = .35 * (1 - np.abs(u)) * (1 - t[i])
        inner = cup + .5 * th[i] * edge
        outer = cup - .5 * th[i] * edge - keel
        Y = half[i] * u
        top = c + np.outer(inner, N) + np.outer(Y, [0, 1, 0])
        bot = c + np.outer(outer, N) + np.outer(Y, [0, 1, 0])
        V.append(np.r_[top, bot[::-1]])
    k = 2 * m
    V = np.concatenate(V)
    F = []
    for i in range(rings - 1):
        a, b = i * k, (i + 1) * k
        for j in range(k):
            q = (j + 1) % k
            F += [[a + j, b + j, b + q], [a + j, b + q, a + q]]
    for j in range(1, k - 1):
        F.append([0, j, j + 1])
        o = (rings - 1) * k
        F.append([o, o + j + 1, o + j])
    F = np.array(F)
    if trimesh.Trimesh(V, F, process=False).volume < 0:
        F = F[:, ::-1]
    M = Manifold(Mesh(V.astype(np.float32), F.astype(np.uint32)))
    assert M.status().name == "NoError", M.status()
    return M.rotate([0, 0, n * GA])


def finial():
    """Finger knob, a twisted seed pod. 21 flutes: a Fibonacci number, so at one
    golden-angle step per frame the flutes land almost exactly on each other."""
    z0, H, k, rows = TOP_Z - 4, 31.0, 252, 110
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    h = np.linspace(0, H, rows)
    r = np.interp(h, [0, 3, 6, 10, 15, 20, 24, 27.5, 30, 31], [9.4, 9.2, 6.9, 5.7, 6.2, 6.9, 6.1, 4.0, 1.7, .5])
    r = np.convolve(np.pad(r, 6, mode="edge"), np.ones(13) / 13, "valid")
    deep = .5 * np.clip((h - 5) / 4, 0, 1) * np.clip((H - h) / 9, 0, 1)
    V = []
    for hi, ri, di in zip(h, r, deep):
        q = ri + di * np.cos(21 * (a - np.radians(2.6) * hi))
        V.append(np.c_[q * np.cos(a), q * np.sin(a), np.full(k, z0 + hi)])
    V = np.r_[np.concatenate(V), [[0, 0, z0], [0, 0, z0 + H]]]
    F = []
    for i in range(rows - 1):
        for j in range(k):
            A, B, C, D = i * k + j, i * k + (j + 1) % k, (i + 1) * k + j, (i + 1) * k + (j + 1) % k
            F += [[A, B, D], [A, D, C]]
    n0, n1, o = rows * k, rows * k + 1, (rows - 1) * k
    for j in range(k):
        q = (j + 1) % k
        F += [[n0, q, j], [n1, o + j, o + q]]
    M = Manifold(Mesh(V.astype(np.float32), np.array(F, np.uint32)))
    assert M.status().name == "NoError" and M.volume() > 0
    return M


def build_rotor(rings=22, m=9):
    prof = dome_profile()
    body = revolve([[0, 0], [RIM_R - 1.2, 0], [RIM_R, 1.2]] + prof[::6].tolist() + [[0, TOP_Z]], 240)
    sites = petal_sites()
    parts = [body, finial()] + [petal(*q, rings, m) for q in zip(*sites)]
    M = Manifold.batch_boolean(parts, OpType.Add)
    M = M.trim_by_plane([0, 0, 1], 0) - cavity()
    assert len(M.decompose()) == 1, "a petal is not attached to the body"
    return M, len(sites[0])


def to_tm(M):
    m = M.to_mesh()
    return trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False)


def dynamics(M, pivot):
    t = to_tm(M)
    t.density = RHO
    I = t.moment_inertia + 0             # about COM, g mm2
    m, c = t.mass, t.center_mass
    d = c - [0, 0, pivot]
    Ip = I + m * (d @ d * np.eye(3) - np.outer(d, d))
    return dict(mass=m, com=c, Ip=Ip, drop=pivot - c[2])


def tilt_deg(D, rpm):
    """Steady lean of the rotor at a given speed (small-angle, pivot-fixed)."""
    w2 = (rpm * 2 * np.pi / 60) ** 2
    Ip, m, g = D["Ip"], D["mass"], 9810.
    k = m * g * D["drop"] + (Ip[2, 2] - (Ip[0, 0] + Ip[1, 1]) / 2) * w2
    f = m * g * D["com"][:2] + Ip[:2, 2] * w2
    return np.degrees(np.hypot(*f) / k)


def base_top(r):
    """Trumpet-shaped upper surface of the stand."""
    return 5.0 + 2.6 * (r / BASE_R) ** 4 + 17 * np.exp(-(r - 5) / 6.5)


def build_stand():
    tip = BASE_H + HOVER + cup_z()       # tip height above the table
    a = np.linspace(np.radians(80), 0, 10)
    cap = np.c_[TIP_R * np.sin(a), tip - TIP_R + TIP_R * np.cos(a)]
    rr = np.linspace(BASE_R - 1.0, 5.6, 90)
    prof = [[0, 0], [BASE_R - 6, 0], [BASE_R - 1, 5.0], [BASE_R, 6.6]]
    prof += np.c_[rr, base_top(rr)].tolist() + [[4.4, 30], [2.5, tip - 9]]
    S = revolve(prof + cap[:-1].tolist() + [[0, tip]], 180)
    cuts = []                            # seed-head dimples, same golden angle
    for n in range(400):
        r = 15 * np.exp(n / 175)
        if r > BASE_R - 9:
            break
        q = .098 * r
        cuts.append(Manifold.sphere(1.5 * q, 28).translate([r, 0, base_top(r) + 1.02 * q]).rotate([0, 0, n * GA]))
    return S - Manifold.batch_boolean(cuts, OpType.Add), tip


def write_3mf(rot, st):
    """Both parts, upright and spaced on one 256 x 256 mm plate."""
    import zipfile
    objs, items = [], []
    for i, (name, t, x, y) in enumerate((("Bloom", rot, 72, 72), ("Stand", st, 180, 180)), 1):
        v = "".join('<vertex x="%.4f" y="%.4f" z="%.4f"/>' % tuple(p) for p in t.vertices)
        f = "".join('<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(p) for p in t.faces)
        objs.append(f'<object id="{i}" name="{name}" type="model"><mesh><vertices>{v}</vertices><triangles>{f}</triangles></mesh></object>')
        items.append(f'<item objectid="{i}" transform="1 0 0 0 1 0 0 0 1 {x} {y} 0"/>')
    head = '<?xml version="1.0" encoding="UTF-8"?>\n'
    pkg = "http://schemas.openxmlformats.org/package/2006/"
    model = "http://schemas.microsoft.com/3dmanufacturing/"
    with zipfile.ZipFile(f"{OUT}/golden-bloom_plate.3mf", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", head + f'<Types xmlns="{pkg}content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        z.writestr("_rels/.rels", head + f'<Relationships xmlns="{pkg}relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="{model}2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", head + f'<model unit="millimeter" xml:lang="en-US" xmlns="{model}core/2015/02"><metadata name="Title">Golden Bloom</metadata><resources>{"".join(objs)}</resources><build>{"".join(items)}</build></model>')


def main():
    os.makedirs(OUT, exist_ok=True)
    piv = cup_z() - TIP_R                # the round tip swivels about its centre
    M, N = build_rotor()
    D = dynamics(M, piv)
    S, tip = build_stand()
    rot, st = to_tm(M), to_tm(S)
    for name, x in (("rotor", rot), ("stand", st)):
        x.merge_vertices()
        print(name, "watertight", x.is_watertight, "bodies", x.body_count, "tris", len(x.faces),
              "size", np.round(x.extents, 1), "g", round(x.volume * RHO, 1))
        x.export(f"{OUT}/golden-bloom_{name}.stl")
    write_3mf(rot, st)
    Ip = D["Ip"]
    rep = dict(petals=N, golden_angle=GA, pivot_z=piv, tip_height=tip, hover=HOVER,
               base_h=BASE_H, mass_g=D["mass"], com=D["com"].tolist(), com_below_pivot=D["drop"],
               spin_to_tilt_inertia=Ip[2, 2] / ((Ip[0, 0] + Ip[1, 1]) / 2), Izz_gmm2=Ip[2, 2],
               lean_deg={r: tilt_deg(D, r) for r in (100, 263, 425, 688)})
    print(json.dumps(rep, indent=1, default=float))
    return rot, st, rep


if __name__ == "__main__":
    main()
