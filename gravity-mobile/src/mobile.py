"""GRAVITY MOBILE - parts. Model frame: +x is the first seam, z up, z = 0 at zero potential. mm."""
import numpy as np, contourpy
from math import pi, sin, cos, sqrt
from manifold3d import CrossSection as CS, Manifold as Mf, OpType, JoinType
import field as F

T, W, PITCH = 2.4, 2.2, 12.0                    # sheet thickness, bar width, grid pitch
TC = 1.6                                        # cup wall
RIM_W, RIM_D, RIB_T, RIB_D = 3.4, 5.0, 2.4, 8.0
CUP = dict(Sun=47.0, Mercury=8.2, Venus=10.7, Earth=10.7, Mars=9.2, Jupiter=27.5, Saturn=23.0, Uranus=17.0, Neptune=17.5)
NRIB = dict(Sun=28, Mercury=0, Venus=8, Earth=8, Mars=6, Jupiter=16, Saturn=16, Uranus=12, Neptune=12)
LIP, GAP, FIT = 2.4, .2, .15                    # cup lip width, hole clearance, peg clearance
STEP = F.K / 4                                  # own depth between cup rings: a factor of 10^(1/4)
SCREWS = (80.0, 132.0, 184.0, 230.0)            # M3 positions along each seam
LUG_R, LUG_A = 231.5, (45, 135, 225, 315)
PEG = dict(Sun=8.0, Jupiter=5.0, Saturn=5.0, Uranus=4.0, Neptune=4.0)      # the four inner planets use 1.75 mm filament
RING = ((1.2388, 1.5265), (1.5265, 1.9509), (2.0271, 2.2694))              # Saturn C, B, A rings / equatorial radius

circ = lambda r, n=128: CS.circle(r, n)
cyl = lambda r, z0, z1, r2=None, n=64: Mf.cylinder(z1 - z0, r, r if r2 is None else r2, n).translate([0, 0, z0])
ext = lambda cs, z0, z1: cs.extrude(z1 - z0).translate([0, 0, z0])
union = lambda ps: Mf.batch_boolean(list(ps), OpType.Add)
ann = lambda r0, r1, n=128: circ(r1, n) - circ(r0, n)


def poly(p):
    p = np.asarray(p, float); a = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1))
    return CS([p if a > 0 else p[::-1]])


def bar(p, q, w):
    p, q = np.array(p, float), np.array(q, float); t = (q - p) / np.hypot(*(q - p)); n = np.array([-t[1], t[0]]) * w / 2
    return poly([p + n, p - n, q - n, q + n])


def shell(cs, t0, t1, hf=F.height, L=2.0, normal=True):
    """Slab over a 2D pattern, bent onto the surface; thickness along the normal (or vertical)."""
    m = ext(cs, t0, t1).refine_to_length(L)
    def f(v):
        v = np.asarray(v); x, y, z = v.T; h = hf(x, y)
        if not normal: return np.c_[x, y, h + z]
        e = 1e-3; gx, gy = (hf(x + e, y) - hf(x - e, y)) / (2 * e), (hf(x, y + e) - hf(x, y - e)) / (2 * e)
        n = np.sqrt(1 + gx * gx + gy * gy); return np.c_[x - z * gx / n, y - z * gy / n, h + z / n]
    return m.warp_batch(f)


def tilt(n):
    """Slope of everything except the planet's own well. Used only for Mercury, whose shallow well
    sits on the steep side of the Sun's: its cup and ball are tilted together and printed flat."""
    if n != "Mercury": return 0.0, 0.0
    P, e = F.POS[n], .5; bg = lambda x, y: sum(v for k, v in F.terms(x, y).items() if k != n)
    return float(bg(P[0] + e, P[1]) - bg(P[0] - e, P[1])) / (2 * e), float(bg(P[0], P[1] + e) - bg(P[0], P[1] - e)) / (2 * e)


def level(n, q, back=False):
    """Rotate a tilted cup or ball flat about the planet (or back again)."""
    gx, gy = tilt(n)
    if not (gx or gy): return q
    p = [*F.POS[n], float(F.height(*F.POS[n]))]; g = np.hypot(gx, gy); az = np.degrees(np.arctan2(gy, gx)); s = np.degrees(np.arctan(g))
    return q.translate([-v for v in p]).rotate([0, 0, -az]).rotate([0, s if back else -s, 0]).rotate([0, 0, az]).translate(p)


def drop(cs, depth, top=T / 2, L=2.0):
    """Vertical-sided solid from the surface + top down to a depth that varies over the plan."""
    def f(v):
        x, y, z = np.asarray(v).T; return np.c_[x, y, F.height(x, y) + top - (1 - z) * (top + depth(x, y))]
    return ext(cs, 0, 1).refine_to_length(L).warp_batch(f)


def props(q):
    """Snap-off posts that carry the tops of the openings while a panel prints standing on its seam."""
    e, u = np.array([cos(q * pi / 2), sin(q * pi / 2)]), np.array([-sin(q * pi / 2), cos(q * pi / 2)])
    o = []
    for n in F.NAMES[1:]:
        P = F.POS[n]
        if P @ e < 0 or P @ u < 0: continue
        r = CUP[n] - LIP + GAP; m = max(1, int(np.ceil(1.5 * r / 8)))
        own = float(F.terms(P[0] + r, P[1])[n])
        hf = lambda x, y, n=n, own=own: -sum(v if k != n else np.minimum(v, own) for k, v in F.terms(x, y).items())
        for k in range(m):
            x = (k - (m - 1) / 2) * 1.5 * r / m; h = sqrt(r * r - x * x)
            A = lambda t: P + x * e + t * u
            o.append(shell(bar(A(-h - 1.7), A(h + 1.7), 1.8), -T / 2, -.05, hf, 1.5))
            for i in range(6):                            # thickens gradually so that no corner starts in mid-air
                e0 = .3 + .75 * i
                if h - e0 > 1.5: o.append(shell(bar(A(-h + e0), A(h - e0), 2.0), -T / 2, .15 + .2 * i, hf, 1.5))
            if m > 1 and k < m - 1:                       # brace between neighbouring posts
                x2 = x + 1.5 * r / m; o.append(shell(bar(A(-2.5), P + x2 * e + 2.5 * u, 1.6), -T / 2, -.05, hf, 1.5))
    R = CUP["Sun"] - LIP + GAP; hs = float(F.height(CUP["Sun"], 0)); flat = lambda x, y: np.full_like(x, hs)
    xs = [1.3, 9.5, 17.5, 25.5, 32.5]
    for x in xs: o.append(shell(bar(x * e, x * e + (sqrt(R * R - x * x) + .5) * u, 2.0), -T / 2, T / 2 if 0 else -.05, flat, 1.5))
    for x in xs: o.append(shell(bar(x * e, x * e + (sqrt(R * R - x * x) - 2) * u, 2.4), -T / 2, T / 2, flat, 1.5))
    for i, x in enumerate(xs[:-1]):
        for y in (6, 20): o.append(shell(bar(x * e + y * u, xs[i + 1] * e + (y + 8) * u, 1.6), -T / 2, -.05, flat, 1.5))
    o.append(shell(bar(.1 * e + 1.25 * u, (CUP["Sun"] + 1) * e + 1.25 * u, 2.4), -T / 2 - 1.5, T / 2, flat, 1.5))
    return union(o)


def cup_height(n):
    """Exact at the planet and from the cup edge outwards; the floor under the ball is levelled."""
    P, a, c = F.POS[n], F.a[n], CUP[n] - LIP
    gx, gy = tilt(n)
    def f(x, y):
        dx, dy = x - P[0], y - P[1]; d = np.hypot(dx, dy)
        t = np.clip((d - a) / max(c - a, .5), 0, 1); w = t * t * (3 - 2 * t)
        own = F.terms(x, y)[n]
        bg = lambda X, Y: sum(v for k, v in F.terms(X, Y).items() if k != n)
        return -(own + (1 - w) * (bg(P[0], P[1]) + gx * dx + gy * dy) + w * bg(x, y))
    return f


# ================================================================ sheet panels
def grid2d():
    b, L = [], 2 * F.R_OUT
    for k in range(-40, 41):
        o = k * PITCH
        b.append(CS.square([L, W], True).translate([0, o]))
    c = CS.batch_boolean(b, OpType.Add)
    return c.rotate(45) + c.rotate(-45)


def holes(grow):
    return CS.batch_boolean([circ(CUP[n] + grow).translate(F.POS[n].tolist()) for n in F.NAMES], OpType.Add)


def key2d(n, extra=0.0):
    """Tab that fixes the rotation of a cup; it points away from the Sun (Sun cup: model +x+y)."""
    P = F.POS[n]; ang = np.degrees(np.arctan2(P[1], P[0])) if n != "Sun" else 20.0
    return CS.square([3, 3 + 2 * extra], True).translate([CUP[n] - .3 + extra, 0]).rotate(ang).translate(P.tolist())


def stubs(q):
    """Short bars from the lowest point of each collar to the next grid line below, so it never starts in mid-air."""
    e, u = np.array([cos(q * pi / 2), sin(q * pi / 2)]), np.array([-sin(q * pi / 2), cos(q * pi / 2)]); c = CS()
    for n in F.NAMES[1:]:
        P = F.POS[n]
        if P @ e < 0 or P @ u < 0: continue
        for dx in (0,):
            p = P + dx * e - (CUP[n] + 1.4) * u; X, Y = p @ e, p @ u
            t = sqrt(2) * min(((X + Y) / sqrt(2)) % PITCH, PITCH - ((X - Y) / sqrt(2)) % PITCH)
            c += bar(p, p - (min(t, Y) + .5) * u, W)
    return c


def panels(posts=False):
    disc = circ(F.R_OUT, 720)
    walls = holes(2.2) - holes(GAP)
    full = ((grid2d() ^ circ(F.R_OUT - 1, 720)) + walls + ann(F.R_OUT - RIM_W, F.R_OUT, 720)) - holes(GAP)
    ledge = holes(1.0) - holes(-LIP + GAP)
    keys = CS.batch_boolean([key2d(n, .2) for n in F.NAMES], OpType.Add)
    out = []
    for q in range(4):
        r90 = lambda c: c.rotate(90 * q)
        quad = r90(CS.square([260, 260]).translate([.05, .05]))
        fq = (full ^ quad) + ((stubs(q) ^ quad) - holes(GAP))
        s = shell(fq - keys, -T / 2, T / 2) + shell(fq, -T / 2, -.05) + shell(ledge ^ quad, -T / 2, -.05)
        rim = drop(ann(F.R_OUT - RIM_W, F.R_OUT, 720) ^ quad, lambda x, y: np.clip(1.2 + np.hypot(x, y) - F.R_OUT + RIM_W, 1.2, RIM_D), L=1.5)
        rib2 = (CS.square([260, RIB_T]).translate([0, .05]) + CS.square([RIB_T, 260]).translate([.05, 0])).rotate(90 * q) ^ disc
        rib2 = rib2 - circ(CUP["Sun"] + GAP)
        rib = drop(rib2 ^ quad, lambda x, y: np.clip(1.2 + np.hypot(x, y) - CUP["Sun"] - .4, 1.2, RIB_D), T * .45)
        a = LUG_A[q]; lp = [LUG_R * cos(a * pi / 180), LUG_R * sin(a * pi / 180)]
        lug = drop(circ(6, 48).translate(lp) ^ circ(F.R_OUT, 720), lambda x, y: np.clip(1.2 + (6.2 - np.hypot(x - lp[0], y - lp[1])), 1.2, RIM_D), L=1)
        p = union([s, rim, rib, lug])
        cut = [cyl(1.9, -40, 20, n=32).translate([*lp, 0])]
        for r in SCREWS:
            for e in (0, 1):
                an = 90 * (q + e); x, y = r * cos(an * pi / 180), r * sin(an * pi / 180)
                z = float(F.height(x, y)) - 4.6
                cut.append(Mf.cylinder(12, 1.7, 1.7, 32, True).rotate([90, 0, an]).translate([x, y, z]))
        p = p - union(cut)
        # Cups enter vertically, but walls built along the sheet normal lean inward: cut the recess straight up.
        p = p - drop(((holes(GAP) + keys) ^ quad.offset(2)), lambda x, y: np.zeros(np.shape(x)), 9, L=1.5)
        p = p - union(cyl(CUP[n] - LIP + .85, -90, 20, n=128).translate([*F.POS[n], 0]) for n in F.NAMES)      # ledge edge, same reason
        out.append(p + props(q) if posts else p)
    return out


# ================================================================ cups
def ring_radii(n):
    """Distances where the planet's own depth has fallen by whole ring steps, with radial ring widths."""
    a, c = F.a[n], CUP[n] - LIP; P = F.POS[n]
    d = np.linspace(a, c, 4000); own = F.terms(P[0] + d, np.full_like(d, P[1]))[n]
    s = np.r_[0, np.cumsum(np.hypot(np.diff(d), np.diff(own)))]
    o = []
    for k in range(1, 12):
        z = own[0] - k * STEP
        if z <= own[-1] + .6: break
        i = np.argmin(abs(own - z))
        if s[-1] - s[i] < 3.2 or s[i] < 2: continue
        o.append(tuple(np.interp([s[i] - .8, s[i] + .8], s, d)))
    return o


def no_islands(q, dz=.2):
    """Trim lip edges that would start printing in mid-air. The lip only bears on the ledge, so this is harmless."""
    b = q.bounding_box(); prev = q.slice(b[2] + dz / 2); cut = []
    for i in range(1, int((b[5] - b[2]) / dz)):
        z = b[2] + (i + .5) * dz; keep = CS()
        for c in q.slice(z).decompose():
            if (c ^ prev.offset(.05, JoinType.Round, 2, 12)).area() < .02: cut.append(ext(c.offset(.05, JoinType.Round, 2, 12), z - dz * .55, z + dz * .55))
            else: keep = keep + c
        prev = keep
    q = q - union(cut) if cut else q
    return max(q.decompose(), key=lambda m: m.volume())


def cup(n):
    P, a, c = F.POS[n], F.a[n], CUP[n]; hf = cup_height(n)
    at = lambda cs: cs.translate(P.tolist())
    hole = PEG.get(n, 1.75) / 2 + FIT
    pat = circ(a + .5) + ann(c - LIP - 2.0, c - LIP)
    if NRIB[n] == 0 or n == "Mars": pat = circ(c - LIP)
    else:
        for r0, r1 in ring_radii(n): pat += ann(r0, r1)
        w = 2.0 if a > 7 else 1.4
        for k in range(NRIB[n]): pat += bar([a * .8, 0], [c - LIP - .5, 0], w).rotate(360 * k / NRIB[n])
    L = .45 if a < 6 else .8
    body = shell(at(pat - circ(hole, 48)), -TC / 2, TC / 2, hf, L)
    lip = shell(at(ann(c - LIP - 1.2, c)) + (key2d(n) - at(circ(c - 1))), .05, T / 2, hf, L)
    z = float(F.height(*P))
    q = level(n, body + lip).trim_by_plane([0, 0, 1], z - TC / 2 + .02)
    return level(n, no_islands(max(q.decompose(), key=lambda m: m.volume())), True)


# ================================================================ bodies
def ortho(fn, a, res=.08, level=.5):
    """2D region (seen from the pole) where fn(lat, lon) > level on a hemisphere of radius a."""
    g = np.arange(-a - res * 2, a + res * 3, res); X, Y = np.meshgrid(g, g); r = np.hypot(X, Y)
    q = np.minimum(r, a * .9999); lat = np.degrees(np.arccos(q / a)); lon = np.degrees(np.arctan2(Y, X))
    V = np.asarray(fn(lat, lon), float); c = CS()
    ls = [l[:-1] for l in contourpy.contour_generator(g, g, np.pad(V[1:-1, 1:-1], 1)).lines(level) if len(l) > 6]
    return CS.even_odd(ls).simplify(.03) if ls else c


def land(sign):
    from global_land_mask import globe
    def f(lat, lon):
        lon = (sign * lon + 540) % 360 - 180; v = np.zeros(lat.shape)
        for dy in (-2.5, 0, 2.5):
            for dx in (-2.5, 0, 2.5):
                v += globe.is_land(np.clip(sign * (lat + dy), -89.9, 89.9), (lon + dx / np.maximum(np.cos(np.radians(lat)), .2) + 540) % 360 - 180)
        return v / 9
    return f


def half(n, north):
    """Colour -> solid for one hemisphere, flat face at z = 0, pole up (printing position)."""
    a = F.a[n] - .1; cut = TC / 2 if n != "Saturn" or north else TC / 2
    dome = Mf.sphere(a, 160 if a > 9 else 96).trim_by_plane([0, 0, 1], cut).translate([0, 0, -cut])
    d = PEG.get(n, 1.75); dep = min(a * .62, 10.0)
    dome = dome - cyl(d / 2 + FIT, -1, dep, n=48)
    z = lambda lat: a * sin(np.radians(lat)) - cut
    band = lambda la0, la1: cyl(a + 5, z(la0) if la0 > 0 else -1, z(la1) if la1 < 90 else a + 1)
    skin = Mf.sphere(a + 2, 96).translate([0, 0, -cut]) - Mf.sphere(a - 1.1, 96).translate([0, 0, -cut])
    prism = lambda cs: ext(cs, -1, a + 2) ^ skin
    o = {}
    def paint(color, vol):
        nonlocal dome
        o[color] = (o[color] + (dome ^ vol)) if color in o else dome ^ vol; dome = dome - vol
    if n == "Jupiter":                       # belts (orange) and zones, planetographic latitudes rounded
        if not north:
            spot = lambda la, lo: ((la - 22) / 8.5) ** 2 + (lo * cos(.38) / 13) ** 2 < 1
            halo = lambda la, lo: ((la - 22) / 12) ** 2 + (lo * cos(.38) / 18) ** 2 < 1
            s, h = ortho(spot, a), ortho(halo, a)
            paint("white", prism(h - s)); paint("orange", prism(s))
        for b0, b1 in (((7, 18), (24, 31), (40, 46), (60, 90)) if north else ((7, 20), (27, 33), (42, 48), (62, 90))): paint("orange", band(b0, b1))
        paint("white", band(0, 7))
        main = "beige"
    elif n == "Saturn":
        for b0, b1 in ((12, 22), (38, 50), (72, 90)): paint("yellow", band(b0, b1))
        main = "beige"
    elif n == "Earth":
        paint("white", band(72 if north else 68, 90)); paint("green", prism(ortho(land(1 if north else -1), a))); main = "blue"
    elif n == "Mars":
        paint("white", band(70 if north else 76, 90)); main = "orange"
    elif n == "Venus":
        paint("yellow", band(20, 38)); paint("yellow", band(58, 90)); main = "beige"
    elif n == "Uranus":
        if north: paint("white", band(58, 90))
        main = "cyan"
    elif n == "Neptune":
        if not north:
            paint("cyan", prism(ortho(lambda la, lo: ((la - 24) / 8) ** 2 + (lo / 14) ** 2 < 1, a)))
        paint("cyan", band(44, 52)); main = "blue"
    else: main = dict(Sun="yellow", Mercury="gray")[n]
    o[main] = dome
    return {k: v for k, v in o.items() if not v.is_empty() and v.volume() > .02}


def saturn_ring():
    a = F.a["Saturn"]; t = 1.2
    hub = circ(a - .1) - circ(PEG["Saturn"] / 2 + FIT)
    arms = CS.batch_boolean([bar([a - 1, 0], [RING[2][1] * a - .5, 0], 1.6).rotate(45 + 90 * k) for k in range(4)], OpType.Add)
    c, b, A = [ann(r0 * a, r1 * a, 192) for r0, r1 in RING]
    light = b + A
    return {"white": ext(light, 0, t), "beige": ext((hub + arms + c) - light, 0, t)}


def peg(n):
    a = F.a[n] - .1; d = min(a * .62, 10.0); L = 2 * d + TC + (1.2 if n == "Saturn" else 0) - .8
    r = PEG[n] / 2; return cyl(r - .4, 0, .4, r) + cyl(r, .4, L - .4) + cyl(r, L - .4, L, r - .4)


# ================================================================ suspension
def slider():
    """Cord runner: three holes in line, friction-locks the cord loop."""
    b = CS.hull(circ(3.6, 48).translate([-11, 0]) + circ(3.6, 48).translate([11, 0]))
    for x in (-10, 0, 10): b = b - circ(1.35, 32).translate([x, 0])
    return ext(b, 0, 3)


def canopy():
    """Decorative ceiling cup. The cords pass through it and carry no load on it."""
    o = cyl(34, 0, 26, 24, 128) + cyl(34, -1.2, 0, n=128); i = cyl(32.2, -2, 24.4, 22.2, 128)
    s = o - i - cyl(5, 20, 30)
    return s.translate([0, 0, 1.2])


def build():
    P = {f"panel_{q + 1}": p for q, p in enumerate(panels())}
    P |= {f"cup_{n}": cup(n) for n in F.NAMES}
    return P


if __name__ == "__main__":
    import time; t = time.time(); P = build()
    for n, p in P.items():
        b = p.bounding_box(); print(f"{n:14s} pieces {len(p.decompose())} vol {p.volume()/1000:6.2f} cm3  size {b[3]-b[0]:.1f} x {b[4]-b[1]:.1f} x {b[5]-b[2]:.1f} z {b[2]:.1f}..{b[5]:.1f} tris {p.num_tri()}")
    for n in F.NAMES:
        for nn in (True, False): print(n, "N" if nn else "S", {k: round(v.volume() / 1000, 2) for k, v in half(n, nn).items()}, end="; ")
        print()
    print("rings", {n: len(ring_radii(n)) for n in F.NAMES}, round(time.time() - t, 1), "s")
