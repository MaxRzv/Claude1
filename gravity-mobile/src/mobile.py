"""GRAVITY MOBILE - parts. Model frame: +x is the first seam, z up, z = 0 infinitely far from all bodies. mm.
The TOP face of the mesh is the Newtonian surface of field.py; the thickness lies below it."""
import numpy as np, contourpy
from math import pi, sin, cos, sqrt
from manifold3d import CrossSection as CS, Manifold as Mf, OpType, JoinType
import field as F

T, W, PITCH, WF = 2.2, 1.8, 9.0, 1.3            # sheet thickness, bar width, grid pitch, bar width of the half-pitch grid
TD, COL = 1.6, 1.5                              # floor under a ball, solid collar around it
RIM_W, RIM_D, RIB_T, RIB_D = 3.2, 5.0, 2.2, 7.5
SUN = 44.0                                      # outer radius of the separate Sun funnel
LIP, GAP, FIT = 2.4, .2, .15
SCREWS = (80.0, 132.0, 184.0, 230.0)
LUG_R, LUG_A = 231.5, (45, 135, 225, 315)
PEG = dict(Sun=8.0, Jupiter=5.0, Saturn=5.0, Uranus=4.0, Neptune=4.0)      # the four inner planets use 1.75 mm filament
RING = ((1.2388, 1.5265), (1.5265, 1.9509), (2.0271, 2.2694))              # Saturn C, B, A rings / equatorial radius
PLANETS = F.NAMES[1:]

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


def shell(cs, t0, t1, hf=F.height, L=1.6, normal=True):
    """Slab over a 2D pattern, bent onto the surface; thickness along the normal (or vertical)."""
    m = ext(cs, t0, t1).refine_to_length(L)
    def f(v):
        v = np.asarray(v); x, y, z = v.T; h = hf(x, y)
        if not normal: return np.c_[x, y, h + z]
        e = 1e-3; gx, gy = (hf(x + e, y) - hf(x - e, y)) / (2 * e), (hf(x, y + e) - hf(x, y - e)) / (2 * e)
        n = np.sqrt(1 + gx * gx + gy * gy); return np.c_[x - z * gx / n, y - z * gy / n, h + z / n]
    return m.warp_batch(f)


def newton(x, y):
    """The same surface, but smooth just inside each ball edge, so that slopes at the edge are exact."""
    return -sum(F.K * F.MU[n] / np.maximum(np.hypot(x - F.POS[n][0], y - F.POS[n][1]), F.a[n] - 2.4) for n in F.NAMES)


def drop(cs, depth, top=0.0, L=2.0):
    """Vertical-sided solid from the surface + top down to a depth that varies over the plan."""
    def f(v):
        x, y, z = np.asarray(v).T; return np.c_[x, y, newton(x, y) + top - (1 - z) * (top + depth(x, y))]
    return ext(cs, 0, 1).refine_to_length(L).warp_batch(f)


# ================================================================ planet seats
def tilt(n):
    """Slope of the field of the eight other bodies at a body: its floor and ball follow that slope."""
    P = F.POS[n]; g = np.zeros(2)
    if n == "Sun": return g                       # 3 degrees at most; kept level so that the funnel prints flat
    for k in F.NAMES:
        if k != n: d = P - F.POS[k]; g += F.K * F.MU[k] * d / np.hypot(*d) ** 3
    return g


def seat(n, q, back=False):
    """Move a solid from the body's own frame (floor top at z = 0) onto the sheet, or back."""
    g = tilt(n); m = float(np.hypot(*g)); az = np.degrees(np.arctan2(g[1], g[0])); s = np.degrees(np.arctan(m)); p = [*F.POS[n], float(F.height(*F.POS[n]))]
    if back: return q.translate([-v for v in p]).rotate([0, 0, -az]).rotate([0, s, 0]).rotate([0, 0, az])
    return q.rotate([0, 0, -az]).rotate([0, -s, 0]).rotate([0, 0, az]).translate(p)


hole_r = lambda n: PEG.get(n, 1.75) / 2 + FIT
floor = lambda n: cyl(F.a[n] + .5, -TD, 0, n=96) - cyl(hole_r(n), -9, 9, n=48)


# ================================================================ mesh
def lines(p, w, half=False):
    b = [CS.square([600, w], True).translate([0, (k + (.5 if half else 0)) * p]) for k in range(-32, 33)]
    c = CS.batch_boolean(b, OpType.Add); return c.rotate(45) + c.rotate(-45)


def patch():
    """Whole grid cells around each planet where the mesh is refined to half pitch."""
    c, cs = 1 / sqrt(2), []
    for n in PLANETS:
        P = F.POS[n]; u, v = (P[0] + P[1]) * c, (P[1] - P[0]) * c; R = 1.7 * F.a[n] + 8
        for i in range(-30, 31):
            for j in range(-30, 31):
                if np.hypot((i + .5) * PITCH - u, (j + .5) * PITCH - v) < R: cs.append(CS.square([PITCH + .02, PITCH + .02]).translate([i * PITCH - .01, j * PITCH - .01]))
    return CS.batch_boolean(cs, OpType.Add).rotate(45)


def pattern():
    m = lines(PITCH, W) + (lines(PITCH, WF, True) ^ patch())
    for n in PLANETS: m = m + circ(F.a[n] + COL, 96).translate(F.POS[n].tolist())
    for n in PLANETS: m = m - circ(F.a[n], 96).translate(F.POS[n].tolist())
    return m


key2d = lambda extra=0.0: CS.square([3, 3 + 2 * extra], True).translate([SUN - .3 + extra, 0]).rotate(20)      # rotation key


def stubs(q):
    """Short bars from the lowest point of each collar to the grid line below, so no collar starts in mid-air."""
    e, u = np.array([cos(q * pi / 2), sin(q * pi / 2)]), np.array([-sin(q * pi / 2), cos(q * pi / 2)]); c = CS()
    t = LUG_A[q] * pi / 180; ends = [(F.POS[n] - (F.a[n] + .8) * u, PITCH / 2) for n in PLANETS] + [(LUG_R * np.array([cos(t), sin(t)]) - 5.4 * u, PITCH)]
    for p, h in ends:
        X, Y = p @ e, p @ u
        if X < 0 or Y < 0: continue
        t = sqrt(2) * min(((X + Y) / sqrt(2)) % h, h - ((X - Y) / sqrt(2)) % h); c += bar(p, p - (min(t, Y) + .5) * u, WF)
    return c


def props(q):
    """Snap-off frame that carries the Sun opening while a panel prints standing on its seam."""
    e, u = np.array([cos(q * pi / 2), sin(q * pi / 2)]), np.array([-sin(q * pi / 2), cos(q * pi / 2)]); o = []
    R = SUN - LIP + .85; hs = float(newton(SUN, 0)) - T / 2; flat = lambda x, y: np.full_like(x, hs); xs = [1.3, 9.0, 16.5, 24.0, 31.0]
    for x in xs:
        o.append(shell(bar(x * e, x * e + (sqrt(R * R - x * x) + .5) * u, 2.0), -T / 2, -.05, flat, 1.5)); o.append(shell(bar(x * e, x * e + (sqrt(R * R - x * x) - 2) * u, 2.4), -T / 2, T / 2, flat, 1.5))
    for i, x in enumerate(xs[:-1]):
        for y in (6, 20): o.append(shell(bar(x * e + y * u, xs[i + 1] * e + (y + 7.5) * u, 1.6), -T / 2, -.05, flat, 1.5))
    o.append(shell(bar(.1 * e + 1.25 * u, (SUN + 1) * e + 1.25 * u, 2.4), -T / 2 - 1.5, T / 2, flat, 1.5)); return union(o)


def panels(posts=False):
    disc = circ(F.R_OUT, 720); pat = pattern(); out = []
    full = ((pat ^ circ(F.R_OUT - 1, 720)) + ann(F.R_OUT - RIM_W, F.R_OUT, 720) + ann(SUN + GAP, SUN + GAP + 1.8)) - circ(SUN + GAP)
    ledge = ann(SUN - LIP + GAP, SUN + 1.0)
    for q in range(4):
        quad = CS.square([260, 260]).translate([.05, .05]).rotate(90 * q); gaps = CS.batch_boolean([circ(F.a[n], 96).translate(F.POS[n].tolist()) for n in PLANETS], OpType.Add)
        fq = (full ^ quad) + ((stubs(q) ^ quad) - gaps)
        s = shell(fq, -T, 0, newton) + shell(ledge ^ quad, -T, -T / 2 - .05, newton)
        s = s + union(seat(n, floor(n)) for n in PLANETS if quad.to_polygons() and not (circ(.1).translate(F.POS[n].tolist()) ^ quad).is_empty())
        rim = drop(ann(F.R_OUT - RIM_W, F.R_OUT, 720) ^ quad, lambda x, y: np.clip(2 + np.hypot(x, y) - F.R_OUT + RIM_W, 2, RIM_D), L=1.5)
        rib2 = ((CS.square([260, RIB_T]).translate([0, .05]) + CS.square([RIB_T, 260]).translate([.05, 0])).rotate(90 * q) ^ disc) - circ(SUN + GAP)
        rib = drop(rib2 ^ quad, lambda x, y: np.clip(2.2 + np.hypot(x, y) - SUN - .4, 2.2, RIB_D))
        t = LUG_A[q] * pi / 180; lp = [LUG_R * cos(t), LUG_R * sin(t)]
        lug = drop(circ(6, 48).translate(lp) ^ disc, lambda x, y: np.clip(2 + (6.2 - np.hypot(x - lp[0], y - lp[1])), 2, RIM_D), L=1)
        p = union([s, rim, rib, lug]); cut = [cyl(1.9, -60, 20, n=32).translate([*lp, 0])]
        for r in SCREWS:
            for e in (0, 1):
                an = 90 * (q + e); x, y = r * cos(an * pi / 180), r * sin(an * pi / 180)
                cut.append(Mf.cylinder(12, 1.7, 1.7, 32, True).rotate([90, 0, an]).translate([x, y, float(newton(x, y)) - 4.7]))
        p = p - union(cut)
        p = p - drop((circ(SUN + GAP) + key2d(.2)) ^ quad.offset(2), lambda x, y: (T / 2 + .06) * np.sqrt(1 + sum(((newton(x + .01 * i, y + .01 * (1 - i)) - newton(x, y)) / .01) ** 2 for i in (0, 1))), 9, L=1.2) - cyl(SUN - LIP + .85, -200, 20, n=128)   # straight-down entry
        wedge = ext(quad, -300, 50)                 # the thickness leans across the seam plane: trim it flush
        out.append(((p + props(q)) if posts else p) ^ wedge)
    return out


def sun_funnel():
    """Separate because it is too steep to print standing; same grid, same surface."""
    a = F.a["Sun"]; keep = circ(SUN - LIP + .5) - circ(a, 160)
    m = ((lines(PITCH, W) + circ(a + COL, 160) + ann(SUN - LIP - 1.4, SUN)) ^ keep)
    z = float(F.height(0, 0)); up = lambda cs: ext(cs, z - 20, z + 200)       # walls trimmed vertical so that it drops straight in
    body = shell(m, -T, 0, newton, 1.2) ^ up(circ(SUN - LIP + .65, 192))
    lip = shell(ann(SUN - LIP - .6, SUN + .8) + key2d(.4), -T / 2, 0, newton, 1.2) ^ up(circ(SUN, 192) + key2d())
    def rise(v):                                  # vertical skirt from the floor up to the sheet's own edge
        x, y, t = np.asarray(v).T; return np.c_[x, y, z - TD + t * (np.maximum(newton(x, y), z - .5) - z + TD)]
    body = body + ext(ann(a, a + 1.3, 160), 0, 1).refine_to_length(1.2).warp_batch(rise)
    return (body + lip + floor("Sun").translate([0, 0, z])).trim_by_plane([0, 0, 1], z - TD)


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
    a = F.a[n] - .1; cut = 0.02 if north else TD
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
            paint("blue", prism(ortho(lambda la, lo: ((la - 24) / 8) ** 2 + (lo / 14) ** 2 < 1, a)))
        paint("blue", band(40, 52)); paint("white", band(12, 18)); main = "cyan"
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
    a = F.a[n] - .1; d = min(a * .62, 10.0); L = 2 * d + TD + (1.2 if n == "Saturn" else 0) - .8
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
    return {f"panel_{q + 1}": p for q, p in enumerate(panels())} | {"sun_funnel": sun_funnel()}


if __name__ == "__main__":
    import time; t = time.time(); P = build()
    for k, p in P.items(): b = np.array(p.bounding_box()); print(k, "pieces", len([1 for c in p.decompose() if c.volume() > .01]), "cm3", round(p.volume() / 1e3, 1), "size", (b[3:] - b[:3]).round(1))
    print(round(time.time() - t, 1), "s")
