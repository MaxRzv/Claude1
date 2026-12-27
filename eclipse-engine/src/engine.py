"""ECLIPSE ENGINE - hand-cranked Sun / Moon / node computer. Units: mm, degrees.
z = 0 is the front face of the back plate; +z points at the viewer.
Dial angles run clockwise; 1 January is at the top. Needs numpy, manifold3d, trimesh, shapely, matplotlib.
"""
import numpy as np
from manifold3d import CrossSection as CS, Manifold as Mf, Mesh, OpType, JoinType
from math import pi, sin, cos, tan, atan2, sqrt, radians as rad, degrees as deg

# ---------------------------------------------------------------- astronomy
RATE = dict(moon=13.17639648, sun=0.98564736, peri=0.11140353, node=-0.05295377)   # deg/day
J2000 = dict(moon=218.3164591, sun=280.4660700, peri=83.3532430, node=125.0445550)  # mean longitudes
TOP = 280.46                              # longitude shown at the top of the dial (1 January)
beta = lambda lon: 90 - (lon - TOP)       # ecliptic longitude -> math angle on the dial

# ---------------------------------------------------------------- tooth counts
Z = dict(K1=20, Mp=20, A1=62, A2=16, S=69, Sp=35, B1=68, B2=18, T=82, B3=12, N=115, M=42, P=14, W=42, BV=16)
aA, aB, aP = 59.0, 62.5, 35.0             # centre distances from the main axis
mod = dict(A1=2 * aA / (Z["Mp"] + Z["A1"]), S=2 * aA / (Z["A2"] + Z["S"]), T=1.25,
           B1=2 * aB / (Z["Sp"] + Z["B1"]), N=2 * aB / (Z["N"] - Z["B3"]), M=1.25, BV=1.25)
ANG_A, ANG_B = -35.0, 145.0
polar = lambda r, a: np.array([r * cos(rad(a)), r * sin(rad(a))])
CA, CB, CK = polar(aA, ANG_A), polar(aB, ANG_B), polar(2 * aA, ANG_A)
PIN_R, ECC = 20.0, 20.0 * rad(6.2888)     # pin radius and eccentricity (equation of the centre)

# ---------------------------------------------------------------- fits and levels
RUN, PA, BACK = .20, 25.0, .28            # radial running clearance, pressure angle, backlash per pair
L = dict(L1=(.5, 5.1), L2=(6, 11), L3=(11.5, 16.5), L4=(17, 22), L5=(22.5, 25.5), L6=(26, 31), L7=(31.6, 37), L8=(40, 45))
ZB = 64.0                                 # height of the Moon-ball axis
R_OUT, N_OUT, N_WIN = 104.0, 82.0, 79.0   # plate radius, node-ring rim, dial opening
PILLARS, R_PIL = (100, 185, 239, 5), 93.0
SEG = 96


# ================================================================= geometry helpers
def circ(r, n=SEG):
    return CS.circle(r, n)


def cyl(r, z0, z1, r2=None, n=SEG):
    return Mf.cylinder(z1 - z0, r, r if r2 is None else r2, n).translate([0, 0, z0])


def ext(cs, z0, z1):
    return cs.extrude(z1 - z0).translate([0, 0, z0])


def box(x0, x1, y0, y1, z0, z1):
    return Mf.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def union(parts):
    return Mf.batch_boolean(list(parts), OpType.Add)


def poly(p):
    p = np.asarray(p, float)
    a = np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))
    return CS([p if a > 0 else p[::-1]])


def gear(z, m, back=BACK, ha=1.0, hf=1.25, grow=0.0):
    """Involute outline, tooth centred on +x. grow > 0 widens the tooth (for ring cutters)."""
    r, rb, ra, rf = m * z / 2, m * z / 2 * cos(rad(PA)), m * (z / 2 + ha), m * (z / 2 - hf)
    inv = lambda a: tan(a) - a
    half = pi / (2 * z) - (back / 2 - grow) / (2 * r) + inv(rad(PA))
    rr = np.linspace(max(rb, rf), ra, 9)
    fl = [(q, half - inv(np.arccos(min(1, rb / q)))) for q in rr]
    side = ([(rf, fl[0][1] + (.12 * m / rf))] if rf < rr[0] - 1e-6 else []) + fl
    pts = []
    for k in range(z):
        c = 2 * pi * k / z
        pts += [(q * cos(c - a), q * sin(c - a)) for q, a in side]
        pts += [(q * cos(c + a), q * sin(c + a)) for q, a in side[::-1]]
    return poly(pts)


def flare(cs, r0, r1, z1):
    """Teeth fading out down a 45-degree cone, so a pinion prints on a thinner shaft."""
    z0 = z1 - (r1 - r0)
    return ext(cs, z0, z1) ^ cyl(r0, z0, z1, r1)


def spokes(r0, r1, n, w, twist=0.0, fil=2.0):
    """n rounded windows between radii r0 and r1, leaving spokes w wide."""
    if r1 - r0 < 5:
        return CS()
    ring = circ(r1) - circ(r0)
    bars = CS()
    for k in range(n):
        q = np.linspace(r0 - 3, r1 + 3, 14)
        a = 2 * pi * k / n + twist * (q - r0) / (r1 - r0)
        c = np.c_[q * cos(0) * np.cos(a), q * np.sin(a)]
        t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
        nn = np.c_[-t[:, 1], t[:, 0]] * w / 2
        bars += poly(np.r_[c + nn, (c - nn)[::-1]])
    return (ring - bars).offset(-fil, JoinType.Round, 2, 24).offset(fil, JoinType.Round, 2, 24)


def disc(cs, z0, z1, ch=.3):
    """Extrusion with a small lead-in on both faces against elephant's foot."""
    a = cs.offset(-ch * .7, JoinType.Miter, 2)
    return union([ext(a, z0, z0 + ch), ext(cs, z0 + ch, z1 - ch), ext(a, z1 - ch, z1)])


def text(s, h, bold=True):
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    fp = FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    P = [np.asarray(q[:-1]) for q in TextPath((0, 0), s, size=h / .73, prop=fp).to_polygons() if len(q) > 3]
    c = CS.even_odd(P)
    b = c.bounds()
    return c.translate([-(b[0] + b[2]) / 2, -h / 2])


def around(cs, r, a, flip=False):
    """Place a drawing at radius r, math angle a, reading outwards (or inwards)."""
    return cs.rotate(a - 90 + (180 if flip else 0)).translate(polar(r, a).tolist())


def dd(r, f):
    """Double-D outline: circle of radius r with flats at +-f."""
    return circ(r, 48) ^ CS.square([2 * r + 2, 2 * f], True)


def hexa(af):
    return circ(af / sqrt(3), 6)


# tapered post end and its cap: 1:10 on diameter, self-locking
def tip(z, h=6.5):
    return cyl(3.0, z, z + h, 3.0 - .05 * h)


def cap():
    return cyl(6.5, 0, 2.2) + cyl(5.2, 2.2, 7.6) - cyl(3.06, -.01, 7, 2.71)


def cap_low():
    """Low cap for arbor B: the Sun hand passes over it."""
    return cyl(5.7, 0, 3.6) - cyl(3.06, -.01, 3.0, 2.91)


# ================================================================= parts
def build():
    P = {}
    m = mod

    # ---- frame parts
    plate = circ(R_OUT, 240) + circ(18).translate(CK.tolist())
    plate = plate + CS.hull(circ(18).translate(CK.tolist()) + circ(26).translate(polar(82, ANG_A).tolist()))
    win = CS()
    for a0, a1 in ((30, 80), (110, 180), (210, 260), (-70, 0)):
        q = np.radians(np.linspace(a0, a1, 40))
        if a0 in (110, -70):
            continue
        win += poly(np.r_[np.c_[84 * np.cos(q), 84 * np.sin(q)], np.c_[69 * np.cos(q[::-1]), 69 * np.sin(q[::-1])]])
    plate = plate - win.offset(-3, JoinType.Round, 2, 24).offset(3, JoinType.Round, 2, 24)
    b = [ext(plate, -5, 0), cyl(4.5, -1, 22.2), cyl(3.5, 22, 68.6), tip(68.6)]
    b += [cyl(4.5 + 2.5, 0, .3)]
    for c, zt in ((CA, 31.4), (CB, 45.4), (CK, 56.0)):
        b += [union([cyl(3.5, -1, zt), tip(zt, 2.8 if c is CB else 6.5), cyl(6, 0, .3)]).translate([*c, 0])]
    for a in PILLARS:
        b += [union([cyl(5.5, -1, 37.8), cyl(4.0, 37.5, 45.0), cyl(8, 0, 2.5, 5.5)]).translate([*polar(R_PIL, a), 0])]
    cut = [pin_hole(a) for a in PILLARS]
    for d in range(0, 360, 10):          # setting scale around the anomaly turntable
        a = beta(d)
        if d % 30 == 0:
            cut.append(ext(around(text(str(d), 3.6), 60.5, a), -.6, 1))
        cut.append(ext(around(CS.square([.9, 3.4 if d % 30 == 0 else 2], True), 55.6, a), -.6, 1))
    P["back_plate"] = union(b) - union(cut)

    f = ext(circ(R_OUT, 240) - circ(77, 240), 37.8, 39.8) + ext(circ(R_OUT, 240) - circ(N_OUT + .35, 240), 39.7, 45.3)
    f = f + union(cyl(1.7, 45, 47.4, 1.55, 24).translate([*polar(R_OUT - 2.7, a), 0]) for a in (35, 125, 215, 305))
    f = f - union(cyl(4.2, 37, 46).translate([*polar(R_PIL, a), 0]) for a in PILLARS) - union(pin_hole(a) for a in PILLARS)
    P["bezel_frame"] = f
    P["dial"], P["dial_marks"] = dial()

    # ---- trains
    g = lambda n, md, **k: gear(Z[n], md, **k)
    P["moon_gear"] = (disc(g("Mp", m["A1"]), *L["L1"]) + ext(g("Mp", m["A1"]), 4.7, 5.8) + cyl(15.9, 5.7, 6.4)
                      + disc(g("M", m["M"]), *L["L2"])) - cyl(4.5 + RUN, 0, 12)
    sl = lambda z0, z1, r=5.5: cyl(r, z0, z1)
    A = union([disc(g("A1", m["A1"]) - spokes(9.5, 38.5, 6, 4, .45), *L["L1"]), cyl(9, 5, 8.5, 5.5), sl(5, 17.3), ext(hexa(9.4), 17.2, 30.8)])
    P["arbor_a_lower"] = A - cyl(3.5 + RUN, 0, 40)
    P["arbor_a_upper"] = cyl(7.6, 17.5, 26) + disc(g("A2", m["S"]), 25.7, 31) - ext(hexa(9.4 + .3), 10, 40)
    P["crank_arbor"] = union([disc(g("K1", m["A1"]), *L["L1"]), cyl(9, 5, 8, 6), cyl(6, 5, 47), ext(hexa(10.4), 46.9, 55.6)]) - cyl(3.5 + RUN, 0, 60)

    # ---- pin-and-slot lunar anomaly
    ph = polar(1, 0)                      # +x of the turntable is the apogee side
    px, py = ECC / 2, sqrt(aP ** 2 - (ECC / 2) ** 2)          # planet: equidistant from both axes
    tt = g("T", 1.25) - circ(Z["P"] * .625 + 1.25 + RUN + .05).translate([px, py])
    lob = spokes(13, 44.5, 5, 4.5)
    keep = circ(14.5).translate([px, py])
    lob = lob - keep
    arrow = poly([[-47.5, 0], [-40, 3.6], [-40, -3.6]])       # recessed arrow at the perigee
    lob = lob - circ(8).translate([-43, 0])
    P["turntable"] = (disc(tt - lob, *L["L3"]) + cyl(8.6, 16, 22.2).translate([ECC, 0, 0])
                      - cyl(4.5 + RUN, 0, 40) - ext(arrow, 15.8, 18))
    pr = Z["P"] * .625 + 1.25
    P["planet"] = disc(g("P", 1.25), 6, 22) + cyl(pr, 11.15, 16.8) - cyl(2, 0, 40)
    P["pin_gear"] = (disc(g("W", 1.25) - spokes(13, 23, 5, 11) , *L["L4"]) - cyl(8.6 + RUN, 0, 40)
                     + cyl(2.5, 20, 25.6, n=48).translate([PIN_R, 0, 0]))
    slot = CS.hull(circ(2.65, 48).translate([PIN_R - ECC - .5, 0]) + circ(2.65, 48).translate([PIN_R + ECC + .5, 0]))
    tube = dd(5.4, 4.7)
    P["moon_tube"] = (ext(circ(28) - slot - spokes(9, 24, 6, 9).rotate(30), *L["L5"]) + cyl(5.4, 25, 57.5) + ext(tube, 57, 68.4)
                      - cyl(3.5 + RUN, 20, 80))

    # ---- sun train
    P["sun_gear"] = (disc(g("S", m["S"]) - spokes(24.5, 42.5, 8, 4), *L["L6"]) + disc(g("Sp", m["B1"]), 30.9, 37)
                     + cyl(7.6, 36, 48.5) + cyl(7.6, 48.4, 54.0, 7.32) - cyl(5.4 + RUN, 20, 60))
    P["arbor_b_lower"] = union([cyl(6.2, .5, 11.6), flare(g("B2", 1.25), 6.2, 12.6, 11.7), disc(g("B2", 1.25), *L["L3"]), cyl(6.2, 16, 31.4), ext(hexa(10.6), 31.3, 36.8)]) - cyl(3.5 + RUN, 0, 60)
    P["arbor_b_upper"] = (disc(g("B1", m["B1"]) - spokes(10.5, 36, 6, 4, -.45), *L["L7"]) + cyl(10.5, 36.5, 38, 6.5) + disc(g("B3", m["N"]), 37.5, 45)
                          - ext(hexa(10.6 + .3), 30, 37) - cyl(6.2, 36.95, 39.5, 3.65) - cyl(3.5 + RUN, 30, 60))

    # ---- node ring with eclipse windows
    cutter = gear(Z["N"], m["N"], back=-BACK, ha=1.25, hf=1.0)
    P["node_ring"] = ext(circ(N_OUT, 240) - cutter, 40, 45)
    P["node_marks"] = node_marks()

    P.update(hands())
    P["cap"], P["cap_low"] = cap(), cap_low()
    P["frame_pin"] = frame_pin()
    P["crank_arm"], P["crank_knob"] = crank()
    P["plinth"] = plinth()
    return P


def pin_hole(a, extra=0.0):
    """Tapered radial hole through the bezel frame and pillar end."""
    h = Mf.cylinder(22, 1.45 + extra, 1.95 + extra, 32).rotate([0, 90, 0]).translate([R_OUT - 20, 0, 41.6])
    return h.rotate([0, 0, a])


def frame_pin():
    """Taper pin, printed lying on its flat."""
    h = Mf.cylinder(18.5, 1.45, 1.88, 32).rotate([0, 90, 0]).translate([-18.5, 0, 0]) + box(-.01, 2.5, -3, 3, -1.25, 3)
    return h.trim_by_plane([0, 0, 1], -1.25)


SOLAR, LUNAR = 16.5, 10.0                 # half-widths of the eclipse windows, degrees (see check.py)


def arc_band(r0, r1, a0, a1, n=48):
    q = np.radians(np.linspace(a0, a1, n))
    return poly(np.r_[np.c_[r1 * np.cos(q), r1 * np.sin(q)], np.c_[r0 * np.cos(q[::-1]), r0 * np.sin(q[::-1])]])


def node_marks():
    c = CS()
    for k in (0, 180):                    # +x of the ring is the ascending node
        c += arc_band(75.9, 78.6, k - SOLAR, k + SOLAR)
        c += arc_band(72.2, 75.0, k - LUNAR, k + LUNAR) - arc_band(70, 77, k - .7, k + .7)
    return ext(c, 45, 45.6)


def dial():
    d = ext(circ(R_OUT, 240) - circ(N_WIN, 240), 45.4, 48.0)
    d = d - union(cyl(1.85, 45, 49, n=24).translate([*polar(R_OUT - 2.7, a), 0]) for a in (35, 125, 215, 305))
    c = CS()
    for k in range(0, 360, 5):            # longitude scale (Moon hand)
        a = beta(k)
        c += around(CS.square([.9, 3.4 if k % 30 == 0 else 1.8], True), 88.6 if k % 30 == 0 else 89.4, a)
        if k % 30 == 0:
            c += around(text(str(k), 3.5), 84, a)
    c += circ(91.2, 240) - circ(90.4, 240)
    names = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
    days = [31, 28.2422, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    t = 0.0
    for nme, n in zip(names, days):       # calendar scale (Sun hand)
        at = lambda dd_: 90 - (t + dd_) * 360 / 365.2422
        c += around(CS.square([.9, 9], True), 96, at(0))
        for k in (5, 10, 15, 20, 25):
            c += around(CS.square([.8, 1.8 if k % 10 else 2.6], True), 92.4 if k % 10 else 92.8, at(k))
        c += around(text(nme, 4.2), 97.6, at(n / 2))
        t += n
    holes = CS.batch_boolean([circ(2.6, 24).translate(polar(R_OUT - 2.7, a).tolist()) for a in (35, 125, 215, 305)], OpType.Add)
    return d, ext(c - holes, 48.0, 48.8)


def bevel(z, m, zb, face, bore):
    """Straight bevel, 1:1 at 90 degrees, apex at height zb on the axis."""
    r = m * z / 2
    s = (r - face) / r
    return gear(z, m, back=.46, ha=.85).extrude(face, 0, 0, [s, s]).translate([0, 0, zb - r])


def hands():
    H = {}
    # Sun hand: friction-set on the taper of the sun tube, carries the fixed bevel of the phase drive
    arm = CS.hull(circ(11.6) + circ(3.2).translate([44, 0])) + CS.hull(circ(3.2).translate([44, 0]) + circ(.6, 24).translate([90.4, 0]))
    arm = arm + CS.hull(circ(3).translate([-10, 0]) + circ(3).translate([-26, 0])) + circ(7.5).translate([-32, 0])
    rays = CS()
    for k in range(12):
        rays += poly([[12.2, -2.1], [16.8 if k % 2 else 15, 0], [12.2, 2.1]]).rotate(30 * k)
    s = ext(arm + circ(12.6) + rays, 49.6, 52) + cyl(9.7, 51.9, 52.9) + cyl(9.7, 52.89, 54.02, 8.65) + bevel(Z["BV"], mod["BV"], ZB, 2.6, 5.7)
    H["sun_hand"] = s - cyl(7.66, 48.4, 54.3, 7.365) - cyl(7.365, 54.29, 55.96, 5.7) - cyl(5.7, 50, 60)

    # Moon hand: keyed to the moon tube, bearing block for the ball shaft, open ring round the ball
    hub = circ(9.2)
    fork = CS()
    for sg in (1, -1):
        fork += CS.hull(circ(2, 24).translate([-3, sg * 7.2]) + circ(2, 24).translate([-1, sg * 14.2])) + CS.hull(
            circ(2, 24).translate([-1, sg * 14.2]) + circ(2, 24).translate([15, sg * 14.2]))
    block = CS.hull(CS.square([2, 32.4]).translate([13.4, -16.2]) + CS.square([3, 10]).translate([22, -5]))
    block = block + CS.square([26, 10]).translate([22, -5])
    clear = CS.square([13.4 - 5.9, 24.2]).translate([5.9, -12.1])
    tail = CS.hull(circ(3).translate([-7, 0]) + circ(3).translate([-20, 0])) + circ(9.5).translate([-27, 0])
    thick = (hub - clear) + fork + block + tail
    ring = (circ(13).translate([60, 0]) - circ(9.6).translate([60, 0]))
    point = CS.hull(circ(2.4, 24).translate([72, 0]) + circ(.6, 24).translate([86, 0]))
    mh = ext(thick, 59.5, 68.2) + ext(ring + point + CS.square([4, 10]).translate([45, -5]), 59.5, 62.5)
    mh = mh - ext(dd(5.4 + .12, 4.7 + .12), 50, 70)
    bore = Mf.cylinder(60, 2.35, 2.35, 40).rotate([0, 90, 0]).translate([8, 0, ZB])
    H["moon_hand"] = mh - bore

    sh = dd(2.1, 1.55).extrude(69 - 7.6)     # built along z, then laid along +x
    H["ball_shaft"] = sh.rotate([0, 90, 0]).translate([7.6, 0, ZB])
    bg = bevel(Z["BV"], mod["BV"], 0, 2.6, 0).rotate([0, 0, 180 / Z["BV"]]) + cyl(8.4, -11.6, -9.99)
    bg = bg - ext(dd(2.1 + .06, 1.55 + .06), -20, 5)
    H["ball_gear"] = bg.rotate([0, -90, 0]).translate([0, 0, ZB])
    ball = Mf.sphere(8.3, 96) - dd(2.1 + .06, 1.55 + .06).extrude(40).translate([0, 0, -20]).rotate([0, 90, 0])
    hole = union(cyl(.95, -4, 4, n=24).translate([x, y, 0]) for x, y in ((3.5, 5), (-3.5, -5)))
    up, dn = ball.trim_by_plane([0, 0, 1], .03), ball.trim_by_plane([0, 0, -1], .03)
    H["ball_dark"] = (up - hole).translate([60, 0, ZB])              # faces the viewer at new Moon
    H["ball_light"] = (dn - hole).translate([60, 0, ZB])
    return H


def crank():
    c = CS.hull(circ(9.5) + circ(5.5).translate([20, 0]))
    arm = ext(c - hexa(10.4 + .3), 50, 55) + cyl(3.0, 54.9, 69).translate([20, 0, 0]) + cyl(3.0, 69, 75.5, 2.675).translate([20, 0, 0])
    knob = cyl(5.2, 55.4, 68.6) + cyl(4.4, 55.4, 57) - cyl(3.25, 50, 80)
    return arm, knob


def plinth():
    b = box(-46, 46, -121, -84, -10, 53)
    b = b - cyl(108.5, -20, 70, n=240)
    ribs = []
    for z0, z1, r in ((-9.5, -5.25, 95), (.3, 4, 97.5), (33.5, 37.55, 97.5), (49.1, 53, 102.4)):
        ribs.append(ext((CS.square([92, 37]).translate([-46, -121]) - circ(r, 240)), z0, z1))
    for z0, z1 in ((-5.3, .35), (37.5, 49.2)):
        ribs.append(ext((CS.square([92, 37]).translate([-46, -121]) - circ(R_OUT + .25, 240)), z0, z1))
    foot = CS.hull(circ(8).translate([-64, -20]) + circ(8).translate([64, -20]) + circ(8).translate([64, 62]) + circ(8).translate([-64, 62]))
    foot = foot.extrude(5).rotate([90, 0, 0]).translate([0, -121, 0]).mirror([0, 0, 1]).translate([0, 0, 43])
    p = union([b, *ribs, foot])
    p = p - union(cyl(9, .3, 37.55).translate([*polar(R_PIL, a), 0]) for a in PILLARS)
    p = p - ext(text("ECLIPSE ENGINE", 6.2).translate([0, -114.4]), 52.4, 54)
    return p


# ================================================================= kinematics
def mesh_ext(z1, z2, al, th1):
    """Angle of gear 2 meshing externally with gear 1; al = direction 1 -> 2 (all degrees)."""
    return al + 180 - (180 - z1 * (al - th1)) / z2


def mesh_int(z1, zr, al, th1):
    """Angle of a ring gear driven from inside; al = direction ring centre -> pinion."""
    return al - z1 * (al - th1) / zr


class State:
    """Pose of every moving part for a given time. Tooth phases are exact, so parts mesh."""

    def __init__(s, day0=0.0):
        s.k = None
        L0 = {k: (J2000[k] + RATE[k] * day0) for k in RATE}
        s.day0, s.L0 = day0, L0
        s.off = dict(sun=0, node=0, tj=0, j=0)
        wt, wn, best = beta(L0["peri"] + 180), beta(L0["node"]), None
        near = lambda want, a, z: round((want - a) / (360 / z)) * 360 / z
        for j in range(Z["S"]):               # which tooth of the Sun gear meets arbor A
            s.off.update(j=j, tj=0, node=0)
            r = s.raw(0.0)
            t, n = near(wt, r["T"], Z["T"]), near(wn, r["N"], Z["N"])
            e = abs(wt - r["T"] - t) / 9 + abs(wn - r["N"] - n)
            if best is None or e < best[0]:
                best = (e, j, t, n, wt - r["T"] - t, wn - r["N"] - n)
        s.off.update(j=best[1], tj=best[2], node=best[3])
        s.residual = dict(perigee=best[4], node=best[5])
        r = s.raw(0.0)
        s.off["sun"] = beta(L0["sun"]) - r["S"]

    def raw(s, day):
        r = {}
        w = beta(s.L0["moon"] + RATE["moon"] * day)           # pin direction = mean Moon
        # the train itself, from the crank side
        al = w                                                 # provisional M angle, corrected below
        z = Z
        def chain(M):
            A = mesh_ext(z["Mp"], z["A1"], ANG_A, M)
            S = mesh_ext(z["A2"], z["S"], ANG_A + 180, A) + s.off["j"] * 360 / z["S"]
            B = mesh_ext(z["Sp"], z["B1"], ANG_B, S)
            T = mesh_ext(z["B2"], z["T"], ANG_B + 180, B) + s.off["tj"]
            N = mesh_int(z["B3"], z["N"], ANG_B, B) + s.off["node"]
            K = mesh_ext(z["A1"], z["K1"], ANG_A, A)
            aM = T + deg(atan2(sqrt(aP ** 2 - (ECC / 2) ** 2), ECC / 2))
            Pp = mesh_ext(z["M"], z["P"], aM, M)
            aW = T - deg(atan2(sqrt(aP ** 2 - (ECC / 2) ** 2), ECC / 2))
            W = mesh_ext(z["P"], z["W"], aW, Pp)
            return dict(M=M, A=A, S=S, B=B, T=T, N=N, K=K, P=Pp, W=W, aM=aM)
        for _ in range(4):
            c = chain(al)
            al += (w - c["W"] + 180) % 360 - 180
        return chain(al)

    def pose(s, day):
        r = s.raw(day)
        T, W = rad(r["T"]), rad(r["W"])
        r["Cw"] = (ECC * cos(T), ECC * sin(T))
        r["Pc"] = (aP * cos(rad(r["aM"])), aP * sin(rad(r["aM"])))
        x, y = r["Cw"][0] + PIN_R * cos(W), r["Cw"][1] + PIN_R * sin(W)
        r["moon"] = r["W"] + ((deg(atan2(y, x)) - r["W"] + 180) % 360 - 180)
        r["sunhand"] = r["S"] + s.off["sun"]
        # ball: bevel fixed to the Sun hand, 1:1
        r["ball"] = r["sunhand"] - r["moon"]
        return r


def placed(P, r):
    """Dict of parts moved to pose r (back plate frame)."""
    rz = lambda n, a, c=(0, 0): P[n].rotate([0, 0, a]).translate([*c, 0])
    o = {n: P[n] for n in ("back_plate", "bezel_frame", "dial", "dial_marks", "plinth")}
    o.update(moon_gear=rz("moon_gear", r["M"]), arbor_a_lower=rz("arbor_a_lower", r["A"], CA), arbor_a_upper=rz("arbor_a_upper", r["A"], CA), crank_arbor=rz("crank_arbor", r["K"], CK),
             crank_arm=rz("crank_arm", r["K"], CK), crank_knob=rz("crank_knob", 0, CK + 20 * np.array([cos(rad(r["K"])), sin(rad(r["K"]))])),
             turntable=rz("turntable", r["T"]), planet=rz("planet", r["P"], r["Pc"]), pin_gear=rz("pin_gear", r["W"], r["Cw"]),
             moon_tube=rz("moon_tube", r["moon"]), sun_gear=rz("sun_gear", r["S"]), arbor_b_lower=rz("arbor_b_lower", r["B"], CB),
             arbor_b_upper=rz("arbor_b_upper", r["B"], CB), node_ring=rz("node_ring", r["N"]), node_marks=rz("node_marks", r["N"]),
             sun_hand=rz("sun_hand", r["sunhand"]), moon_hand=rz("moon_hand", r["moon"]))
    for n in ("ball_shaft", "ball_gear", "ball_dark", "ball_light"):
        q = P[n].translate([0, 0, -ZB]).rotate([r["ball"], 0, 0]).translate([0, 0, ZB])
        o[n] = q.rotate([0, 0, r["moon"]])
    for i, (c, z) in enumerate(((np.zeros(2), 68.6), (CA, 31.4), (CB, 45.4), (CK, 56.0))):
        o[f"cap_{i}"] = P["cap_low" if c is CB else "cap"].translate([*c, z])
    o["cap_4"] = P["cap"].translate([*(CK + 20 * np.array([cos(rad(r["K"])), sin(rad(r["K"]))])), 69])
    for i, a in enumerate(PILLARS):
        o[f"frame_pin_{i}"] = P["frame_pin"].translate([R_OUT, 0, 41.6]).rotate([0, 0, a])
    return o


def for_print(P):
    """Every part on its print face, z = 0, centred in x and y. No supports needed."""
    rot = dict(moon_gear=[180, 0, 0], arbor_a_upper=[180, 0, 0], ball_shaft=[90, 0, 0], ball_gear=[0, -90, 0], ball_light=[180, 0, 0], plinth=[90, 0, 0])
    o = {}
    for n, q in P.items():
        q = q.rotate(rot.get(n, [0, 0, 0]))
        o[n] = q
    def seat(names):
        b = o[names[0]].bounding_box()
        for n in names:
            o[n] = o[n].translate([-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]])
    pairs = {"dial": "dial_marks", "node_ring": "node_marks"}
    for n in list(o):
        if n not in pairs.values():
            seat([n] + ([pairs[n]] if n in pairs else []))
    return o


if __name__ == "__main__":
    for n, q in build().items():
        b = q.bounding_box()
        print(f"{n:15s} bodies {len(q.decompose()):3d}  vol {q.volume()/1000:6.1f} cm3  x {b[0]:.0f}..{b[3]:.0f} y {b[1]:.0f}..{b[4]:.0f} z {b[2]:.1f}..{b[5]:.1f}")
