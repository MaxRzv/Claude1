"""Newtonian gravity surface of the Sun and eight planets for one date. Model units mm, physical units SI.

One scaling rule  every real mass and every real length enters as its cube root:
                    m_i = (M_i / M_Earth)^(1/3)     rho = L * (r / 1 au)^(1/3)     a_i = 1.7 L * (R_i / 1 au)^(1/3)
Newton            z(x) = -K * sum_i m_i / |x - x_i|       exact inverse-distance potential, summed over all nine bodies
Consequence       a body's own well at its surface is proportional to (G M / R)^(1/3), the cube root of its real
                  surface potential, and the Sun's well at each planet is proportional to (G M_sun / r)^(1/3).
The factor 1.7 on a_i is the only exaggeration: balls are drawn at 1.7 times their cube-root radius so they can be printed and seen.
"""
import numpy as np, ephem, math

AU = 149597870700.0                         # m, IAU 2012 (JPL astrodynamic parameters)
DATE = "2027/1/1 00:00:00"                  # UTC
NAMES = "Sun Mercury Venus Earth Mars Jupiter Saturn Uranus Neptune".split()
GM = dict(Sun=132712440041.279419, Mercury=22031.868551, Venus=324858.592, Earth=398600.435507, Mars=42828.375816,
          Jupiter=126712764.1, Saturn=37940584.8418, Uranus=5794556.4, Neptune=6836527.10058)      # km3/s2, DE440
RAD = dict(Sun=695700.0, Mercury=2439.4, Venus=6051.8, Earth=6371.0084, Mars=3389.5, Jupiter=69911.0,
           Saturn=58232.0, Uranus=25362.0, Neptune=24622.0)                                      # km, mean radius

P3 = 1 / 3                                  # the cube-root rule
R_OUT, RHO_N, BALL, K = 240.0, 209.0, 1.7, 38.0     # rim, Neptune's model radius, ball factor, depth scale (mm2)


def helio(date=DATE):
    """Heliocentric ecliptic longitude (deg), latitude (deg), distance (au)."""
    d, o = ephem.Date(date), {}
    s = ephem.Sun(d); o["Earth"] = (math.degrees(s.hlon), 0.0, float(s.earth_distance))
    for n in NAMES[1:]:
        if n != "Earth":
            p = getattr(ephem, n)(d); o[n] = (math.degrees(p.hlon), math.degrees(p.hlat), float(p.sun_distance))
    return o


H = helio()
gm = {n: GM[n] * 1e9 for n in NAMES}
L = RHO_N / H["Neptune"][2] ** P3           # mm at 1 au
MU = {n: (GM[n] / GM["Earth"]) ** P3 for n in NAMES}
a = {n: BALL * L * (RAD[n] * 1e3 / AU) ** P3 for n in NAMES}
rho_of = lambda r: L * np.asarray(r, float) ** P3
SEAM = 79.0                                 # ecliptic longitude of the first panel seam; it lies on model +x
POS = {"Sun": np.zeros(2)}
for n, (lon, lat, r) in H.items():
    t = math.radians(lon - SEAM); POS[n] = float(rho_of(r)) * np.array([math.cos(t), math.sin(t)])


def terms(x, y):
    """Depth contributed by each body, mm (positive down). Held constant inside a ball, where the sheet ends."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return {n: K * MU[n] / np.maximum(np.hypot(x - POS[n][0], y - POS[n][1]), a[n]) for n in NAMES}


def height(x, y):
    """Surface height, mm. Zero infinitely far away; negative is down."""
    return -sum(terms(x, y).values())


def grad(x, y, e=1e-3):
    return (height(x + e, y) - height(x - e, y)) / (2 * e), (height(x, y + e) - height(x, y - e)) / (2 * e)


if __name__ == "__main__":
    q = np.radians(np.arange(0, 360, 3))
    for n in NAMES:
        P = POS[n]; t = terms(*P); v = [float(np.hypot(*grad(P[0] + (a[n] + d) * np.cos(q), P[1] + (a[n] + d) * np.sin(q))).max()) for d in (.1, 2, 4, 8, 20)]
        near = min((round(float(np.hypot(*(P - POS[m]))), 1), m) for m in NAMES if m != n)
        print(f"{n:8s} mass {GM[n]/GM['Earth']:10.3f} m {MU[n]:6.3f} rho {np.hypot(*P):6.1f} ball d {2*a[n]:5.1f} own {t[n]:6.1f} Sun {t['Sun']:5.1f} others {sum(t.values())-t[n]-(t['Sun'] if n!='Sun' else 0):5.2f} total {sum(t.values()):6.1f} | max slope at 0,2,4,8,20 mm outside ball {np.round(v,2)} nearest {near} pos {P.round(1)}")
    h = height(R_OUT * np.cos(q), R_OUT * np.sin(q)); print("rim", h.min().round(1), h.max().round(1))
