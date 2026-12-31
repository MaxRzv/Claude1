"""Gravity surface of the Sun and eight planets for one date. Model units mm, physical units SI.

Depth law      D(x) = K * sum_i log10(1 + PHI_i(x) / PHI0),   PHI_i = GM_i / s_i
Orbit map      rho = A_sun + C * (r - R_sun)^Q                (r in au, rho in mm)
Near a planet  s_i = R_i + ((d - a_i) / CW)^(1/QW)            (d = model distance from the planet, mm)
Far away       s_i = true separation of the mapped points, blended in between W0 and W1 (ln s)
"""
import numpy as np, ephem, math

AU = 149597870700.0                         # m, IAU 2012 (JPL astrodynamic parameters)
DATE = "2027/1/1 00:00:00"                  # UTC
NAMES = "Sun Mercury Venus Earth Mars Jupiter Saturn Uranus Neptune".split()
GM = dict(Sun=132712440041.279419, Mercury=22031.868551, Venus=324858.592, Earth=398600.435507, Mars=42828.375816,
          Jupiter=126712764.1, Saturn=37940584.8418, Uranus=5794556.4, Neptune=6836527.10058)      # km3/s2, DE440
RAD = dict(Sun=695700.0, Mercury=2439.4, Venus=6051.8, Earth=6371.0084, Mars=3389.5, Jupiter=69911.0,
           Saturn=58232.0, Uranus=25362.0, Neptune=24622.0)                                      # km, mean radius

PHI0, K = 1e7, 18.0                         # J/kg, mm per factor of ten
A_J, SP = 10.5, 0.35                        # Jupiter ball radius (mm) and size exponent
R_OUT, Q, RHO_N = 240.0, 0.40, 209.0        # rim, orbit-map exponent, Neptune's model radius
CW, QW, W0, W1 = 27.0, 0.25, 24.0, 40.0     # planet zoom

a = {n: A_J * (RAD[n] / RAD["Jupiter"]) ** SP for n in NAMES}
gm = {n: GM[n] * 1e9 for n in NAMES}
Rau = {n: RAD[n] * 1e3 / AU for n in NAMES}


def helio(date=DATE):
    """Heliocentric ecliptic longitude (deg), latitude (deg), distance (au)."""
    d, o = ephem.Date(date), {}
    s = ephem.Sun(d); o["Earth"] = (math.degrees(s.hlon), 0.0, float(s.earth_distance))
    for n in NAMES[1:]:
        if n != "Earth":
            p = getattr(ephem, n)(d); o[n] = (math.degrees(p.hlon), math.degrees(p.hlat), float(p.sun_distance))
    return o


H = helio()
C = (RHO_N - a["Sun"]) / (H["Neptune"][2] - Rau["Sun"]) ** Q
rho_of = lambda r: a["Sun"] + C * np.maximum(r - Rau["Sun"], 0) ** Q
r_of = lambda rho: Rau["Sun"] + (np.maximum(rho - a["Sun"], 0) / C) ** (1 / Q)
SEAM = 79.0                                 # ecliptic longitude of the first panel seam; it lies on model +x
ang = lambda lon: math.radians(lon - SEAM)
POS = {"Sun": np.zeros(2)}
XR = {"Sun": np.zeros(2)}
for n, (lon, lat, r) in H.items():
    u = np.array([math.cos(ang(lon)), math.sin(ang(lon))])
    POS[n], XR[n] = rho_of(r) * u, r * u


def terms(x, y):
    """Depth contributed by each body, mm (positive down)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = np.hypot(x, y); r = r_of(rho); f = r / np.maximum(rho, 1e-9)
    X, Y = x * f, y * f
    o = {"Sun": K * np.log10(1 + gm["Sun"] / (np.maximum(r, Rau["Sun"]) * AU) / PHI0)}
    for n in NAMES[1:]:
        d = np.hypot(x - POS[n][0], y - POS[n][1])
        near = Rau[n] + (np.maximum(d - a[n], 0) / CW) ** (1 / QW)
        far = np.maximum(np.hypot(X - XR[n][0], Y - XR[n][1]), Rau[n])
        t = np.clip((d - W0) / (W1 - W0), 0, 1); w = t * t * t * (t * (6 * t - 15) + 10)
        s = np.exp((1 - w) * np.log(near) + w * np.log(far))
        o[n] = K * np.log10(1 + gm[n] / (s * AU) / PHI0)
    return o


def height(x, y):
    """Surface height, mm. Zero at zero potential; negative is down."""
    return -sum(terms(x, y).values())


def grad(x, y, e=1e-3):
    return (height(x + e, y) - height(x - e, y)) / (2 * e), (height(x, y + e) - height(x, y - e)) / (2 * e)


if __name__ == "__main__":
    print("a", {n: round(v, 2) for n, v in a.items()}, "C", round(C, 2))
    q = np.radians(np.arange(0, 360, 2))
    for n in NAMES:
        rr = np.arange(a[n], 60, .25); sl = []
        for d in rr:
            gx, gy = grad(POS[n][0] + d * np.cos(q), POS[n][1] + d * np.sin(q)); sl.append(np.hypot(gx, gy).max())
        sl = np.array(sl); own = terms(*POS[n])[n]
        st = [round(float(rr[np.where(sl > t)[0].max()]), 1) if (sl > t).any() else None for t in (1.2, .9, .8)]
        near = sorted((round(float(np.hypot(*(POS[n] - POS[m]))), 1), m) for m in NAMES if m != n)[:2]
        print(f"{n:8s} rho {np.hypot(*POS[n]):6.1f} own well {own:5.1f} bottom {height(*POS[n]):7.1f} max slope {sl.max():.1f} | last radius with slope >1.2,.9,.8: {st} | nearest {near}")
    g = np.linspace(-240, 240, 481); gx, gy = np.meshgrid(g, g); h = height(gx, gy); m = np.hypot(gx, gy) <= 240
    print("rim height", height(240 * np.cos(q), 240 * np.sin(q)).min().round(1), height(240 * np.cos(q), 240 * np.sin(q)).max().round(1), "min", h[m].min().round(1))
