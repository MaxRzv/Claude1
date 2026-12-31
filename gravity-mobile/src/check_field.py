"""Reads the exported STL files back and compares them with Newton's law, written out here independently of field.py.
1. Height of the printed top surface against the formula.
2. Least-squares fit of nine UNKNOWN masses to the printed surface: do the real masses come back out?"""
import numpy as np, trimesh, os, field as F, mobile as M
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "print", "stl"); rng = np.random.default_rng(7)
# real data, JPL: GM km3/s2, mean radius km; heliocentric longitude (deg) and distance (au) from the ephemeris
GMr = np.array([132712440041.279419, 22031.868551, 324858.592, 398600.435507, 42828.375816, 126712764.1, 37940584.8418, 5794556.4, 6836527.10058])
N = F.NAMES; lon = np.radians([0] + [F.H[n][0] - 79 for n in N[1:]]); r = np.array([0] + [F.H[n][2] for n in N[1:]])
L = 209 / r[8] ** (1 / 3); X = L * np.cbrt(r)[:, None] * np.c_[np.cos(lon), np.sin(lon)]
newton = lambda x, y: -38 * sum(np.cbrt(g / GMr[3]) / np.hypot(x - p[0], y - p[1]) for g, p in zip(GMr, X))
def surface(i):
    t = trimesh.load(f"{D}/plate_{i+1}_" + (f"panel_{'ABCD'[i]}_blue.stl" if i < 4 else "sun_funnel_blue.stl"))
    if i == 4: b = M.sun_funnel().bounding_box(); t.apply_translation([(b[0] + b[3]) / 2 - 128, (b[1] + b[4]) / 2 - 128, b[2]]); return t
    b = M.panels(True)[i].rotate([0, 0, -90 * i]).rotate([90, 0, 0]).bounding_box(); v = t.vertices - np.array([128 - (b[0] + b[3]) / 2, 128 - (b[1] + b[4]) / 2, -b[2]])
    v = np.c_[v[:, 0], v[:, 2], -v[:, 1]]; c, s = np.cos(i * np.pi / 2), np.sin(i * np.pi / 2); t.vertices = np.c_[c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]]; return t
def probes(i, n):
    q = []
    while len(q) < n:                                  # random points on bar centre lines, denser near the planets
        k, h = rng.integers(-26, 27) * 9.0, rng.choice([1, 3]) * np.pi / 4; p0 = np.zeros(2)
        if rng.random() < .5: j = rng.integers(1, 9); p0 = X[j]; w = p0 @ [np.cos(h), np.sin(h)] + rng.uniform(-30, 30); k = 9 * np.round((p0 @ [-np.sin(h), np.cos(h)] + rng.uniform(-25, 25)) / 9)
        else: w = rng.uniform(-235, 235)
        x = np.array([w * np.cos(h) - k * np.sin(h), w * np.sin(h) + k * np.cos(h)]); R = np.hypot(*x)
        if i == 4: ok = F.a["Sun"] + 2 < R < 37
        else: e = np.array([np.cos(i * np.pi / 2), np.sin(i * np.pi / 2)]); ok = x @ e > 3 and x @ [-e[1], e[0]] > 3 and 48 < R < 235
        if ok and all(np.hypot(*(x - X[m])) > F.a[N[m]] + .5 for m in range(1, 9)): q.append(x)
        elif i == 4 and rng.random() < 1: pass
    return np.array(q)
P, Z = [], []
for i in range(5):
    t = surface(i); q = probes(i, 700 if i < 4 else 300); loc, ray, _ = t.ray.intersects_location(np.c_[q, np.full(len(q), 80.)], np.tile([0, 0, -1.], (len(q), 1)))
    z = np.full(len(q), -np.inf); np.maximum.at(z, ray, loc[:, 2]); k = np.isfinite(z); e = z[k] - newton(*q[k].T); P.append(q[k]); Z.append(z[k])
    print(f"{'panel ' + 'ABCD'[i] if i < 4 else 'Sun funnel'}: {k.sum()} points, height error rms {np.sqrt((e**2).mean()):.3f} mm, max {abs(e).max():.3f} mm")
P, Z = np.concatenate(P), np.concatenate(Z)
A = lambda s=0.0: np.array([-38 / np.hypot(P[:, 0] - p[0] - s, P[:, 1] - p[1]) for p in X]).T
m, *_ = np.linalg.lstsq(A(), Z, rcond=None)
print("\nmasses read back from the printed surface (Earth = 1)")
for n, a, g in zip(N, m, GMr): print(f"  {n:8s} recovered {a**3:12.4g}   real {g/GMr[3]:12.4g}   error {100*(a**3/(g/GMr[3])-1):+.1f} %   (model mass {100*(a/np.cbrt(g/GMr[3])-1):+.2f} %)")
print("fit residual rms %.3f mm" % np.sqrt(((A() @ m - Z) ** 2).mean()))
c, *_ = np.linalg.lstsq(A(3.0), Z, rcond=None); print("CONTROL planets assumed 3 mm off: residual %.3f mm" % np.sqrt(((A(3.0) @ c - Z) ** 2).mean()))
