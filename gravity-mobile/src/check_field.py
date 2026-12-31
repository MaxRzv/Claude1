"""Exported geometry against the physics: vertical mid-surface of the plated panels versus the depth law."""
import numpy as np, trimesh, field as F, mobile as M, os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "print", "stl"); rng = np.random.default_rng(1)
def probe(i, dx=0.0, n=400):
    t = trimesh.load(f"{D}/plate_{i+1}_panel_{'ABCD'[i]}_black.stl"); p = M.panels()[i].rotate([0, 0, -90 * i]).rotate([90, 0, 0]).bounding_box()
    # undo plating: model = Rz(90 i) Rx(-90) (v - shift)
    b = M.panels(True)[i].rotate([0, 0, -90 * i]).rotate([90, 0, 0]).bounding_box(); sh = np.array([128 - (b[0] + b[3]) / 2, 128 - (b[1] + b[4]) / 2, -b[2]])
    v = t.vertices - sh; v = np.c_[v[:, 0], v[:, 2], -v[:, 1]]; c, s = np.cos(i * np.pi / 2), np.sin(i * np.pi / 2); t.vertices = np.c_[c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]]
    q = []
    while len(q) < n:                              # points on bar centre lines, away from collars, rim, seams
        k, w = rng.integers(-19, 20) * M.PITCH, rng.uniform(-235, 235); a = np.pi / 4 * rng.choice([1, 3]); x, y = w * np.cos(a) - k * np.sin(a), w * np.sin(a) + k * np.cos(a)
        e = np.array([np.cos(i * np.pi / 2), np.sin(i * np.pi / 2)]); u = np.array([-e[1], e[0]]); X = np.array([x, y])
        if X @ e > 5 and X @ u > 5 and np.hypot(x, y) < 232 and all(np.hypot(*(X - F.POS[m])) > M.CUP[m] + 4 for m in F.NAMES): q.append((x, y))
    q = np.array(q); loc, ray, _ = t.ray.intersects_location(np.c_[q, np.full(n, 60.)], np.tile([0, 0, -1.], (n, 1)))
    mid = np.array([(loc[ray == j, 2].max() + loc[ray == j, 2].min()) / 2 if (ray == j).any() else np.nan for j in range(n)]); return mid - F.height(q[:, 0] + dx, q[:, 1])
if __name__ == "__main__":
    for i in range(4): e = probe(i); print(f"panel {'ABCD'[i]}: {np.isfinite(e).sum()} probes, error rms {np.sqrt(np.nanmean(e**2)):.3f} mm, max {np.nanmax(abs(e)):.3f} mm")
    e = probe(0, 2.0); print(f"CONTROL field shifted 2 mm: rms {np.sqrt(np.nanmean(e**2)):.3f}, max {np.nanmax(abs(e)):.3f} mm")
    for n in F.NAMES:
        b = M.level(n, M.cup(n)).bounding_box(); print(f"  {n}: design depth {-float(F.height(*F.POS[n])):.2f} mm, cup floor centre {-(b[2] + M.TC / 2):.2f} mm")
