"""Masses, centre of mass, cord lengths, and a 3D frame analysis of the hung sheet."""
import numpy as np, json, sys, field as F, mobile as M, view as V
import scipy.sparse as sp, scipy.sparse.linalg as sl
RHO, FILL = 1.24e-3, .15                       # g/mm3 PLA; infill of the balls
RC = {n: (M.SUN + 1.1 if n == "Sun" else F.a[n] + 1.0) for n in F.NAMES}
H_APEX = 600.0                                 # cord junction above the rim
def ball_mass(n):                              # 1.2 mm wall + infill
    a = F.a[n]; v = 4 / 3 * np.pi * (a ** 3 - max(a - 1.3, 0) ** 3) + FILL * 4 / 3 * np.pi * max(a - 1.3, 0) ** 3; return v * RHO
def parts():
    o = []
    for i, p in enumerate(M.panels()): t = V.tm(p); o.append((f"panel_{i+1}", p.volume() * RHO, t.center_mass))
    for n in F.NAMES:
        if n == "Sun": s = M.sun_funnel(); o.append(("cup_Sun", s.volume() * RHO, V.tm(s).center_mass))
        o.append((n, ball_mass(n) + (1.2 * RHO * np.pi * F.a[n] ** 2 * 3.9 if n == "Saturn" else 0), np.r_[F.POS[n], F.height(*F.POS[n])]))
    for q in range(4):
        for r in M.SCREWS: x, y = r * np.cos(q * np.pi / 2), r * np.sin(q * np.pi / 2); o.append(("screw", .95, np.array([x, y, F.height(x, y) - 4.7])))
    return o
def frame(E=2300.0, masses=None, verbose=True):
    p = M.PITCH; nd, ix = [], {}
    keep = lambda x, y: np.hypot(x, y) < F.R_OUT - 2 and all(np.hypot(x - F.POS[n][0], y - F.POS[n][1]) > RC[n] - 1 for n in ("Sun",))
    P = lambda i, j: ((i + j) * p / 2 ** .5, (i - j) * p / 2 ** .5)
    for i in range(-28, 29):
        for j in range(-28, 29):
            if keep(*P(i, j)): ix[(i, j)] = len(nd); nd.append(P(i, j))
    el = []                                     # (a, b, width, depth)
    ringn = {}                                  # nodes on collars and rim
    def on(k, x, y): ix_ = len(nd); nd.append((x, y)); ringn.setdefault(k, []).append(ix_); return ix_
    circles = [("rim", 0, 0, F.R_OUT - 1.7)] + [(n, *F.POS[n], RC[n]) for n in ("Sun",)]
    def cross(a, b):                            # where segment a->b meets a circle
        best = None
        for k, cx, cy, r in circles:
            d = np.subtract(b, a); f = np.subtract(a, (cx, cy)); A, B, C = d @ d, 2 * f @ d, f @ f - r * r; q = B * B - 4 * A * C
            if q < 0: continue
            for t in ((-B - q ** .5) / 2 / A, (-B + q ** .5) / 2 / A):
                if 0 < t < 1.2 and (best is None or t < best[0]): best = (t, k)
        return best
    for (i, j), a in list(ix.items()):
        for di, dj in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            b = ix.get((i + di, j + dj))
            if b is not None:
                if di + dj > 0: el.append((a, b, M.W, M.T))
            else:
                h = cross(P(i, j), P(i + di, j + dj))
                if h: q = np.add(P(i, j), np.multiply(h[0], np.subtract(P(i + di, j + dj), P(i, j)))); el.append((a, on(h[1], *q), M.W, M.T))
        for di, dj in ((1, 1), (1, -1)):        # seams lie on x = 0 and y = 0
            if (di == dj and i == j) or (di == -dj and i == -j):
                b = ix.get((i + di, j + dj))
                if b is not None: el.append((a, b, 2 * M.RIB_T, M.RIB_D))
                else:
                    h = cross(P(i, j), P(i + di, j + dj)); 
                    if h: q = np.add(P(i, j), np.multiply(h[0], np.subtract(P(i + di, j + dj), P(i, j)))); el.append((a, on(h[1], *q), 2 * M.RIB_T, M.RIB_D))
        if False: pass
    for s in ((1, 1), (-1, -1), (1, -1), (-1, 1)):   # inner seam ends to the Sun collar
        k = min((k for k in range(1, 29) if (s[0] * k, s[1] * k) in ix)); a = ix[(s[0] * k, s[1] * k)]
        h = np.array(nd[a]); q = h / np.hypot(*h) * RC["Sun"]; el.append((a, on("Sun", *q), 2 * M.RIB_T, M.RIB_D))
    lugs = [on("rim", (F.R_OUT - 1.7) * np.cos(np.radians(t)), (F.R_OUT - 1.7) * np.sin(np.radians(t))) for t in M.LUG_A]
    for k, cx, cy, r in circles:
        q = sorted(set(ringn[k]), key=lambda m: np.arctan2(nd[m][1] - cy, nd[m][0] - cx)); sec = (M.RIM_W, 4.3) if k == "rim" else ((3.0, 2.2) if k == "Sun" else (2.4, 2.2))
        el += [(q[i], q[(i + 1) % len(q)], *sec) for i in range(len(q))]
    X = np.array(nd); X = np.c_[X, F.height(X[:, 0], X[:, 1])]; N = len(X); G = E / 2.7
    I, J, S = [], [], []; f = np.zeros(6 * N); info = []
    for a, b, w, d in el:
        v = X[b] - X[a]; L = np.linalg.norm(v)
        if L < .4: L = .4; v = np.array([.4, 0, 0])
        x = v / L; y = np.cross([0, 0, 1], x); y /= np.linalg.norm(y); z = np.cross(x, y); R = np.array([x, y, z])
        A, Iy, Iz = w * d, w * d ** 3 / 12, d * w ** 3 / 12; m, M_ = min(w, d), max(w, d); Jt = M_ * m ** 3 * (1 / 3 - .21 * m / M_)
        k = np.zeros((12, 12)); 
        def put(i, j, v_): k[i, j] += v_; k[j, i] += v_ if i != j else 0
        put(0, 0, E * A / L); put(6, 6, E * A / L); put(0, 6, -E * A / L); put(3, 3, G * Jt / L); put(9, 9, G * Jt / L); put(3, 9, -G * Jt / L)
        for (u, r, EI, s) in ((1, 5, E * Iz, 1), (2, 4, E * Iy, -1)):
            put(u, u, 12 * EI / L ** 3); put(u + 6, u + 6, 12 * EI / L ** 3); put(u, u + 6, -12 * EI / L ** 3)
            put(u, r, s * 6 * EI / L ** 2); put(u, r + 6, s * 6 * EI / L ** 2); put(u + 6, r, -s * 6 * EI / L ** 2); put(u + 6, r + 6, -s * 6 * EI / L ** 2)
            put(r, r, 4 * EI / L); put(r + 6, r + 6, 4 * EI / L); put(r, r + 6, 2 * EI / L)
        Tm = np.kron(np.eye(4), R); K = Tm.T @ k @ Tm; dof = np.r_[6 * a:6 * a + 6, 6 * b:6 * b + 6]
        I.append(np.repeat(dof, 12)); J.append(np.tile(dof, 12)); S.append(K.ravel()); info.append((k, Tm, dof, w, d))
        g = -w * d * L * RHO * 9.80665e-3; f[6 * a + 2] += g / 2; f[6 * b + 2] += g / 2
    sheet = -f[2::6].sum() / 9.80665e-3
    for n in F.NAMES:                            # the Sun funnel bears on its collar, planets on the four nearest nodes
        on_ = ringn["Sun"] if n == "Sun" else np.argsort(np.hypot(X[:, 0] - F.POS[n][0], X[:, 1] - F.POS[n][1]))[:4]
        for m_ in on_: f[6 * m_ + 2] -= masses[n] * 9.80665e-3 / len(on_)
    Kt = sp.csr_matrix((np.concatenate(S), (np.concatenate(I), np.concatenate(J))), (6 * N, 6 * N)).tolil()
    W = -f[2::6].sum(); hor = W / 4 * F.R_OUT / H_APEX
    for m_ in lugs: q = X[m_][:2] / np.hypot(*X[m_][:2]); f[6 * m_] -= hor * q[0]; f[6 * m_ + 1] -= hor * q[1]
    fix = [6 * m_ + 2 for m_ in lugs] + [6 * lugs[0], 6 * lugs[0] + 1, 6 * lugs[2] + 1]
    fr = np.setdiff1d(np.arange(6 * N), fix); u = np.zeros(6 * N); u[fr] = sl.spsolve(Kt.tocsr()[fr][:, fr].tocsc(), f[fr])
    sg = 0
    for k, Tm, dof, w, d in info:
        q = np.abs(k @ (Tm @ u[dof])); sg = max(sg, *(q[o] / (w * d) + q[o + 4] * 6 / (w * d * d) + q[o + 5] * 6 / (d * w * w) for o in (0, 6)))
    res = np.abs(Kt @ u - f)[fr].max()
    return dict(nodes=N, elements=len(el), sheet_model_g=round(sheet, 1), load_N=round(W, 2), max_sag_mm=round(float(-u[2::6].min()), 3), max_stress_MPa=round(float(sg), 2), residual_N=float(res))
if __name__ == "__main__":
    o = parts(); m = np.array([q[1] for q in o]); c = np.array([q[2] for q in o]); com = (m[:, None] * c).sum(0) / m.sum()
    print("total g", round(m.sum(), 1), "| panels", round(m[:4].sum(), 1), "| COM", com.round(2))
    zr = float(F.height(F.R_OUT, 0)) + 1.2; ap = np.array([com[0], com[1], zr + H_APEX]); Lc = []
    for t in M.LUG_A: l = np.array([M.LUG_R * np.cos(np.radians(t)), M.LUG_R * np.sin(np.radians(t)), zr]); Lc.append(np.linalg.norm(ap - l))
    print("cord lengths, lug to junction", np.round(Lc, 1)); d = H_APEX - (com[2] - zr)
    print("tilt if all cords were equal: %.2f deg" % np.degrees(np.arctan(np.hypot(*com[:2]) / d)))
    ms = {n: sum(q[1] for q in o if q[0] in (n, "cup_" + n)) for n in F.NAMES}; print({k: round(v, 1) for k, v in ms.items()})
    print("short term E=2300:", frame(2300, ms)); print("long term creep E=700:", frame(700, ms))
    print("CONTROL ten times the load:", frame(2300, {k: v * 10 for k, v in ms.items()}))
