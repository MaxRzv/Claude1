"""Assembled model as coloured solids in the model frame."""
import numpy as np, trimesh, field as F, mobile as M
from manifold3d import Manifold as Mf
def balls(n):
    P = F.POS[n]; z = float(F.height(*P)); o = {}
    for north in (True, False):
        for k, v in M.half(n, north).items():
            q = v.translate([0, 0, M.TC / 2]) if north else v.rotate([180, 0, 0]).translate([0, 0, -M.TC / 2 - (1.2 if n == "Saturn" else 0)])
            q = M.level(n, q.translate([*P, z]), True); o[k] = o[k] + q if k in o else q
    if n == "Saturn":
        for k, v in M.saturn_ring().items():
            q = v.translate([*P, z - M.TC / 2 - 1.2]); o[k] = o[k] + q if k in o else q
    return o
def assembly():
    A = {k: (("gray" if k.startswith("cup") else "black"), v) for k, v in M.build().items()}
    for n in F.NAMES:
        for c, v in balls(n).items(): A[f"{n}_{c}"] = (c, v)
    return A
def tm(q, tol=0):
    if tol: q = q.simplify(tol)
    m = q.to_mesh(); t = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False); t.merge_vertices(); return t
