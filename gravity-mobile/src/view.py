"""Assembled model as coloured solids in the model frame."""
import numpy as np, trimesh, field as F, mobile as M
from manifold3d import Manifold as Mf
def balls(n):
    o = {}; s = 1.2 if n == "Saturn" else 0
    for north in (True, False):
        for k, v in M.half(n, north).items():
            q = M.seat(n, v if north else v.rotate([180, 0, 0]).translate([0, 0, -M.TD - s])); o[k] = o[k] + q if k in o else q
    if s:
        for k, v in M.saturn_ring().items(): q = M.seat(n, v.translate([0, 0, -M.TD - s])); o[k] = o[k] + q if k in o else q
    return o
def assembly():
    A = {k: ("blue", v) for k, v in M.build().items()}
    for n in F.NAMES:
        for c, v in balls(n).items(): A[f"{n}_{c}"] = (c, v)
    return A
def tm(q, tol=0):
    if tol: q = q.simplify(tol)
    m = q.to_mesh(); t = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False); t.merge_vertices(); return t
