"""Rigid-body interference over many poses, with a mis-phased control that must collide."""
import sys, itertools, numpy as np
import engine as E

P = E.build()
FIX = {"dial_marks": "dial", "node_marks": "node_ring"}
P["dial"] = P["dial"]


def hits(o, only=None):
    out = {}
    bb = {n: q.bounding_box() for n, q in o.items()}
    for a, b in itertools.combinations([n for n in o if n not in FIX], 2):
        if only and not (a in only and b in only):
            continue
        A, B = bb[a], bb[b]
        if any(A[i] > B[i + 3] or B[i] > A[i + 3] for i in range(3)):
            continue
        v = (o[a] ^ o[b]).volume()
        if v > .01:
            out[(a, b)] = round(v, 2)
    return out


w, nw = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
s = E.State(9861.5)
worst = {}
days = np.r_[np.linspace(0, 27.3, 9), 27.3 * np.linspace(1.03, 9, 9), [365.2, 1234.5, 3300.7, 6700.1]]
for i, d in enumerate(days):
    if i % nw != w:
        continue
    for k, v in hits(E.placed(P, s.pose(d))).items():
        worst[k] = max(v, worst.get(k, 0))
print(f"worker {w}: poses {len(days[w::nw])}  interference mm3:", worst or "none")
if w == 0:
    r = s.pose(3.0)
    for gear, z in (("A", 62), ("S", 69), ("B", 68), ("T", 82), ("N", 115), ("P", 14), ("ball", 16)):
        q = dict(r); q[gear] += 180 / z
        h = hits(E.placed(P, q))
        print(f"  control, {gear} half a tooth out ->", {k: v for k, v in sorted(h.items(), key=lambda t: -t[1])[:3]} or "NOT DETECTED")
