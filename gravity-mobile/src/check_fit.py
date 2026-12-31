"""Interference between every pair of assembled parts, straight-line insertion of each cup, and a control that must fail."""
import itertools, numpy as np, field as F, mobile as M, view as V
A = V.assembly(); B = {k: np.array(q.bounding_box()) for k, (c, q) in A.items()}
def hit(p, q): return (p ^ q).volume()
def near(a, b): return (a[:3] < b[3:] + .01).all() and (b[:3] < a[3:] + .01).all()
bad = [(a, b, round(v, 2)) for a, b in itertools.combinations(A, 2) if near(B[a], B[b]) and (v := hit(A[a][1], A[b][1])) > .05]
print(len(A), "parts; interfering pairs (mm3):", bad or "none")
P = M.union([q for k, (c, q) in A.items() if k.startswith("panel")])
for n in F.NAMES:
    c = A["cup_" + n][1]; print(f"  {n}: cup insertion from above, worst overlap {max(hit(P, c.translate([0, 0, z])) for z in (.25, .5, .75, 1, 1.5, 2, 3, 5, 10, 20, 40)):.2f} mm3; bearing overlap when pushed 0.5 mm down: {hit(P, c.translate([0, 0, -.5])):.1f} mm3")
print("CONTROL Jupiter cup turned 25 deg:", round(hit(P, A["cup_Jupiter"][1].translate([-F.POS["Jupiter"][0], -F.POS["Jupiter"][1], 0]).rotate([0, 0, 25]).translate([F.POS["Jupiter"][0], F.POS["Jupiter"][1], 0])), 1), "mm3")
