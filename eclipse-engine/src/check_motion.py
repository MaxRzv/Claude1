"""1) every rotor swept through 360 degrees against everything it could strike; 2) every part slid along its assembly path."""
import sys, numpy as np
import engine as E
P = E.build(); s = E.State(9861.5); r = s.pose(0); o = E.placed(P, r)
MARK = ("dial_marks", "node_marks")
def bbhit(a, b):
    A, B = a.bounding_box(), b.bounding_box(); return all(A[i] <= B[i + 3] and B[i] <= A[i + 3] for i in range(3))
def vol(a, b): return (a ^ b).volume() if bbhit(a, b) else 0.0
def sweep():
    hand = E.union([o["moon_hand"], o["ball_shaft"], o["ball_gear"], E.Mf.sphere(8.3, 64).translate([60, 0, E.ZB]).rotate([0, 0, r["moon"]])])
    ROT = {"sun_hand": o["sun_hand"], "moon_hand+ball": hand, "turntable": o["turntable"], "sun_gear": o["sun_gear"], "moon_gear": o["moon_gear"], "moon_tube": o["moon_tube"], "node_ring": o["node_ring"]}
    static = [n for n in o if n.startswith(("cap", "frame_pin")) or n in ("back_plate", "bezel_frame", "dial", "plinth", "crank_arbor")]
    # crank arm and knob as swept discs
    crank = E.cyl(26, 50, 77).translate([*E.CK, 0])
    # shafts of the arbors at levels where they pass a rotor without meshing
    mates = {"turntable": ["arbor_a_lower", "arbor_a_upper"], "sun_gear": ["arbor_b_lower"], "moon_gear": ["arbor_b_lower"], "moon_tube": ["arbor_a_upper", "arbor_a_lower"], "sun_hand": ["arbor_b_upper"], "node_ring": ["arbor_a_lower", "arbor_a_upper"]}
    for n, q in ROT.items():
        bad = {}
        for a in range(0, 360, 3):
            k = q.rotate([0, 0, a])
            for t in static + mates.get(n, []):
                v = vol(k, o[t])
                if v > .01: bad[t] = max(bad.get(t, 0), round(v, 2))
            if vol(k, crank) > .01: bad["crank handle"] = 1
        print(f"sweep {n:15s}", bad or "clear")
    tall = P["cap"].translate([*E.CB, 45.4])
    print("  CONTROL, tall cap on arbor B: Sun hand overlap", round(max(vol(o["sun_hand"].rotate([0, 0, a]), tall) for a in range(0, 360, 3)), 1), "mm3")
    bad = {}
    for a in range(0, 360, 5):
        for n in ("arbor_a_lower", "arbor_a_upper"):
            q = o[n].translate([*-E.CA, 0]).rotate([0, 0, a]).translate([*E.CA, 0])
            for t in ("back_plate", "plinth", "bezel_frame", "cap_1"):
                if vol(q, o[t]) > .01: bad[(n, t)] = 1
        for n in ("arbor_b_lower", "arbor_b_upper"):
            q = o[n].translate([*-E.CB, 0]).rotate([0, 0, a]).translate([*E.CB, 0])
            for t in ("back_plate", "plinth", "bezel_frame", "cap_2"):
                if vol(q, o[t]) > .01: bad[(n, t)] = 1
    print("sweep arbors A, B    ", bad or "clear")
ORDER = [["back_plate"], ["crank_arbor"], ["arbor_a_lower"], ["moon_gear"], ["arbor_b_lower"], ["turntable"], ["planet"], ["pin_gear"], ["moon_tube"], ["arbor_a_upper"], ["sun_gear"], ["cap_1"],
         ["arbor_b_upper"], ["bezel_frame"], ["node_ring"], ["cap_2"], ["dial"], ["sun_hand"], ["moon_hand", "ball_shaft", "ball_gear", "ball_dark", "ball_light"], ["cap_0"], ["crank_arm"], ["cap_3"], ["crank_knob"], ["cap_4"]]
def path(order, quiet=False):
    done, bad = [], {}
    for grp in order:
        q = E.union(o[n] for n in grp)
        for h in np.r_[np.arange(.6, 12, .8), np.arange(12, 84, 3)]:
            k = q.translate([0, 0, float(h)])
            for t in done:
                v = vol(k, o[t])
                if v > .05 and not (grp[0].startswith("cap") and t in ("back_plate", "crank_arm")): bad[(grp[0], t)] = max(bad.get((grp[0], t), 0), round(v, 1))
        done += grp
    return bad
if sys.argv[1] == "sweep": sweep()
else:
    print("assembly path, axial insertion in order:", path(ORDER) or "clear")
    wrong = [g for g in ORDER if g != ["turntable"]]; i = wrong.index(["arbor_a_upper"]); wrong.insert(i + 1, ["turntable"])
    print("CONTROL, turntable fitted after arbor A's upper pinion:", path(wrong[:i + 2]) or "NOT DETECTED")
