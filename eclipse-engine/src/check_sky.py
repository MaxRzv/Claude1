"""Mechanism output versus the PyEphem ephemeris, and eclipse-window calibration."""
import math, numpy as np, ephem
import engine as E

J = ephem.Date("2000/1/1 12:00:00")
D0 = ephem.Date(next((a for a in __import__("sys").argv if a[:2] == "20"), "2027/1/1 00:00:00")) - J
wrap = lambda x: (np.asarray(x) + 180) % 360 - 180


def true(day):
    t = ephem.Date(J + day)
    m, s = ephem.Moon(t), ephem.Sun(t)
    a, b = ephem.Ecliptic(m, epoch=t), ephem.Ecliptic(s, epoch=t)
    return math.degrees(a.lon), math.degrees(a.lat), math.degrees(b.lon)


def series(z=E.Z):
    s = E.State(D0)
    inv = lambda a: 90 - a + E.TOP
    r0 = s.pose(0)
    return s, inv


s, inv = series()
r0 = s.pose(0)
nz = None
def mech(d):
    r = s.pose(d)
    return inv(r["moon"]), inv(r["sunhand"]), inv(r["N"]), inv(r["T"]) + 180


if __name__ == "__main__":
    print("setting residuals", s.residual)
    for yrs in (1, 5, 19) if '--scan' not in __import__('sys').argv else ():
        d = np.arange(0, 365.2422 * yrs, .37)
        M = np.array([mech(x)[:2] for x in d]); T = np.array([true(D0 + x) for x in d])
        em, es = wrap(M[:, 0] - T[:, 0]), wrap(M[:, 1] - T[:, 2])
        mean = wrap(E.State(D0).L0["moon"] + E.RATE["moon"] * d - T[:, 0])
        print(f"{yrs:2d} yr: Moon hand error rms {em.std():.2f} max {abs(em).max():.2f} deg | uniform hand would be rms {mean.std():.2f} max {abs(mean).max():.2f} | Sun max {abs(es).max():.2f}")
    a, b = mech(0), mech(365.2422 * 10)
    for i, n in ((2, "node"), (3, "perigee")):
        k = "node" if i == 2 else "peri"
        # unwrapped slope from small step
        q = (wrap(mech(1.0)[i] - mech(0)[i]))
        print(n, "rate", round(float(q), 6), "want", E.RATE[k])
    # eclipses: true list from ephemeris vs machine windows
    def syzygies(f, target, d0, d1):
        x = np.arange(d0, d1, .5); y = wrap(np.array([f(t) for t in x]) - target)
        o = []
        for i in np.where((y[:-1] < 0) & (y[1:] >= 0) & (y[1:] - y[:-1] < 90))[0]:
            lo, hi = x[i], x[i + 1]
            for _ in range(30):
                m = (lo + hi) / 2
                if wrap(f(m) - target) < 0: lo = m
                else: hi = m
            o.append(lo)
        return np.array(o)
    span = 365.2422 * 14
    fm = lambda d: mech(d)[0] - mech(d)[1]
    ft = lambda d: (lambda t: t[0] - t[2])(true(D0 + d))
    def is_ecl(d, solar):
        """Geometric test about conjunction: minimum centre distance as seen from the Earth's centre."""
        best = 9
        for h in np.arange(-.12, .121, .004):
            t = ephem.Date(J + D0 + d + h); m, sn = ephem.Moon(t), ephem.Sun(t)
            lm = ephem.Ecliptic(m, epoch=t); ls = ephem.Ecliptic(sn, epoch=t)
            dl = wrap(math.degrees(lm.lon - ls.lon) - (0 if solar else 180)); sep = math.hypot(dl * math.cos(lm.lat), math.degrees(lm.lat))
            pm = math.degrees(math.asin(6378.14 / (m.earth_distance * 149597870.7))); sm, ss = m.radius, sn.radius
            sm, ss = math.degrees(sm), math.degrees(ss)
            if solar: lim = pm - .0024 + sm + ss          # penumbra touches the Earth
            else: lim = 1.0 * (.99834 * pm + .0024 - ss) * 1.02 + sm      # Moon touches the umbra
            best = min(best, sep - lim)
        return best < 0
    for solar, tgt in ((True, 0), (False, 180)):
        tr, me = syzygies(ft, tgt, 0, span), syzygies(fm, tgt, 0, span)
        rows = []
        for t in tr:
            j = me[np.argmin(abs(me - t))]
            sun, node = mech(j)[1], mech(j)[2]
            u = abs((sun - node + 90) % 180 - 90)
            rows.append((t, (j - t) * 24, u, is_ecl(t, solar)))
        rows = np.array(rows, float); e = rows[:, 3] > 0
        print("SOLAR" if solar else "LUNAR (umbral)", "events", int(e.sum()), "| machine timing error h: rms %.1f max %.1f" % (rows[:, 1].std(), abs(rows[:, 1]).max()),
              "| hand-to-node: eclipses up to %.1f, non-eclipses down to %.1f" % (rows[e, 2].max(), rows[~e, 2].min()))
        w = E.SOLAR if solar else E.LUNAR
        print("   window +-%g: caught %d of %d, false alarms %d of %d" % (w, (rows[e, 2] <= w).sum(), e.sum(), (rows[~e, 2] <= w).sum(), (~e).sum()))
        for w2 in np.arange(9, 18.1, .5):
            if '--scan' in __import__('sys').argv: print("      +-%4.1f missed %d false %d" % (w2, (rows[e, 2] > w2).sum(), (rows[~e, 2] <= w2).sum()))
        print("   ", [str(ephem.Date(J + D0 + x[0]))[:10].strip() for x in rows[e][:10]])
