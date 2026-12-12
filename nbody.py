import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rebound
from scipy.optimize import minimize

import ltte as L

et = L.et
HERE = Path(__file__).parent
C_AU_DAY = 173.144632674
AU_KM = 1.495978707e8
G_AUD = 2.9591220828559093e-04
TREF = 1680.0
F1 = 1.40 / 1.92
EP = et.data.epoch.to_numpy(int) - et.data.epoch.min()
T_FIRST = et.T[EP == 0][0]
ALPHA_MU, ALPHA_SIG = 3.0, 3.0


def _depths():
    rows = [(g.tmid.mean(), g.scale.mean(), g.scale.std() / np.sqrt(len(g)), 0)
            for _, g in et.data[et.data.author == "QLP"].groupby("sector") if len(g) >= 3]
    rows += [(r.t, r.scale, r.err, 1) for r in pd.read_csv(HERE / "data" / "depth_homogeneous.csv").itertuples()]
    t, d, e, k = map(np.array, zip(*rows))
    return t, d, np.sqrt(e ** 2 + (0.02 * d) ** 2), k.astype(int)


DT, DD, DE, DK = _depths()


def depth_loglike(shape):
    ll = 0.0
    for k in (0, 1):
        m = DK == k
        y, w, x = DD[m], 1.0 / DE[m] ** 2, shape[m]
        r0 = y - ALPHA_MU * x
        den = 1.0 / ALPHA_SIG ** 2 + np.sum(w * x * x)
        rhs = np.sum(w * x * r0)
        ll += -0.5 * (np.sum(w * r0 * r0) - rhs ** 2 / den + np.sum(np.log(DE[m] ** 2))
                      + np.log(ALPHA_SIG ** 2 * den) + m.sum() * np.log(2 * np.pi))
    return ll


def build(MA, MB, P1, T01, i1, dOm, P2, Tp2, e2, w2, i2):
    a1 = (G_AUD * MB * P1 ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
    a2 = (G_AUD * (MA + MB) * P2 ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
    sim = rebound.Simulation()
    sim.G = G_AUD
    sim.add(m=F1 * MB)
    sim.add(m=(1 - F1) * MB, a=a1, e=0.0, inc=i1, Omega=0.0, omega=0.0,
            M=np.mod(np.pi / 2 - 2 * np.pi * (T01 - TREF) / P1, 2 * np.pi))
    sim.add(m=MA, a=a2, e=e2, inc=i2, Omega=dOm, omega=w2, M=np.mod(-2 * np.pi * (Tp2 - TREF) / P2, 2 * np.pi))
    sim.move_to_com()
    sim.integrator = "ias15"
    return sim


def newton(sim, t):
    sim.integrate(t)
    a, b = sim.particles[0], sim.particles[1]
    dx, dy, dvx, dvy = a.x - b.x, a.y - b.y, a.vx - b.vx, a.vy - b.vy
    dt = -(dx * dvx + dy * dvy) / (dvx * dvx + dvy * dvy)
    sx, sy = dx + dvx * dt, dy + dvy * dt
    z = F1 * (a.z + a.vz * dt) + (1 - F1) * (b.z + b.vz * dt)
    return dt, sx * sx + sy * sy, z, b.z - a.z


def walk(th, t0, t1, t_rv):
    sim = build(*th)
    P1 = th[2]
    guess = (th[3] - TREF) + np.ceil((t0 - th[3]) / P1) * P1
    for _ in range(4):
        guess += newton(sim, guess)[0]
    out, prev = [], None
    while guess <= t1 - TREF:
        dt, s2, z, zr = newton(sim, guess)
        if zr <= 0:
            raise ValueError("walk landed on a secondary conjunction")
        a, b = sim.particles[0], sim.particles[1]
        h = np.cross([b.x - a.x, b.y - a.y, b.z - a.z], [b.vx - a.vx, b.vy - a.vy, b.vz - a.vz])
        tc = guess + dt
        out.append((tc - z / C_AU_DAY + TREF, np.sqrt(s2), np.degrees(np.arccos(h[2] / np.linalg.norm(h)))))
        guess = 2 * tc - prev if prev is not None else tc + P1
        prev = tc
    rv = np.empty(len(t_rv))
    for k in np.argsort(t_rv):
        sim.integrate(t_rv[k] - TREF)
        rv[k] = -sim.particles[2].vz * AU_KM / 86400.0
    return (*np.array(out).T, rv)


def gaia_rv(th):
    out = np.empty(len(L.GT))
    for sel in (L.GT < TREF, L.GT >= TREF):
        sim = build(*th)
        k = np.where(sel)[0]
        for j in k[np.argsort(np.abs(L.GT[k] - TREF))]:
            sim.integrate(L.GT[j] - TREF)
            out[j] = -sim.particles[2].vz * AU_KM / 86400.0
    return out


def theta(q, i1):
    p, tp, e, w, K = L.orbit(q)
    ma, inc = 1.75 + .1 * q[5], L.I2_MU + L.I2_SD * q[6]
    mb, _ = L.pair(p, e, K, ma, inc)
    return [ma, mb, L.P1, T_FIRST, np.radians(i1), q[7], p, tp, e, w + np.pi, np.radians(inc)]


def forward(th):
    t_all, _, _, rv_p = walk(th, et.T.min() - 3.0, et.T.max() + 3.0, L.RT)
    idx = EP + int(np.argmin(np.abs(t_all - T_FIRST)))
    if idx.max() >= len(t_all):
        raise IndexError("conjunction walk too short")
    return t_all[idx], rv_p, gaia_rv(th)


def profile(fun, x0):
    return minimize(fun, x0, method="L-BFGS-B", bounds=[(-12, 6)] * len(x0) if len(x0) == 3 else
                    [(-60, 40), (-12, np.log(5))], options=dict(maxiter=500))


def score(q, i1, full=False):
    ma, inc = 1.75 + .1 * q[5], L.I2_MU + L.I2_SD * q[6]
    if not (.001 < q[2] < .9 and 1.0 < ma < 2.6 and 90 < inc < 180):
        return 1e9
    try:
        t_mod, rv_p, rv_g = forward(theta(q, i1))
    except (IndexError, ValueError, FloatingPointError):
        return 1e9
    y_t = (et.T - t_mod) * 1440
    def f_t(z):
        n = np.exp(z)
        return L.gls(y_t, et.FIXED, et.ERR ** 2 + n[et.SP] ** 2, L.Z, n[2])[0] + np.sum(.5 * (n / 5) ** 2 - z)
    def f_r(z):
        w0, w1, nt = np.exp(z)
        return L.gls(L.D["velocity"] - rv_p, np.ones((len(L.RT), 1)), np.where(L.D["batch"], w1 ** 2, w0 ** 2),
                     L.D["membership"], nt)[0] + np.sum(.5 * np.exp(2 * z) - z)
    def f_g(z):
        var = L.GE ** 2 + np.exp(2 * z[1]); r = L.GV - z[0] - rv_g
        return .5 * np.sum(r ** 2 / var + np.log(2 * np.pi * var)) + .5 * np.exp(2 * z[1]) - z[1]
    ot = profile(f_t, np.log([2.3, 2.9, 1.]))
    orr = profile(f_r, np.log([.07, .15, .10]))
    og = profile(f_g, np.array([np.mean(L.GV - rv_g), np.log(.24)]))
    prior = .5 * q[6] ** 2 + .5 * ((ma - L.MA_MU) / (L.MA_UP if ma > L.MA_MU else L.MA_LO)) ** 2 - q[4]
    total = ot.fun + orr.fun + og.fun + prior
    if not full:
        return total
    th = theta(q, i1)
    return dict(score=total, timing_nll=ot.fun, pst1_nll=orr.fun, gaia_nll=og.fun, prior=prior,
                timing_noise_min=np.exp(ot.x).tolist(), rv_noise_kms=np.exp(orr.x).tolist(),
                gaia_offset_jitter=[og.x[0], float(np.exp(og.x[1]))], M_A=th[0], M_B=th[1], i2_deg=inc, i1_deg=i1,
                omega_A_deg=float(np.degrees(q[3])), K_kms=float(np.exp(q[4])), dOmega_deg=float(np.degrees(q[7]) % 360),
                i_mut_deg=float(np.degrees(np.arccos(L.geometry(np.radians(i1), np.radians(inc), q[7], q[3] + np.pi)[0]))))


def nm(item):
    i1, q0 = item
    q0 = np.asarray(q0)
    step = np.array([.02, .02, .005, .01, .005, .5, .5, .2])
    best = None
    for _ in range(3):
        sim = np.vstack([q0] + [q0 + np.eye(8)[k] * step[k] for k in range(8)])
        r = minimize(score, q0, args=(i1,), method="Nelder-Mead",
                     options=dict(initial_simplex=sim, maxfev=2500, xatol=1e-5, fatol=1e-4, adaptive=True))
        if best is not None and best.fun - r.fun < 0.01:
            best = r if r.fun < best.fun else best
            break
        best, q0 = r, r.x
    return dict(i1=i1, q=best.x.tolist(), score=float(best.fun))


def i1_prior(i1, mu):
    return .5 * ((i1 - mu) / L.I1_SD) ** 2


def to_q(x):
    return np.r_[x[:5], x[8], x[9], x[15]]


if __name__ == "__main__":
    lt = json.loads((HERE / "results" / "ltte.json").read_text())
    starts = []
    for name, br in (("prograde", "i1_96"), ("retrograde", "i1_83")):
        b = lt[f"best_{br}"]
        q = to_q(np.array(b["x"]))
        starts += [(name, b["i1"], b["i1_mu"], np.r_[q[:7], q[7] + np.radians(d)]) for d in (0., -5., 5.)]
    with ProcessPoolExecutor(len(starts)) as pool:
        res = list(pool.map(nm, [(i1, q0) for _, i1, _, q0 in starts]))
    out = {}
    for name in ("prograde", "retrograde"):
        rows = [(r, mu) for (n, _, mu, _), r in zip(starts, res) if n == name]
        best, mu = min(rows, key=lambda r: r[0]["score"])
        full = score(np.array(best["q"]), best["i1"], full=True)
        full["score"] += i1_prior(best["i1"], mu)
        full["minus_separate"] = full["score"] - lt["separate_score"]
        out[name] = dict(best=full, starts=[r for r, _ in rows])
        print(name, "Delta %.2f, i_mut %.1f, dOmega %.1f" % (full["minus_separate"], full["i_mut_deg"], full["dOmega_deg"]))
    (HERE / "results" / "nbody.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
