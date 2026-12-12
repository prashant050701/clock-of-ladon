import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import rv_model as rv
import timing_fit as et

HERE = Path(__file__).parent
D = rv.load_data()
Z = np.eye(len(et.SECTORS))[et.SG]
RT = D["time"] - 2457000
TP0 = 4150.0
LIGHT_MIN = rv.AU_M / 299792458 / 60
GT, GV, GE = np.loadtxt(HERE / "data" / "rv_gaia_dr4.csv", delimiter=",", skiprows=1).T
GT = GT - 2457000
P1 = 2.527862223279116
I2_MU, I2_SD = 97.195, 0.488
I1_MU, I1_SD = 83.23, 0.6
MA_MU, MA_UP, MA_LO = 1.69, .06, .07
GRID = np.arange(0, 360, 5)
BOUNDS = ([(-7.6, 8.4), (-8, 8), (.001, .90), (-7, 7), (np.log(2), np.log(150))] + [(-10, np.log(5))] * 3
          + [(-8, 10), (-7, 7)] + [(-7, np.log(72))] * 3 + [(-60, 40), (-10, np.log(5))])


def anomaly(t, period, tp, e):
    mean = 2*np.pi*(t-tp)/period
    mean = mean - 2*np.pi*np.floor((mean.real+np.pi)/(2*np.pi))
    E = np.where(mean.real >= 0, np.pi, -np.pi) + 0*mean
    for _ in range(16):
        step = (E-e*np.sin(E)-mean)/(1-e*np.cos(E))
        E = E-step
        if np.max(np.abs(step)) < 1e-13:
            break
    return E


def gls(y, X, var, group, shared):
    weighted = group/var[:, None]
    denom = 1 + shared**2*weighted.sum(axis=0)
    def inv(a):
        return a/var[:, None] - weighted @ ((shared**2/denom)[:, None]*(weighted.T@a))
    beta = np.linalg.solve(X.T@inv(X), X.T@inv(y[:, None]))
    residual = y-(X@beta).ravel()
    nll = .5*(residual@inv(residual[:, None]).ravel()+np.log(var).sum()
              + np.log(denom).sum()+len(y)*np.log(2*np.pi))
    return nll, beta.ravel(), residual


def rv_signal(t, p, tp, e, w, K):
    E = anomaly(t, p, tp, e)
    return K*((1-e**2)*np.cos(w)*np.cos(E)-np.sqrt(1-e**2)*np.sin(w)*np.sin(E))/(1-e*np.cos(E))


def pair(p, e, K, ma, inc):
    fm = rv.FMASS_FACTOR*p*K**3*(1-e**2)**1.5
    f = fm/np.sin(inc*np.pi/180)**3
    mb = f+ma+(f*ma**2)**(1/3)
    for _ in range(12):
        mb -= (mb**3/(ma+mb)**2-f)/(mb**2*(3*ma+mb)/(ma+mb)**3)
    return mb, rv.ASINI_FACTOR*p*K*np.sqrt(1-e**2)*ma/mb*LIGHT_MIN


def ltte(t, p, tp, e, w, scale):
    E = anomaly(t, p, tp, e)
    return -scale*(np.sin(w)*(np.cos(E)-e)+np.cos(w)*np.sqrt(1-e**2)*np.sin(E))


def orbit(x):
    return 418 + 5 * x[0], TP0 + 30 * x[1], x[2], x[3], np.exp(x[4])


def pst1_score(x):
    p, tp, e, w, K = orbit(x)
    white0, white1, night = np.exp(x[5:8])
    r = gls(D["velocity"] - rv_signal(RT, p, tp, e, w, K), np.ones((len(RT), 1)),
            np.where(D["batch"], white1**2, white0**2), D["membership"], night)
    return r[0] + sum(.5*np.exp(2*x[5:8])-x[5:8]) - x[4], r


def gaia_score(x8, gx):
    var = GE ** 2 + np.exp(2 * gx[1])
    r = GV - gx[0] - rv_signal(GT, *orbit(x8))
    return 0.5 * np.sum(r ** 2 / var + np.log(2 * np.pi * var)) + 0.5 * np.exp(2 * gx[1]) - gx[1], r


def time_score(x):
    p, tp, e = 418+5*x[0], TP0+30*x[1], x[2]
    noise = np.exp(x[3:])
    E = anomaly(et.T, p, tp, e)
    t = gls(et.Y, np.column_stack([et.FIXED, np.cos(E), np.sin(E)]), et.ERR**2+noise[et.SP]**2, Z, noise[2])
    return t[0]+sum(.5*(noise/5)**2-x[3:])


def geometry(i1, i2, dom, w):
    h1 = np.array([0.0, -np.sin(i1), np.cos(i1)])
    h2 = np.array([np.sin(i2) * np.sin(dom), -np.sin(i2) * np.cos(dom), np.cos(i2)])
    p2 = np.array([np.cos(dom) * np.cos(w) - np.sin(dom) * np.sin(w) * np.cos(i2),
                   np.sin(dom) * np.cos(w) + np.cos(dom) * np.sin(w) * np.cos(i2),
                   np.sin(w) * np.sin(i2)])
    n = np.cross(h1, h2)
    c, s = n @ p2, h2 @ np.cross(n, p2)
    return h1 @ h2, (c * c - s * s) / (c * c + s * s), 2 * c * s / (c * c + s * s)


def dyn_min(t, p, tp, e, ratio, cim, c2g, s2g):
    E = anomaly(t, p, tp, e)
    b = e / (1 + np.sqrt(1 - e * e))
    v = E + 2 * np.arctan(b * np.sin(E) / (1 - b * np.cos(E)))
    M = v - (E - e * np.sin(E)) + e * np.sin(v)
    sv = lambda a: np.sin(a) * c2g + np.cos(a) * s2g
    S = sv(2 * v) + e * (sv(v) + sv(3 * v) / 3)
    s2 = 1 - cim * cim
    pref = 3 / (4 * np.pi) * ratio * P1 ** 2 / p * (1 - e * e) ** -1.5 * 1440
    return pref * ((2 / 3 - s2) * M + 0.5 * s2 * S)


def parts(x, model, i1_mu):
    i1 = i1_mu + I1_SD * x[16]
    score = pst1_score(x[:8])[0] + gaia_score(x[:8], x[13:15])[0]
    p, tp, e, w, K = orbit(x)
    ma, inc = 1.75 + .1 * x[8], I2_MU + I2_SD * x[9]
    mb, scale = pair(p, e, K, ma, inc)
    lt = ltte(et.T, p, tp, e, w, scale)
    dyn = 0 * lt
    if model == "dyn":
        dyn = dyn_min(et.T, p, tp, e, ma / (ma + mb), *geometry(i1 * np.pi / 180, inc * np.pi / 180, x[15], w))
    noise = np.exp(x[10:13])
    t = gls(et.Y - lt - dyn, et.FIXED, et.ERR ** 2 + noise[et.SP] ** 2, Z, noise[2])
    prior = (np.sum(.5 * (noise / 5) ** 2 - x[10:13]) + .5 * x[9] ** 2 + .5 * x[16] ** 2
             + .5 * ((ma - MA_MU) / (MA_UP if ma.real > MA_MU else MA_LO)) ** 2)
    return score + t[0] + prior, t, lt, dyn


def fit_rv(seed):
    b = BOUNDS[:8] + BOUNDS[-2:]
    r = minimize(lambda z: pst1_score(z[:8])[0] + gaia_score(z[:8], z[8:])[0], seed, jac="cs",
                 method="L-BFGS-B", bounds=b, options=dict(maxiter=3000, maxls=50, ftol=2e-14, gtol=1e-5))
    return dict(x=r.x.tolist(), score=float(r.fun), success=bool(r.success))


def fit_time(seed):
    b = BOUNDS[:3] + [(-7, np.log(72))] * 3
    r = minimize(time_score, seed, jac="cs", method="L-BFGS-B", bounds=b,
                 options=dict(maxiter=1800, maxls=50, ftol=2e-14, gtol=1e-5))
    return dict(x=r.x.tolist(), score=float(r.fun), success=bool(r.success))


def task(item):
    tag, model, i1_mu, dom, x0 = item
    x0 = np.array(x0, float)
    x0[15] = dom
    r = minimize(lambda z: parts(z, model, i1_mu)[0], x0, jac="cs", method="L-BFGS-B",
                 bounds=BOUNDS + [(dom, dom), (-5, 5)],
                 options=dict(maxiter=5000, maxfun=50000, maxls=50, ftol=2e-14, gtol=1e-6))
    return dict(tag=tag, model=model, i1_mu=i1_mu, dOmega_deg=float(np.degrees(dom)), x=r.x.tolist(), score=float(r.fun))


def summary(row, sep):
    x = np.array(row["x"])
    sc, t, lt, dyn = parts(x, row["model"], row["i1_mu"])
    p, tp, e, w, K = orbit(x)
    ma, inc, i1 = 1.75 + .1 * x[8], I2_MU + I2_SD * x[9], row["i1_mu"] + I1_SD * x[16]
    mb, _ = pair(p, e, K, ma, inc)
    cim, c2g, s2g = geometry(np.radians(i1), np.radians(inc), x[15], w)
    return dict(row, score=sc, minus_separate=sc - sep, P2=p, Tp=tp, e=e, omega_A_deg=float(np.degrees(w)), K=K,
                M_A=ma, M_B=mb, i2=inc, i1=i1, i_mut_deg=float(np.degrees(np.arccos(cim))),
                dyn_ptp_min=float(np.ptp(dyn)), ltte_ptp_min=float(np.ptp(lt)), timing_noise_min=np.exp(x[10:13]).tolist())


def implied_omega(x):
    p, tp, e, w, K = orbit(x)
    E = anomaly(et.T, p, tp, e)
    X = np.column_stack([et.FIXED, np.cos(E), np.sin(E)])
    def nll(lnn):
        n = np.exp(lnn)
        r = gls(et.Y, X, et.ERR**2 + n[et.SP]**2, Z, n[2])
        return r[0] + np.sum(.5*(n/5)**2 - lnn), r
    o = min((minimize(lambda q: nll(q)[0], s, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-8, fatol=1e-10))
             for s in (np.log([2.3, 2.9, .5]), np.log([2.3, 2.9, 2.]), np.log([2.3, 2.9, 4.]))), key=lambda o: o.fun)
    a, b = nll(o.x)[1][1][-2:]
    A = np.hypot(a, b/np.sqrt(1-e**2))
    return float(np.degrees(np.arctan2(-a/A, -b/np.sqrt(1-e**2)/A))), float(np.degrees(w))


if __name__ == "__main__":
    rv_seeds = [[dp, dt, e, w, np.log(K), *np.log([.07, .15, .10]), -14.1, np.log(.2)]
                for dp, dt, e, w, K in [(0, 0, .60, -1.33, 28.5), (0, 0, .64, -1.27, 32), (-1.5, 0, .47, -1.4, 22),
                                        (.8, .6, .52, -1.1, 25), (-.2, -.5, .72, -1.5, 38), (-1.3, .7, .44, -1.38, 21.2)]]
    time_seeds = [[0, (tp-TP0)/30, .60, *np.log([2.4, 3., 2.])] for tp in [4100, 4150, 4200, 4250, 4050, 3970]]
    with ProcessPoolExecutor() as pool:
        best_rv = min((r for r in pool.map(fit_rv, rv_seeds) if r["success"]), key=lambda r: r["score"])
        best_time = min(pool.map(fit_time, time_seeds), key=lambda r: r["score"])
        sep = best_rv["score"] + best_time["score"]
        x = np.array(best_rv["x"])
        p, tp, e, w, K = orbit(x)
        base = [(p - 418) / 5, (tp - TP0) / 30, e, w, np.log(K), *x[5:8], 0., 0., *np.log([2.3, 2.9, 1.]),
                -14.1, np.log(.24), 0., 0.]
        branches = (("i1_83", I1_MU), ("i1_96", 180 - I1_MU))
        grid = [("ltte_only", "ltte", I1_MU, 0., base)]
        grid += [(f"{br}_{d}", "dyn", mu, np.radians(d), base) for br, mu in branches for d in GRID]
        best = {r["tag"]: r for r in pool.map(task, grid)}
        again = [(f"{br}_{d}", "dyn", mu, np.radians(d), best[f"{br}_{nb}"]["x"])
                 for br, mu in branches for j, d in enumerate(GRID) for nb in (GRID[j - 1], GRID[(j + 1) % len(GRID)])]
        for r in pool.map(task, again):
            if r["score"] < best[r["tag"]]["score"]:
                best[r["tag"]] = r
    out = dict(rv=dict(best_rv, period_d=p, tp_BTJD=tp, e=e, omega_A_rad=w, K_kms=K,
                       rv_noise_kms=np.exp(x[5:8]).tolist(), gaia_offset_kms=x[8], gaia_jitter_kms=float(np.exp(x[9]))),
               time=best_time, separate_score=sep, ltte_only=summary(best["ltte_only"], sep))
    for br, _ in branches:
        out[f"profile_{br}"] = [summary(best[f"{br}_{d}"], sep) for d in GRID]
        out[f"best_{br}"] = min(out[f"profile_{br}"], key=lambda s: s["score"])
    out["implied_omega_A_deg"], out["rv_omega_A_deg"] = implied_omega(x)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "ltte.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    print("separate %.3f, light travel only %+.2f, implied omega %.1f (RV %.1f)"
          % (sep, out["ltte_only"]["minus_separate"], out["implied_omega_A_deg"], out["rv_omega_A_deg"]))
    for br, _ in branches:
        b = out[f"best_{br}"]
        print(br, "Delta %.2f at dOmega %.0f, i_mut %.1f, dyn ptp %.2f, ltte ptp %.2f, M_A %.3f, M_B %.3f"
              % (b["minus_separate"], b["dOmega_deg"], b["i_mut_deg"], b["dyn_ptp_min"], b["ltte_ptp_min"], b["M_A"], b["M_B"]))
