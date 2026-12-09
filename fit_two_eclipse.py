import functools
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import emcee
import numpy as np
from batman import _quadratic_ld
from scipy.optimize import differential_evolution, minimize

import stellar as st

HERE = Path(__file__).parent
RES = HERE / "results"
P1 = 2.527862223279116
LD_F = (0.29668012, 0.23714037)
LD_M = (0.30, 0.30)
BETA_G = (0.0744, 0.0053)
T_GIANT, LOGG_GIANT = 4634., 2.54
T1_ASSUMED = 6800.
TSYS = 8.7685
NAMES = ["f", "r1", "k", "b", "J", "t0_min", "ds_min"]
BOUNDS = [(0.002, 0.5), (0.02, 0.45), (0.1, 1.2), (0.0, 2.2), (0.0, 2.0), (-30, 30), (-40, 40)]

D = np.load(RES / "profiles.npz")
CENT = D["centers_d"]
SUB = (np.linspace(-.5, .5, 9)[:, None] * 0.005 + np.linspace(-.5, .5, 3)[None, :] * 200 / 86400).ravel()
TT = CENT[:, None] + SUB[None, :]
CI = {e: np.linalg.inv(D["cov_event"] / int(D[f"n_{e}"])) for e in ("primary", "secondary")}


def S(band, T, logg):
    T = np.atleast_1d(np.asarray(T, float))
    pts = np.column_stack([np.zeros_like(T), T, np.full_like(T, logg), np.full_like(T, st.AV)])
    return T ** 4 * 10 ** (0.4 * st.BC[band](pts))


T2_GRID = np.linspace(3000, 7500, 451)
S2 = {b: S(b, T2_GRID, 4.7) for b in ("G", "TESS")}
GIANT_GT = float(S("G", T_GIANT, LOGG_GIANT)[0] / S("TESS", T_GIANT, LOGG_GIANT)[0])


@functools.lru_cache(maxsize=None)
def star1(T1):
    return float(S("G", T1, 4.2)[0]), float(S("TESS", T1, 4.2)[0])


def pair_colour(J, k, T1):
    g1, t1 = star1(T1)
    T2 = np.interp(J, S2["TESS"] / t1, T2_GRID)
    g2, t2 = np.interp(T2, T2_GRID, S2["G"]), np.interp(T2, T2_GRID, S2["TESS"])
    return float((g1 + k * k * g2) / (t1 + k * k * t2) / GIANT_GT), float(T2)


def blocked(z, p, u):
    out = np.zeros_like(z)
    m = z < 1 + p
    if m.any():
        out[m] = 1 - _quadratic_ld._quadratic_ld(np.ascontiguousarray(z[m]), p, u[0], u[1], 1)
    return out


def model(th, ld_m=LD_M):
    f, r1, k, b, J, t0, ds = th
    cosi = b * r1
    res = []
    for shift, scale, p, u, w in ((t0, r1, k, LD_F, 1.0), (t0 + ds, k * r1, 1 / k, ld_m, k * k * J)):
        ph = 2 * np.pi * (TT - shift / 1440) / P1
        z = np.sqrt(np.sin(ph) ** 2 + (cosi * np.cos(ph)) ** 2) / scale
        res.append(-f * w / (1 + k * k * J) * blocked(z, p, u).mean(1))
    return res


def logpost(th, cfg):
    if not all(lo < v < hi for v, (lo, hi) in zip(th, BOUNDS)):
        return -np.inf
    f, r1, k, b, J = th[:5]
    if b >= 1 + k or b * r1 >= 1:
        return -np.inf
    mp_, ms_ = model(th, cfg["ld_m"])
    rp, rs = D["primary"] - mp_, D["secondary"] - ms_
    lp = -0.5 * (rp @ CI["primary"] @ rp + rs @ CI["secondary"] @ rs)
    if cfg["gaia"]:
        rG = f / (1 - f) * pair_colour(J, k, cfg["T1"])[0]
        lp += -0.5 * ((rG / (1 + rG) - BETA_G[0]) / BETA_G[1]) ** 2
    return lp


CONFIGS = {
    "lc_only": dict(gaia=False, ld_m=LD_M, T1=T1_ASSUMED),
    "lc+gaia": dict(gaia=True, ld_m=LD_M, T1=T1_ASSUMED),
    "lc+gaia_ldM_low": dict(gaia=True, ld_m=(0.15, 0.25), T1=T1_ASSUMED),
    "lc+gaia_ldM_high": dict(gaia=True, ld_m=(0.50, 0.25), T1=T1_ASSUMED),
    "lc+gaia_T1_6300": dict(gaia=True, ld_m=LD_M, T1=6300.),
    "lc+gaia_T1_7300": dict(gaia=True, ld_m=LD_M, T1=7300.),
}
NW, NSTEP, BURN = 40, 30000, 6000
STARTS = [np.array([0.07, 0.17, 0.30, 0.70, 0.09, -6., -5.]), np.array([0.05, 0.15, 0.30, 0.75, 0.09, -6., -5.]),
          np.array([0.10, 0.20, 0.30, 0.65, 0.09, -6., -5.])]


def run(name):
    cfg = CONFIGS[name]
    neg = lambda th: -logpost(th, cfg) if np.isfinite(logpost(th, cfg)) else 1e12
    de = differential_evolution(neg, BOUNDS, seed=1, popsize=25, maxiter=400, tol=1e-9, polish=True)
    cands = [minimize(neg, s, method="Nelder-Mead", options=dict(maxfev=40000, xatol=1e-8, fatol=1e-8))
             for s in [de.x] + STARTS]
    start = min(cands, key=lambda r: r.fun)
    rng = np.random.default_rng(2)
    p0 = []
    while len(p0) < NW:
        x = start.x * (1 + 1e-3 * rng.standard_normal(7)) + np.r_[0, 0, 0, 0, 0, .1, .1] * rng.standard_normal(7)
        if np.isfinite(logpost(x, cfg)):
            p0.append(x)
    s = emcee.EnsembleSampler(NW, 7, logpost, args=(cfg,))
    s.run_mcmc(np.array(p0), NSTEP, progress=False)
    chain = s.get_chain(discard=BURN, flat=True)
    lnp = s.get_log_prob(discard=BURN, flat=True)
    tau = s.get_autocorr_time(discard=BURN, tol=0)
    np.savez(RES / f"chain_{name}.npz", chain=chain, lnp=lnp)
    best = chain[np.argmax(lnp)]
    mp_, ms_ = model(best, cfg["ld_m"])
    rp, rs = D["primary"] - mp_, D["secondary"] - ms_
    return name, dict(config={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}, best=best.tolist(),
                      chi2_best=dict(primary=float(rp @ CI["primary"] @ rp), secondary=float(rs @ CI["secondary"] @ rs)),
                      steps_over_tau=float((NSTEP - BURN) / tau.max()),
                      q={n: [float(v) for v in np.percentile(chain[:, i], [16, 50, 84])] for i, n in enumerate(NAMES)})


if __name__ == "__main__":
    names = sys.argv[1:] or list(CONFIGS)
    with ProcessPoolExecutor(len(names), mp_context=mp.get_context("fork")) as pool:
        res = dict(pool.map(run, names))
    path = RES / "fit_two_eclipse.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(res)
    path.write_text(json.dumps(old, indent=2) + "\n")
    for n, r in res.items():
        print(n, "chi2", r["chi2_best"], {k: np.round(v, 4).tolist() for k, v in r["q"].items()})
