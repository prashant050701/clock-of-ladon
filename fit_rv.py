import json
import sys
from pathlib import Path

import emcee
import numpy as np
from scipy.optimize import minimize

import rv_model as m

HERE = Path(__file__).parent
RES = HERE / "results"
GT, GV, GE = np.loadtxt(HERE / "data" / "rv_gaia_dr4.csv", delimiter=",", skiprows=1).T
DATA = m.load_data()
START = np.array([417.9442699055774, 2.7509217908680763, 0.23844328856269542, -0.7627874591988646,
                  3.4619425005255686, -13.427879285835775, -2.602198751925157, -1.9673755509069988,
                  -2.882446672941795])


def gaia_ll(orbit_g, d, lnj):
    var = GE[None, :] ** 2 + np.exp(2 * lnj)[:, None]
    r = GV[None, :] - d[:, None] - orbit_g
    return -0.5 * np.sum(r ** 2 / var + np.log(2 * np.pi * var), axis=1)


def jit_prior(lnj):
    ok = (lnj > np.log(1e-5)) & (lnj < np.log(5))
    return np.where(ok, lnj - 0.5 * np.exp(2 * lnj), -np.inf)


def logp(theta, mode):
    x = np.atleast_2d(theta)
    if mode == "gaia_only":
        full = np.column_stack([x[:, :6], np.full((len(x), 3), -2.0)])
        out = m.log_prior(full) - np.sum(-2.0 - 0.5 * np.exp(-4.0) * np.ones((1, 3))) + jit_prior(x[:, 6])
        good = np.isfinite(out)
        out[good] += gaia_ll(m.orbit(x[good, :6], GT), np.zeros(good.sum()), x[good, 6])
        return out
    out = m.log_prior(x[:, :9])
    if mode == "combined":
        out = out + np.where(np.abs(x[:, 9]) < 100, 0, -np.inf) + jit_prior(x[:, 10])
    good = np.isfinite(out)
    if np.any(good):
        out[good] += m.log_likelihood(x[good, :9], DATA)
        if mode == "combined":
            out[good] += gaia_ll(m.orbit(x[good, :9], GT), x[good, 9], x[good, 10])
    return out


def start_for(mode):
    p = START
    if mode == "pst1_only":
        return p
    if mode == "gaia_only":
        return np.r_[p[:5], np.mean(GV) - np.mean(m.orbit(p, GT)) + p[5], np.log(0.3)]
    return np.r_[p, np.mean(GV - m.orbit(p, GT)[0]), np.log(0.3)]


def best_map(mode, rng, n=40):
    s0, best = start_for(mode), None
    scale = np.r_[[6, .4, .2, .2, .3, 3], np.full(len(s0) - 6, .5)]
    for i in range(n):
        s = s0 + (i > 0) * rng.normal(size=len(s0)) * scale
        if not np.isfinite(logp(s, mode)[0]):
            continue
        f = lambda z: -logp(z, mode)[0] if np.isfinite(logp(z, mode)[0]) else 1e50
        r = minimize(f, s, method="Nelder-Mead", options=dict(maxiter=40000, xatol=1e-10, fatol=1e-10))
        r = minimize(f, r.x, method="Nelder-Mead", options=dict(maxiter=40000, xatol=1e-10, fatol=1e-10))
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def run(mode, nsteps=40000, burn=10000, seed=1):
    rng = np.random.default_rng(seed)
    start = best_map(mode, rng)
    nd, nw = len(start), 64
    p0 = []
    while len(p0) < nw:
        q = start + rng.normal(size=nd) * np.r_[[.2, .005, .005, .005, .01, .05], np.full(nd - 6, .05)]
        if np.isfinite(logp(q, mode)[0]):
            p0.append(q)
    s = emcee.EnsembleSampler(nw, nd, lambda z: logp(z, mode), vectorize=True,
                              moves=[(emcee.moves.DEMove(), .8), (emcee.moves.StretchMove(), .2)])
    s.run_mcmc(np.array(p0), nsteps, progress=False)
    chain = s.get_chain(discard=burn)
    tau = emcee.autocorr.integrated_time(chain, quiet=True, tol=0)
    return chain.reshape(-1, nd), s.get_log_prob(discard=burn).reshape(-1), tau, start


def phys(flat, mode):
    th = flat[:, :6] if mode == "gaia_only" else flat[:, :9]
    if mode == "gaia_only":
        th = np.column_stack([th, np.full((len(th), 3), -2.0)])
    return m.physical(th)


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    path = RES / "rv.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for mode in sys.argv[1:] or ["gaia_only", "pst1_only", "combined"]:
        flat, lp, tau, start = run(mode)
        q = np.percentile(phys(flat, mode), [16, 50, 84], axis=0)
        best = flat[np.argmax(lp)]
        res = dict(tau_max=float(np.max(tau)), steps_per_tau=float(30000 / np.max(tau)),
                   best_theta=best.tolist(), best_log_prob=float(lp.max()),
                   parameters={n: [float(v) for v in q[:, i]] for i, n in enumerate(m.PHYSICAL_NAMES)})
        if mode != "gaia_only":
            res["pst1_rms_ms"] = float(1e3 * np.sqrt(np.mean((DATA["velocity"] - m.orbit(best[:9], DATA["time"])[0]) ** 2)))
        if mode != "pst1_only":
            og = m.orbit(best[:6] if mode == "gaia_only" else best[:9], GT)[0]
            d = 0.0 if mode == "gaia_only" else best[9]
            res["gaia_rms_ms"] = float(1e3 * np.sqrt(np.mean((GV - d - og) ** 2)))
            res["gaia_jitter_p16_50_84"] = np.percentile(np.exp(flat[:, -1]), [16, 50, 84]).tolist()
        if mode == "combined":
            res["gaia_minus_pst1_offset_p16_50_84"] = np.percentile(flat[:, 9], [16, 50, 84]).tolist()
        np.savez_compressed(RES / f"samples_{mode}.npz", theta=flat[::20], log_prob=lp[::20])
        out[mode] = res
        print(mode, json.dumps(res), flush=True)
        path.write_text(json.dumps(out, indent=2) + "\n")
