import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import emcee
import numpy as np

import ltte as L
import nbody as nb

et = L.et
HERE = Path(__file__).parent
RES = HERE / "results"
D = L.D
MU_P, MU_R = 180 - L.I1_MU, L.I1_MU
MODES = {"P1": (MU_P, 0.), "R1": (MU_R, np.pi), "P2": (MU_R, 0.), "R2": (MU_P, np.pi)}
NW, NDIM, CAP = 48, 17, 30000
BLOBS = [("dlnl_depth", float), ("M_B", float), ("i_mut", float), ("max_rel_depth", float), ("di1", float)]
NAN5 = (np.nan,) * 5


def _depth_grid():
    import fit_two_eclipse as F
    fit = json.loads((RES / "fit_two_eclipse.json").read_text())["lc+gaia"]
    th0, ld = np.array(fit["best"]), tuple(fit["config"]["ld_m"])
    m0 = F.model(th0, ld)[0]
    bg = np.linspace(0., 1.45, 1451)
    sg = np.array([F.model(np.r_[th0[:3], b, th0[4:]], ld)[0] @ m0 / (m0 @ m0) for b in bg])
    return th0[3], bg, sg, F.D["primary_meta"][:, 2]


B_FIT, BG, SG, EV = _depth_grid()
LL_FLAT = nb.depth_loglike(np.ones(len(nb.DT)))


def bounds(dom_c):
    lo = np.array([b[0] for b in L.BOUNDS] + [dom_c - np.pi / 2, -5.])
    hi = np.array([b[1] for b in L.BOUNDS] + [dom_c + np.pi / 2, 5.])
    return lo, hi


def lnpost(x, mu, lo, hi):
    if np.any(x <= lo) or np.any(x >= hi):
        return (-np.inf, *NAN5)
    p, tp, e, w, K = L.orbit(x)
    ma, inc, i1 = 1.75 + .1 * x[8], L.I2_MU + L.I2_SD * x[9], mu + L.I1_SD * x[16]
    if not (1.0 < ma < 2.6 and 90 < inc < 180):
        return (-np.inf, *NAN5)
    th = nb.theta(nb.to_q(x), i1)
    try:
        t_all, sep, inc1, rv_p = nb.walk(th, et.T.min() - 3.0, et.T.max() + 3.0, L.RT)
        idx = nb.EP + int(np.argmin(np.abs(t_all - nb.T_FIRST)))
        if idx.max() >= len(t_all):
            raise IndexError
        rv_g = nb.gaia_rv(th)
    except (IndexError, ValueError, FloatingPointError):
        return (-np.inf, *NAN5)
    n = np.exp(x[10:13])
    s_t = L.gls((et.T - t_all[idx]) * 1440, et.FIXED, et.ERR ** 2 + n[et.SP] ** 2, L.Z, n[2])[0] + np.sum(.5 * (n / 5) ** 2 - x[10:13])
    w0, w1, nt = np.exp(x[5:8])
    s_r = L.gls(D["velocity"] - rv_p, np.ones((len(L.RT), 1)), np.where(D["batch"], w1 ** 2, w0 ** 2),
                D["membership"], nt)[0] + np.sum(.5 * np.exp(2 * x[5:8]) - x[5:8])
    var = L.GE ** 2 + np.exp(2 * x[14])
    s_g = .5 * np.sum((L.GV - x[13] - rv_g) ** 2 / var + np.log(2 * np.pi * var)) + .5 * np.exp(2 * x[14]) - x[14]
    prior = .5 * x[9] ** 2 + .5 * ((ma - L.MA_MU) / (L.MA_UP if ma > L.MA_MU else L.MA_LO)) ** 2 - x[4] + .5 * x[16] ** 2
    lp = -(s_t + s_r + s_g + prior)
    b_t = B_FIT * sep / sep[np.searchsorted(t_all, EV - 1.0)].mean()
    s_dt = np.interp(np.interp(nb.DT, t_all, b_t), BG, SG)
    mb = L.pair(p, e, K, ma, inc)[0]
    cim = L.geometry(np.radians(i1), np.radians(inc), x[15], w)[0]
    return (lp, nb.depth_loglike(s_dt) - LL_FLAT, mb, np.degrees(np.arccos(cim)),
            np.max(np.abs(s_dt / s_dt.mean() - 1)), inc1[-1] - inc1[0])


def to_x(q, i1, mu, full):
    return np.r_[q[:5], np.log(full["rv_noise_kms"]), q[5], q[6], np.log(full["timing_noise_min"]),
                 full["gaia_offset_jitter"][0], np.log(full["gaia_offset_jitter"][1]), q[7], (i1 - mu) / L.I1_SD]


def prep():
    r = json.loads((RES / "nbody.json").read_text())
    sep = json.loads((RES / "ltte.json").read_text())["separate_score"]
    q = {k: np.array(min(r[n]["starts"], key=lambda s: s["score"])["q"]) for k, n in (("P1", "prograde"), ("R1", "retrograde"))}
    i1 = {"P1": r["prograde"]["best"]["i1_deg"], "R1": r["retrograde"]["best"]["i1_deg"]}
    with get_context("fork").Pool(2) as pool:
        res = pool.map(nb.nm, [(MU_R, np.r_[q["P1"][:7], 0.]), (MU_P, np.r_[q["R1"][:7], np.pi])])
    for k, s in zip(("P2", "R2"), res):
        q[k], i1[k] = np.array(s["q"]), s["i1"]
    out = {}
    for k, (mu, c) in MODES.items():
        lo, hi = bounds(c)
        qk = q[k].copy()
        qk[7] = (qk[7] - c + np.pi) % (2 * np.pi) + c - np.pi
        full = nb.score(qk, i1[k], full=True)
        x0 = to_x(qk, i1[k], mu, full)
        ref = full["score"] + nb.i1_prior(i1[k], mu)
        out[k] = dict(x0=x0.tolist(), score=ref, minus_separate=ref - sep, lnpost_plus_score=float(lnpost(x0, mu, lo, hi)[0] + ref))
        print(k, out[k]["minus_separate"], out[k]["lnpost_plus_score"], flush=True)
    (RES / "joint_start.json").write_text(json.dumps(out, indent=2) + "\n")


def run(mode, nproc=3):
    st = json.loads((RES / "joint_start.json").read_text())[mode]
    mu, c = MODES[mode]
    lo, hi = bounds(c)
    path = RES / f"joint_{mode}.h5"
    new = not path.exists()
    backend = emcee.backends.HDFBackend(str(path))
    p0 = None
    if new or backend.iteration == 0:
        backend.reset(NW, NDIM)
        p0 = np.array(st["x0"]) + 1e-3 * np.random.default_rng(1).standard_normal((NW, NDIM))
    with get_context("fork").Pool(nproc) as pool:
        s = emcee.EnsembleSampler(NW, NDIM, lnpost, args=(mu, lo, hi), pool=pool, backend=backend, blobs_dtype=BLOBS,
                                  moves=[(emcee.moves.DEMove(), .8), (emcee.moves.DESnookerMove(), .2)])
        old, t0 = np.inf, time.time()
        for _ in s.sample(p0, iterations=CAP - backend.iteration, progress=False):
            if s.iteration % 1000:
                continue
            tau = s.get_autocorr_time(tol=0)
            print(f"step {s.iteration} tau_max {tau.max():.0f} acc {np.mean(s.acceptance_fraction):.2f} "
                  f"{(time.time() - t0) / 3600:.1f} h", flush=True)
            if s.iteration > 50 * tau.max() and abs(old - tau.max()) / tau.max() < .02:
                break
            old = tau.max()


def wq(v, w, qs):
    o = np.argsort(v)
    cw = np.cumsum(w[o]) / w.sum()
    return [float(np.interp(q, cw, v[o])) for q in qs]


def pm(q, n):
    lo, mid, hi = q
    a, b = round(hi - mid, n), round(mid - lo, n)
    return f"{mid:.{n}f}\\pm{a:.{n}f}" if a == b else f"{mid:.{n}f}^{{+{a:.{n}f}}}_{{-{b:.{n}f}}}"


def load(mode):
    mu = MODES[mode][0]
    b = emcee.backends.HDFBackend(str(RES / f"joint_{mode}.h5"), read_only=True)
    tau = b.get_autocorr_time(tol=0)
    dis, thin = int(2 * tau.max()), max(1, int(.5 * tau.min()))
    x = b.get_chain(discard=dis, thin=thin, flat=True)
    bl = b.get_blobs(discard=dis, thin=thin, flat=True)
    lp = b.get_log_prob(discard=dis, thin=thin, flat=True)
    par = dict(P2_d=418 + 5 * x[:, 0], Tp=L.TP0 + 30 * x[:, 1], e=x[:, 2], omega_A_deg=np.degrees(x[:, 3]),
               K_kms=np.exp(x[:, 4]), M_A=1.75 + .1 * x[:, 8], M_B=bl["M_B"], i2_deg=L.I2_MU + L.I2_SD * x[:, 9],
               i1_deg=mu + L.I1_SD * x[:, 16], dOmega_deg=np.degrees(x[:, 15]), i_mut_deg=bl["i_mut"],
               max_rel_depth=bl["max_rel_depth"], di1_deg=bl["di1"])
    return b, tau, x, bl, lp, par


def summary():
    sep = json.loads((RES / "ltte.json").read_text())["separate_score"]
    out = {}
    for mode, (mu, c) in MODES.items():
        b, tau, x, bl, lp, par = load(mode)
        wd = np.exp(bl["dlnl_depth"] - bl["dlnl_depth"].max())
        res = dict(steps=b.iteration, tau_max=float(tau.max()), steps_over_tau=float(b.iteration / tau.max()),
                   n_samples=len(x), best_retained_sample_minus_separate=float(-lp.max() - sep),
                   ess_depth=float(wd.sum() ** 2 / (wd ** 2).sum()))
        lim = (.95,) if c == 0. else (.05,)
        for tag, w in (("no_depth", np.ones(len(x))), ("depth_weighted", wd)):
            res[tag] = {k: wq(v, w, (.16, .5, .84)) for k, v in par.items()}
            res[tag]["i_mut_limit"] = wq(par["i_mut_deg"], w, lim)[0]
        out[mode] = res
        print(mode, {k: res[k] for k in ("steps", "steps_over_tau", "best_retained_sample_minus_separate", "ess_depth")})
    (RES / "joint.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    P = out["P1"]["no_depth"]
    lines = {"jMA": pm(P["M_A"], 2), "jMB": pm(P["M_B"], 2), "jitwo": pm(P["i2_deg"], 1), "jione": pm(P["i1_deg"], 1),
             "jK": pm(P["K_kms"], 2), "je": pm(P["e"], 4), "jomega": pm(P["omega_A_deg"], 1)}
    for m, tag in (("P1", "PA"), ("R1", "RA"), ("P2", "PB"), ("R2", "RB")):
        r = out[m]
        lines[f"jimut{tag}"] = pm(r["no_depth"]["i_mut_deg"], 1)
        lines[f"jlim{tag}"] = f"{r['no_depth']['i_mut_limit']:.0f}"
        lines[f"jdelta{tag}"] = f"{r['best_retained_sample_minus_separate']:.1f}"
        lines[f"jtau{tag}"] = f"{r['steps_over_tau']:.0f}"
    (RES / "values_joint.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{{{v}}}}}\n" for k, v in lines.items()))


if __name__ == "__main__":
    {"prep": prep, "summary": summary}.get(sys.argv[1], lambda: run(sys.argv[2]))()
