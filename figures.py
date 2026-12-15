import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle
from matplotlib.ticker import NullFormatter
from scipy.optimize import brentq, minimize
from scipy.special import gammaln

HERE = Path(__file__).parent
RES = HERE / "results"
OUT = HERE / "figures"
WINE, TEAL, OLIVE, INK, GREY = "#882255", "#009988", "#999933", "#222222", "#9A9A9A"
PAPER = {"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "axes.linewidth": .7, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
         "pdf.fonttype": 42}
SERIF = {"font.size": 8, "font.family": "serif", "mathtext.fontset": "dejavuserif"}
MARK = dict(ms=3.5, mfc="white", mew=.8, elinewidth=.7, capsize=0)


def save(fig, name, **kw):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", **{"bbox_inches": "tight", "dpi": 240, **kw})
    plt.close(fig)


def two_eclipses():
    import fit_two_eclipse as F
    r = json.loads((RES / "fit_two_eclipse.json").read_text())["lc+gaia"]
    D = F.D
    h = D["centers_d"] * 24
    mods = F.model(np.array(r["best"]), tuple(r["config"]["ld_m"]))
    fig, ax = plt.subplots(2, 2, figsize=(7.1, 3.3), sharex=True, height_ratios=[3, 1], gridspec_kw=dict(hspace=.06, wspace=.28))
    for j, e in enumerate(("primary", "secondary")):
        sd = np.sqrt(np.diag(D["cov_event"]) / int(D[f"n_{e}"]))
        y, m = 1e3 * D[e], 1e3 * mods[j]
        ax[0, j].errorbar(h, y, 1e3 * sd, fmt="o", color="0.45", mec="0.45", **MARK, zorder=2,
                          label="TESS-SPOC 200-s photometry, binned")
        ax[0, j].plot(h, m, color=WINE, lw=1.2, zorder=3, label="Two-eclipse model")
        ax[0, j].text(.97, .05, f"{int(D[f'n_{e}'])} eclipses", transform=ax[0, j].transAxes, ha="right", va="bottom", fontsize=8)
        ax[1, j].errorbar(h, y - m, 1e3 * sd, fmt="o", color="0.45", mec="0.45", **MARK)
        ax[1, j].axhline(0, color=WINE, lw=.8)
        ax[1, j].set_xlabel("Time from mid-eclipse (h)")
    ax[0, 0].set_ylabel("Relative flux (ppt)")
    ax[1, 0].set_ylabel("O$-$C (ppt)")
    ax[0, 0].legend(loc="lower center", bbox_to_anchor=(1.08, 1.0), ncol=2, frameon=False, handlelength=1.6)
    save(fig, "two_eclipses")


def rv_errors(f, best):
    return np.hypot(f.GE, np.exp(best[10])), np.hypot(np.exp(best[6:8])[f.DATA["batch"]], np.exp(best[8]))


def rv_orbit():
    import fit_rv as f
    import rv_model as m
    best = np.array(json.loads((RES / "rv.json").read_text())["combined"]["best_theta"])
    th, d = best[:9], best[9]
    P, tp = m.physical(th)[[0, 10]]
    ph = lambda t: ((t - tp) / P) % 1
    D = f.DATA
    fig, ax = plt.subplots(2, 1, figsize=(3.6, 3.7), sharex=True, height_ratios=[3, 1], gridspec_kw=dict(hspace=.06))
    t = tp + np.linspace(0, P, 3000)[:-1]
    ax[0].plot(ph(t), m.orbit(th, t)[0], color=INK, lw=.9, zorder=1)
    eg, ep = rv_errors(f, best)
    for tt, vv, ee, c, mk, lab in ((f.GT, f.GV - d, eg, TEAL, "D", r"$Gaia$ DR4 (2014$-$2019)"),
                                   (D["time"], D["velocity"], ep, WINE, "o", "PST1 (2025$-$2026)")):
        ax[0].errorbar(ph(tt), vv, ee, fmt=mk, color=c, mec=c, **MARK, label=lab, zorder=3)
        ax[1].errorbar(ph(tt), vv - m.orbit(th, tt)[0], ee, fmt=mk, color=c, mec=c, **MARK, zorder=3)
    ax[1].axhline(0, color=INK, lw=.7)
    ax[0].set_ylabel(r"RV (km s$^{-1}$)")
    ax[1].set_ylabel(r"O$-$C (km s$^{-1}$)")
    ax[1].set_xlabel("Orbital phase (0 = periastron)")
    ax[1].set_xlim(-.02, 1.02)
    ax[0].legend(frameon=False, loc="upper right", handlelength=1.2)
    save(fig, "rv_orbit")


def rv_time():
    import fit_rv as f
    import rv_model as m
    best = np.array(json.loads((RES / "rv.json").read_text())["combined"]["best_theta"])
    th, d = best[:9], best[9]
    D = f.DATA
    yr = lambda t: 2000 + (t - 2451545) / 365.25
    eg, ep = rv_errors(f, best)
    sets = ((f.GT, f.GV - d, eg, TEAL, "D", r"$Gaia$ DR4"), (D["time"], D["velocity"], ep, WINE, "o", "PST1"))
    lim = [(s[0].min() - 40, s[0].max() + 40) for s in sets]
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 3.6), sharex="col", sharey="row", height_ratios=[2.5, 1],
                           width_ratios=[b - a for a, b in lim], gridspec_kw=dict(hspace=.06, wspace=.05))
    cut = dict(marker=[(-1, -2.5), (1, 2.5)], ms=7, ls="none", color=INK, mec=INK, mew=.7, clip_on=False)
    for j, ((tt, vv, ee, c, mk, lab), (a, b)) in enumerate(zip(sets, lim)):
        t = np.linspace(a, b, 6000)
        ax[0, j].plot(yr(t), m.orbit(th, t)[0], color=INK, lw=.9, zorder=1, label="Keplerian fit" if j else None)
        ax[0, j].errorbar(yr(tt), vv, ee, fmt=mk, color=c, mec=c, **MARK, label=lab, zorder=3)
        ax[1, j].errorbar(yr(tt), vv - m.orbit(th, tt)[0], ee, fmt=mk, color=c, mec=c, **MARK, zorder=3)
        ax[1, j].axhline(0, color=INK, lw=.7)
        ax[1, j].set_xlim(yr(a), yr(b))
        for r in range(2):
            ax[r, j].spines["right" if j == 0 else "left"].set_visible(False)
            ax[r, j].tick_params(**({"right": False} if j == 0 else {"left": False}))
            ax[r, j].plot([1 - j] * 2, [0, 1], transform=ax[r, j].transAxes, **cut)
    ax[1, 1].set_xticks([2025.5, 2026.5])
    ax[0, 0].set_ylabel(r"RV (km s$^{-1}$)")
    ax[1, 0].set_ylabel(r"O$-$C (km s$^{-1}$)")
    fig.supxlabel("Year", y=-.01, fontsize=9)
    h, l = [sum(z, []) for z in zip(*(a.get_legend_handles_labels() for a in ax[0]))]
    fig.legend([h[0], h[2], h[1]], [l[0], l[2], l[1]], frameon=False,
               loc="upper center", bbox_to_anchor=(.5, 1.0), ncol=3, handlelength=1.2)
    save(fig, "rv_orbit_time")


def timing_oc():
    import ltte as L
    et = L.et
    b = json.loads((RES / "ltte.json").read_text())["best_i1_96"]
    x = np.array(b["x"])
    _, t, ltte_ev, dyn_ev = L.parts(x, "dyn", b["i1_mu"])
    p, tp, e, w, K = L.orbit(x)
    ma, inc, i1 = 1.75 + .1 * x[8], L.I2_MU + L.I2_SD * x[9], b["i1_mu"] + L.I1_SD * x[16]
    mb, scale = L.pair(p, e, K, ma, inc)
    tt = np.linspace(et.T.min() - 25, et.T.max() + 25, 4000)
    lt = L.ltte(tt, p, tp, e, w, scale)
    dy = L.dyn_min(tt, p, tp, e, ma / (ma + mb), *L.geometry(np.radians(i1), np.radians(inc), x[15], w))
    n = np.exp(x[10:13]); wt = 1 / (et.ERR ** 2 + n[et.SP] ** 2); sw = L.Z.T @ wt
    oc = et.Y - et.FIXED @ t[1]
    tm, ym = L.Z.T @ (wt * et.T) / sw, L.Z.T @ (wt * oc) / sw
    rm, em = L.Z.T @ (wt * (oc - ltte_ev - dyn_ev)) / sw, np.sqrt(1 / sw + n[2] ** 2)
    fig, ax = plt.subplots(2, 1, figsize=(7.1, 3.6), sharex=True, height_ratios=[2.6, 1], gridspec_kw=dict(hspace=.06))
    ax[0].plot(tt, lt, color=WINE, lw=1, ls="--", label="Light-travel time (fixed by the RV orbit)")
    ax[0].plot(tt, dy, color=TEAL, lw=1, ls="-.", label="Dynamical perturbation by the giant")
    ax[0].plot(tt, lt + dy, color=INK, lw=1.2, label="Sum")
    ax[0].errorbar(tm, ym, em, fmt="o", color=INK, mec=INK, **MARK, zorder=3, label="Sector means")
    ax[1].errorbar(tm, rm, em, fmt="o", color=INK, mec=INK, **MARK, zorder=3)
    ax[1].axhline(0, color=INK, lw=.7)
    ax[0].set_ylabel(r"$O-C$ (min)")
    ax[1].set_ylabel("Residual (min)")
    ax[1].set_xlabel(r"Time (BJD $-\,2457000$)")
    ax[0].legend(loc="upper center", bbox_to_anchor=(.5, 1.2), ncol=4, frameon=False, handlelength=1.8, columnspacing=1)
    save(fig, "timing_oc")
    print("light travel ptp %.1f min, dynamical ptp %.1f min" % (np.ptp(lt), np.ptp(dy)))


def timing_periodogram():
    MIN = 1440.0
    d = pd.read_csv(HERE / "data" / "eclipse_times.csv")
    t, E = d["tmid"].to_numpy(), d["epoch"].to_numpy(float)
    isB, isS = (d["kind"] == "B").to_numpy(float), (d["author"] == "TESS-SPOC").to_numpy(float)
    PERIODS = 1 / np.linspace(1 / 2000, 1 / 20, 20000)
    def design(tt, ee, b, s, period=None):
        cols = [np.ones_like(tt), ee, b, s]
        if period is not None:
            cols += [np.cos(2 * np.pi * tt / period), np.sin(2 * np.pi * tt / period)]
        return np.column_stack(cols)
    def chi2_fit(y, w, X):
        beta = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
        r = y - X @ beta
        return np.sum((r * w) ** 2), beta, r
    _, _, r0 = chi2_fit(t, 1 / d["err"].to_numpy(), design(t, E, isB, isS))
    sig = d["err"].to_numpy().copy()
    for a in ("QLP", "TESS-SPOC"):
        m = (d["author"] == a).to_numpy()
        mad = 1.4826 * np.median(np.abs(r0[m] - np.median(r0[m])))
        sig[m] = np.hypot(sig[m], np.sqrt(max(mad ** 2 - np.median(sig[m] ** 2), 0)))
    keep = np.abs(r0) < 5 * sig
    tk, Ek, Bk, Sk, sk = t[keep], E[keep], isB[keep], isS[keep], sig[keep]
    c0 = chi2_fit(tk, 1 / sk, design(tk, Ek, Bk, Sk))[0]
    pow_ind = np.array([1 - chi2_fit(tk, 1 / sk, design(tk, Ek, Bk, Sk, P))[0] / c0 for P in PERIODS])
    b0 = chi2_fit(tk, 1 / sk, design(tk, Ek, Bk, Sk))[1]
    g = pd.DataFrame(dict(sector=d["sector"][keep].to_numpy(), kind=d["kind"][keep].to_numpy(), t=tk, B=Bk,
                          oc=(tk - (b0[0] + b0[1] * Ek + b0[2] * Bk + b0[3] * Sk)) * MIN, w=1 / (sk * MIN) ** 2))
    sm = pd.DataFrame([(np.mean(x["t"]), np.average(x["oc"], weights=x["w"]),
                        max(np.std(x["oc"], ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0, 1 / np.sqrt(x["w"].sum())))
                       for _, x in g.groupby(["sector", "kind"])], columns=["t", "oc", "err"])
    lsp = LombScargle(sm.t.to_numpy(), sm.oc.to_numpy(), sm.err.to_numpy())
    pow_sec = lsp.power(1 / PERIODS, normalization="standard")
    band = PERIODS >= 50
    lv = lsp.false_alarm_level([.1, .01, .001], method="baluev", maximum_frequency=1 / 50)
    fap = lsp.false_alarm_probability(pow_sec[band].max(), method="baluev", maximum_frequency=1 / 50)
    print("strongest peak %.1f d, power %.3f, Baluev FAP %.2e, levels" % (PERIODS[band][np.argmax(pow_sec[band])], pow_sec[band].max(), fap), np.round(lv, 3))
    win = np.array([abs(np.mean(np.exp(2j * np.pi * tk / P))) ** 2 for P in PERIODS])
    P_PAPER = round(json.loads((RES / "timing_fit.json").read_text())["bootstrap"]["period_d"]["best"], 1)
    with plt.rc_context(SERIF):
        fig, ax = plt.subplots(2, 1, figsize=(3.5, 3.0), sharex=True, gridspec_kw=dict(height_ratios=[1, 0.45]))
        ax[0].plot(PERIODS, pow_sec, color=OLIVE, lw=0.8, label="sector means")
        ax[0].plot(PERIODS, pow_ind, color=INK, lw=0.8, label=f"individual eclipses ({keep.sum()})")
        for lev, (q, ls, va) in zip(lv, [(0.90, (0, (5, 2)), "top"), (0.99, "-.", "top"), (0.999, ":", "bottom")]):
            ax[0].axhline(lev, color=OLIVE, lw=0.7, ls=ls)
            ax[0].text(1950, lev + (0.006 if va == "bottom" else -0.006), f"{100 * (1 - q):g}%", fontsize=6,
                       color=OLIVE, ha="right", va=va)
        ax[0].set_ylabel("power")
        ax[0].set_ylim(0, 0.75)
        ax[0].legend(fontsize=6.5, frameon=False, loc="upper left", handlelength=1.6)
        ax[0].text(P_PAPER * 1.04, 0.71, f"{P_PAPER} d", fontsize=7, color=WINE, va="top")
        ax[1].plot(PERIODS, win, color=GREY, lw=0.8)
        ax[1].set_ylabel("window")
        ax[1].set_ylim(0, 0.42)
        for a in ax:
            a.set_xscale("log"); a.set_xlim(50, 2000)
            a.axvline(P_PAPER, color=WINE, lw=0.7, ls="--", zorder=0)
            a.set_xticks([50, 100, 200, 500, 1000, 2000]); a.set_xticklabels(["50", "100", "200", "500", "1000", "2000"])
            a.xaxis.set_minor_formatter(NullFormatter())
            a.tick_params(direction="in", which="both", top=True, right=True)
        ax[1].set_xlabel("period [d]")
        fig.tight_layout(pad=0.3, h_pad=0.2)
        save(fig, "timing_periodogram", dpi=300)


def mgls(t, y, s, g, freq):
    w = s ** -2
    O = np.eye(g.max() + 1)[g]
    R = np.eye(len(t)) - O @ np.linalg.solve(O.T @ (w[:, None] * O), (O * w[:, None]).T)
    arg = 2 * np.pi * np.outer(freq, t)
    C, S = np.cos(arg) @ R.T, np.sin(arg) @ R.T
    a, b, c = (C * C) @ w, (C * S) @ w, (S * S) @ w

    def power(Y):
        Y = R @ Y
        p, q = (C * w) @ Y, (S * w) @ Y
        return (c[:, None] * p * p - 2 * b[:, None] * p * q + a[:, None] * q * q) / (a * c - b * b)[:, None] / (w @ Y ** 2)

    nh = len(t) - g.max() - 1
    W = freq.max() * np.sqrt(4 * np.pi * np.cov(t, aweights=w, bias=True))
    tau = lambda z: np.sqrt(2 / nh) * np.exp(gammaln(nh / 2) - gammaln((nh - 1) / 2)) * W * (1 - z) ** ((nh - 3) / 2) * np.sqrt(nh * z / 2)
    fap = lambda z: 1 - (1 - (1 - z) ** ((nh - 2) / 2)) * np.exp(-tau(z))
    return power(y[:, None])[:, 0], [brentq(lambda z: fap(z) - a, 1e-12, 1 - 1e-12) for a in (.1, .01, .001)]


def rv_gls():
    import fit_rv as f
    import rv_model as m
    data = m.load_data()
    rv = json.loads((RES / "rv.json").read_text())
    pars, theta = rv["pst1_only"]["parameters"], np.array(rv["pst1_only"]["best_theta"])
    A, n = data["membership"], data["counts"]
    tn, vn = (data["time"] @ A) / n, (data["velocity"] @ A) / n

    def nightly_err(p):
        w = np.array([p["white_2025_kms"][1], p["white_2026_kms"][1]])
        return np.sqrt(w[data["night_batch"]] ** 2 / n + p["night_kms"][1] ** 2)

    gaia_err = lambda mode: np.hypot(f.GE, rv[mode]["gaia_jitter_p16_50_84"][1])
    z, o = np.zeros(len(tn), int), np.ones(len(f.GT), int)
    freq = np.arange(1 / 3000, 1, 1 / (10 * (max(f.GT.max(), tn.max()) - min(f.GT.min(), tn.min()))))
    ec = np.r_[nightly_err(rv["combined"]["parameters"]), gaia_err("combined")]
    th = np.array(rv["combined"]["best_theta"][:9])
    rn = ((data["velocity"] - m.orbit(th, data["time"])[0]) @ A) / n
    panels = [("PST1, 14 nightly means", mgls(tn, vn, nightly_err(pars), z, freq)),
              (r"$Gaia$ DR4, 36 epochs", mgls(f.GT, f.GV, gaia_err("gaia_only"), 0 * o, freq)),
              (r"PST1 + $Gaia$ DR4", mgls(np.r_[tn, f.GT], np.r_[vn, f.GV], ec, np.r_[z, o], freq)),
              (r"PST1 + $Gaia$ DR4, residuals of the Keplerian fit",
               mgls(np.r_[tn, f.GT], np.r_[rn, f.GV - m.orbit(th, f.GT)[0]], ec, np.r_[z, o], freq))]
    for label, (pw, lv) in panels:
        print(label, "peak %.2f d" % (1 / freq[np.argmax(pw)]), "power %.3f" % pw.max(), "FAP levels", np.round(lv, 3))

    def linear_profile(X, noise):
        whitevar = np.exp(2 * np.array(noise[:2]))[data["batch"]]
        nv = np.exp(2 * noise[2]); inv = 1 / whitevar; sw = inv @ A
        def cinv(x):
            x = np.atleast_2d(x.T).T
            wx = inv[:, None] * x
            return wx - inv[:, None] * (A @ ((nv / (1 + nv * sw))[:, None] * (A.T @ wx)))
        ciX = cinv(X)
        try:
            beta = np.linalg.solve(X.T @ ciX, ciX.T @ data["velocity"])
        except np.linalg.LinAlgError:
            return -1e40
        res = data["velocity"] - X @ beta
        mean = (res @ A) / n
        wn = np.exp(2 * np.array(noise[:2]))[data["night_batch"]]
        q = np.sum((res - mean[data["night_index"]]) ** 2 / whitevar) + np.sum(n * mean ** 2 / (wn + nv * n))
        return -.5 * (q + np.log(whitevar).sum() + np.log1p(nv * sw).sum() + len(res) * np.log(2 * np.pi))

    def profile(x, period):
        e, phase = x[:2]
        E = m.eccentric_anomaly(phase + 2 * np.pi * (data["time"] - m.T_REF) / period, e)
        den = 1 - e * np.cos(E)
        X = np.column_stack([np.ones(len(E)), (np.cos(E) - e) / den + e, np.sqrt(1 - e * e) * np.sin(E) / den])
        return linear_profile(X, x[2:])

    def fit_period(period, warm):
        seeds = [base] + [np.array([e, ph, np.log(.15), np.log(.2), np.log(2.)])
                          for e, ph in ((.25, 0), (.25, np.pi), (.65, np.pi / 2), (.65, 3 * np.pi / 2))] + [warm]
        bounds = [(0, .95), (0, 2 * np.pi)] + [(np.log(1e-5), np.log(100))] * 3
        best = min((minimize(lambda x: -profile(x, period), s, method="L-BFGS-B", bounds=bounds,
                             options=dict(maxiter=600, ftol=1e-10)) for s in seeds), key=lambda s: s.fun)
        return float(period), -best.fun, best.x

    phys = m.physical(theta)
    base = np.r_[phys[1], (theta[1] - phys[9]) % (2 * np.pi), theta[6:]]
    null = minimize(lambda x: -linear_profile(np.ones((len(data["time"]), 1)), x), np.log([.15, .2, 20]),
                    method="L-BFGS-B", bounds=[(np.log(1e-5), np.log(100))] * 3, options=dict(maxiter=2000, ftol=1e-12))
    rows = {}
    def scan(periods):
        warm = base
        for p in periods:
            if round(float(p), 8) not in rows:
                rows[round(float(p), 8)] = fit_period(p, warm)
                warm = rows[round(float(p), 8)][2]
    scan(np.arange(300, 600.01, 2))
    for step, half in ((.1, 3), (.01, .15)):
        best = max(rows.values(), key=lambda r: r[1])[0]
        scan(np.arange(best - half, best + half + 1e-3, step))
    kp, kl = np.array(sorted((r[0], r[1] + null.fun) for r in rows.values())).T
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.direction": "in",
                         "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "pdf.fonttype": 42}):
        fig, axs = plt.subplots(4, 1, figsize=(3.6, 6.3), sharex=True, gridspec_kw=dict(hspace=.08))
        for ax, letter, (label, (pw, lv)) in zip(axs, "abcd", panels):
            ax.semilogx(1 / freq, pw, color=WINE, lw=.8)
            for level, style, name in zip(lv, (":", "--", "-."), ("10%", "1%", "0.1%")):
                ax.axhline(level, color=WINE, ls=style, lw=.8, label=name)
            ax.axvline(rv["combined"]["parameters"]["period_d"][1], color=TEAL, ls="--", lw=1)
            ax.set(xlim=(1, 3000), ylim=(0, 1.2), ylabel="GLS power", yticks=[0, .2, .4, .6, .8, 1])
            ax.text(.03, .96, letter + ")", transform=ax.transAxes, va="top", fontsize=8)
        axs[0].legend(title="FAP", loc="lower right", frameon=False, handlelength=2.2, fontsize=7, title_fontsize=7)
        other = axs[0].twinx()
        other.plot(kp, kl, color="black", lw=1.2)
        other.set_ylabel(r"Keplerian $\Delta\ln\mathcal{L}$"); other.set_ylim(bottom=0)
        axs[0].tick_params(axis="y", colors=WINE); axs[0].yaxis.label.set_color(WINE)
        axs[-1].set_xlabel("Period (d)")
        axs[-1].set_xticks([1, 10, 100, 1000], labels=["1", "10", "100", "1000"])
        axs[-1].xaxis.set_minor_formatter(NullFormatter())
        save(fig, "rv_gls", dpi=220)


def numax_power():
    import seismology as s
    freq, psd = np.load(RES / "ps.npy")
    df = float(np.median(np.diff(freq)))
    snr = psd / s.bg_model(json.loads((RES / "seismology.json").read_text())["background_theta"], freq)
    n_short, n_env = max(3, int(0.5 / df)), max(3, int(6.0 / df))
    short = np.convolve(snr, np.ones(n_short) / n_short, mode="same")
    env = np.convolve(snr, np.ones(n_env) / n_env, mode="same")
    show = (freq > 25.0) & (freq < 70.0)
    with plt.rc_context({"font.size": 8.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5}):
        fig, a = plt.subplots(figsize=(3.55, 2.55), constrained_layout=True)
        a.plot(freq[show][::4], short[show][::4], lw=0.55, color="0.72")
        a.plot(freq[show], env[show], lw=1.25, color=WINE)
        a.axhline(1.0, color="0.25", lw=0.6, ls=":")
        a.axvspan(43.5, 45.5, color=OLIVE, alpha=0.20, linewidth=0)
        a.axvline(44.5, color=TEAL, lw=1.05)
        a.set_xlim(25.0, 70.0)
        a.set_ylim(0.0, 1.08 * np.nanmax(short[show]))
        a.set_xlabel(r"Frequency ($\mu$Hz)")
        a.set_ylabel("Power / background")
        a.tick_params(direction="in", top=True, right=True)
        save(fig, "numax_power", dpi=300)


def dnu_acf():
    z = np.load(RES / "dnu_spectra.npz")
    freq = z["freq"]
    with plt.rc_context({"font.size": 9, "axes.labelsize": 10, "legend.fontsize": 8, "xtick.direction": "in",
                         "ytick.direction": "in", "xtick.top": True, "ytick.right": True}):
        fig, axis = plt.subplots(figsize=(4.8, 3.2))
        for key, label, colour in (("SPOC", "TESS-SPOC", WINE), ("QLP", "QLP", TEAL)):
            sel = (freq >= 30.0) & (freq <= 62.0)
            signal = (z[key][sel] - np.nanmedian(z[key][sel])) * np.hanning(sel.sum())
            corr = np.correlate(signal, signal, mode="full")[signal.size - 1:]
            corr /= corr[0]
            spacing = np.arange(corr.size) * np.median(np.diff(freq))
            show = (spacing >= 3.6) & (spacing <= 5.3)
            axis.plot(spacing[show], corr[show], color=colour, lw=1.5, label=label)
        axis.axvspan(4.13, 4.29, color="0.55", alpha=0.22, linewidth=0, label=r"adopted $\Delta\nu$")
        axis.axvline(4.21, color="0.35", lw=0.9, ls="--")
        axis.set_xlim(3.6, 5.3)
        axis.set_xlabel(r"Frequency shift ($\mu$Hz)")
        axis.set_ylabel("Normalised autocorrelation")
        axis.legend(frameon=False, loc="upper right")
        fig.tight_layout()
        save(fig, "dnu_acf", dpi=300)


def eclipse_examples():
    import eclipse_times as E
    d = pd.read_csv(HERE / "data" / "eclipse_times.csv")
    d["cad"] = (d.texp * 1440).round()
    fig, ax = plt.subplots(2, 2, figsize=(7.1, 4.0), sharex=True, sharey=True, gridspec_kw=dict(hspace=.08, wspace=.06))
    ax = ax.ravel()
    base = np.median(E.ff[np.abs(E.ph_d[E.sel]) > .15])
    ax[0].plot(E.ph_d[E.sel] * 24, 1e3 * (E.ff - base), ".", color=GREY, ms=1, alpha=.25, rasterized=True)
    ax[0].plot(E.tmpl_x * 24, 1e3 * E.tmpl_y, color=WINE, lw=1.1)
    ax[0].text(.03, .06, "Template: 200-s data of Sectors 56$-$60", transform=ax[0].transAxes, fontsize=8)
    for a, (au, cad, lab) in zip(ax[1:], (("QLP", 30, "30 min"), ("QLP", 10, "10 min"), ("TESS-SPOC", 3, "200 s"))):
        g = d[(d.author == au) & (d.cad == cad)]
        r = g.loc[(g.err - g.err.median()).abs().idxmin()]
        fn = next(f for f in E.FILES if f.name.startswith(f"hlsp_{au.lower()}_") and f"s{int(r.sector):04d}" in f.name)
        row, dt, y = next(v for v in E.fits(fn) if v[0]["epoch"] == r.epoch)
        dm, tg = row["tmid"] - E.T0 - row["epoch"] * E.P_HALF, np.linspace(-.3, .3, 600)
        a.plot((dt - dm) * 24, 1e3 * y, "o", color="0.45", ms=2.2, mew=0)
        a.plot(tg * 24, 1e3 * row["scale"] * E.depth0 * E.template(tg, row["texp"]), color=WINE, lw=1.1)
        a.text(.03, .06, f"{au}, Sector {row['sector']}, {lab}", transform=a.transAxes, fontsize=8)
        a.text(.97, .06, rf"$\sigma_t={1440 * row['err']:.1f}$ min", transform=a.transAxes, ha="right", fontsize=8)
    ax[0].set(xlim=(-7.2, 7.2), ylim=(-11, 4))
    for a in ax[2:]:
        a.set_xlabel("Time from mid-eclipse (h)")
    for a in ax[::2]:
        a.set_ylabel("Relative flux (ppt)")
    save(fig, "eclipse_examples")


def joint_corner():
    import corner
    import joint_mcmc as J
    par = J.load("P1")[-1]
    cols = (("e", r"$e_2$", 4), ("omega_A_deg", r"$\omega_{\rm A}$ ($^\circ$)", 1),
            ("K_kms", r"$K_1$ (km s$^{-1}$)", 2), ("M_A", r"$M_{\rm A}$ ($M_\odot$)", 2), ("M_B", r"$M_{\rm B}$ ($M_\odot$)", 2),
            ("i2_deg", r"$i_2$ ($^\circ$)", 1), ("i1_deg", r"$i_1$ ($^\circ$)", 1), ("i_mut_deg", r"$i_{\rm m}$ ($^\circ$)", 1))
    X = np.column_stack([par[k] for k, _, _ in cols])
    w = np.ones(len(X))
    fig = corner.corner(X, labels=[l for _, l, _ in cols], color=WINE, bins=30, levels=(.393, .865), plot_datapoints=False,
                        fill_contours=True, contourf_kwargs=dict(colors=["#FFFFFF", "#E7CDDA", "#C48AA8"]),
                        contour_kwargs=dict(linewidths=.7), hist_kwargs=dict(lw=.9), label_kwargs=dict(fontsize=9),
                        labelpad=.22, max_n_ticks=3, fig=plt.figure(figsize=(7.1, 7.1)))
    ax = np.array(fig.axes).reshape(len(cols), len(cols))
    for j, (k, _, n) in enumerate(cols):
        q = J.wq(par[k], w, (.16, .5, .84))
        for v in q:
            ax[j, j].axvline(v, color=INK, lw=.6, ls="-" if v == q[1] else "--")
        ax[j, j].set_title(f"${q[1]:.{n}f}^{{+{q[2] - q[1]:.{n}f}}}_{{-{q[1] - q[0]:.{n}f}}}$", fontsize=7.5)
    def inner(lo, hi):
        t = matplotlib.ticker.MaxNLocator(4).tick_values(lo, hi)
        return t[(t > lo + .12 * (hi - lo)) & (t < hi - .12 * (hi - lo))]
    for i in range(len(cols)):
        for j in range(i + 1):
            ax[i, j].set_xticks(inner(*ax[i, j].get_xlim()))
            if j < i:
                ax[i, j].set_yticks(inner(*ax[i, j].get_ylim()))
    fig.subplots_adjust(left=.11, bottom=.11, right=.99, top=.96, wspace=.1, hspace=.1)
    save(fig, "joint_corner", bbox_inches=None, dpi=200)

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    names = ("two_eclipses", "rv_orbit", "rv_time", "timing_oc", "timing_periodogram", "rv_gls", "numax_power", "dnu_acf",
             "eclipse_examples", "joint_corner")
    for name in sys.argv[1:] or names:
        if name in ("two_eclipses", "rv_orbit", "rv_time", "timing_oc", "eclipse_examples"):
            with plt.rc_context(PAPER):
                globals()[name]()
        elif name == "joint_corner":
            with plt.rc_context({**PAPER, "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.top": False, "ytick.right": False}):
                joint_corner()
        else:
            globals()[name]()
