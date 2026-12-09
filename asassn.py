from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares

HERE = Path(__file__).parent
T0, PH = 2459826.5058, 2.5278620
HALF = 15.0
plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "dejavuserif"})


def rmad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


d = pd.read_csv(HERE / "data" / "light_curve_TYC4444-1116-1_ASAS_SN.csv")
d = d[~((d.mag_err >= 99) | (d.flux_err >= 99) | (d["flux(mJy)"] <= 0) | (d.mag >= 99))].copy()
g = d.groupby("Camera")
d = d[~((d.FWHM > g.FWHM.transform("median") + 3 * g.FWHM.transform(rmad))
        | (d.Limit < g.Limit.transform("median") - 3 * g.Limit.transform(rmad)))].copy()
d["season"] = np.floor((d.HJD - d.HJD.min()) / 365.25).astype(int)
d["rel"] = d["flux(mJy)"] / d.groupby(["Camera", "season"])["flux(mJy)"].transform("median")
for _ in range(10):
    ok = np.abs(d.rel - d.groupby("Camera")["rel"].transform("median")) < 4 * d.groupby("Camera")["rel"].transform(rmad)
    if ok.all():
        break
    d = d[ok].copy()
d["sig"] = d.groupby("Camera")["rel"].transform(rmad)
d["dt"] = ((d.HJD - T0 + PH / 2) % PH) - PH / 2

z = np.load(HERE / "data" / "inner_sector_profiles.npz")
pr = np.ma.masked_invalid(z["profiles"])
tmpl = 1 - np.ma.average(pr, axis=0, weights=np.broadcast_to(z["n_events"][:, None], pr.shape)).filled(1.0)
tmpl /= tmpl.max()


def fit_depth(x):
    s, y, w = np.interp(x.dt.to_numpy(), z["dt_d"], tmpl, left=0, right=0), 1 - x.rel.to_numpy(), 1 / x.sig.to_numpy() ** 2
    A = np.column_stack([np.ones_like(s), s])
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    return (cov @ (A.T @ (w * y)))[1], np.sqrt(cov[1, 1])


for k, x in {"V": d[d.Filter == "V"], "g": d[d.Filter == "g"], "V+g": d}.items():
    dep, err = fit_depth(x)
    print(f"{k}: depth {1e3 * dep:.2f} +- {1e3 * err:.2f} ppt")
rng = np.random.default_rng(3)
ctrl = [fit_depth(d.assign(dt=((d.HJD - T0 - rng.uniform(0.15, PH - 0.15) + PH / 2) % PH) - PH / 2))[0] for _ in range(500)]
print(f"control depth scatter {1e3 * np.std(ctrl):.2f} ppt")

h = d.dt.to_numpy() * 24
y = (d.rel.to_numpy() - 1) * 1e3
w = 1 / (d.sig.to_numpy() * 1e3) ** 2
edges = np.arange(-HALF, HALF + 1e-9, 0.6)
idx = np.digitize(h, edges) - 1
ok = (idx >= 0) & (idx < len(edges) - 1)
sw = np.bincount(idx[ok], w[ok], len(edges) - 1)
m = np.bincount(idx[ok], w[ok] * y[ok], len(edges) - 1) / sw
c = 0.5 * (edges[1:] + edges[:-1])
fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.5, 4.2), gridspec_kw=dict(height_ratios=[1.3, 1]))
sel = np.abs(h) < HALF
ax.plot(h[sel], y[sel], ".", ms=1.2, color="#BBBBBB", zorder=0, rasterized=True)
ax.axhline(0, color="#777777", lw=0.5, ls=":", zorder=1)
ax.errorbar(c, m, 1 / np.sqrt(sw), fmt="o", ms=3, color="#882255", ecolor="#882255", elinewidth=0.8, capsize=0, zorder=3)
ax.set_xlim(-HALF, HALF); ax.set_ylim(-30, 20)
ax.set_xlabel("hours from predicted eclipse")
ax.set_ylabel("relative flux $-$ 1 [ppt]")
periods = np.exp(np.linspace(np.log(1.0), np.log(10.0), 200000))
pg = BoxLeastSquares(d.HJD.to_numpy(), d.rel.to_numpy(), d.sig.to_numpy()).power(periods, 0.09, objective="snr")
bx.plot(periods, pg.power, color="#222222", lw=0.3)
bx.plot(2.5278620, pg.power.max() + 1.2, marker="v", ms=5, color="#999933")
bx.set_ylim(top=pg.power.max() + 2.5)
bx.set_xscale("log"); bx.set_xlim(1, 10)
bx.set_xticks([1, 2, 3, 5, 10]); bx.set_xticklabels(["1", "2", "3", "5", "10"])
bx.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
bx.set_xlabel("period [d]"); bx.set_ylabel("BLS SNR")
for a in (ax, bx):
    a.tick_params(direction="in", which="both", top=True, right=True)
fig.tight_layout(pad=0.3, h_pad=0.6)
(HERE / "figures").mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(HERE / "figures" / f"asassn_fold.{ext}", dpi=300, bbox_inches="tight")
print("BLS best %.5f d SNR %.1f" % (periods[np.argmax(pg.power)], pg.power.max()))
