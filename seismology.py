import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.timeseries import LombScargle
from scipy.optimize import minimize

HERE = Path(__file__).parent
RES = HERE / "results"
DAY2UHZ = 1e6 / 86400.0


def bg_model(theta, f):
    w, a1, b1, a2, b2 = theta
    return w + a1 / (1 + (f / b1) ** 4) + a2 / (1 + (f / b2) ** 4)


def power_spectrum():
    et = pd.read_csv(HERE / "data" / "eclipse_times.csv")
    T0, PECL = np.linalg.lstsq(np.column_stack([np.ones(len(et)), et["epoch"].values]), et["tmid"].values, rcond=None)[0]
    segs = []
    for f in sorted((HERE / "data" / "mastDownload" / "HLSP").rglob("*spoc*lc.fits")):
        d = fits.open(f)[1].data
        t, fl, q = d["TIME"], d["PDCSAP_FLUX"], d["QUALITY"]
        m = (q == 0) & np.isfinite(t) & np.isfinite(fl) & (fl > 0)
        if m.sum() >= 100:
            segs.append((t[m], fl[m] / np.nanmedian(fl[m])))
    eclipse = lambda t: np.abs(((t - T0 + 0.5 * PECL) % PECL) - 0.5 * PECL) > 0.11
    orbit = lambda t: ((t - T0) % (2 * PECL)) / (2 * PECL)
    allt, allf = np.concatenate([s[0] for s in segs]), np.concatenate([s[1] for s in segs])
    edges = np.linspace(0, 1, 201)
    cent = 0.5 * (edges[:-1] + edges[1:])
    binval = np.full(200, np.nan)
    for i in range(200):
        sel = eclipse(allt) & (orbit(allt) >= edges[i]) & (orbit(allt) < edges[i + 1])
        if sel.sum() > 20:
            binval[i] = np.median(allf[sel])
    good = np.isfinite(binval)
    binval = np.interp(cent, cent[good], binval[good])
    cc, bb = np.concatenate([cent - 1, cent, cent + 1]), np.tile(binval, 3)
    T, F = [], []
    for t, fl in segs:
        keep = eclipse(t)
        t, fl = t[keep], fl[keep]
        fl = fl - np.interp(orbit(t), cc, bb)
        o = np.argsort(t)
        t, fl = t[o], fl[o]
        trend = np.array([np.median(fl[np.searchsorted(t, x - 0.375):np.searchsorted(t, x + 0.375)]) for x in t])
        fl = (fl - trend) * 1e6
        good = np.abs(fl) < 5 * np.nanstd(fl)
        T.append(t[good]); F.append(fl[good])
    T, F = np.concatenate(T), np.concatenate(F)
    o = np.argsort(T)
    T, F = T[o], F[o]
    df = 1.0 / (T.max() - T.min()) * DAY2UHZ / 4.0
    freq = np.arange(3.0, 283.0, df)
    return freq, LombScargle(T, F, normalization="psd").power(freq / DAY2UHZ) * (2.0 / len(T)) / df


def fit_background(freq, psd, lo, hi, n_components, starts):
    use = (freq > 3.0) & (freq < 283.0) & ~((freq > lo) & (freq < hi))
    f, p = freq[use], psd[use]
    model = bg_model if n_components == 2 else lambda th, x: th[0] + th[1] / (1.0 + (x / th[2]) ** 4)
    def nll(theta):
        if np.any(np.asarray(theta) <= 0):
            return 1e99
        m = model(theta, f)
        if np.any(~np.isfinite(m)) or np.any(m <= 0):
            return 1e99
        return float(np.sum(np.log(m) + p / m))
    best = min((minimize(nll, s, method="Nelder-Mead", options=starts[1]) for s in starts[0]), key=lambda r: r.fun)
    return model(best.x, freq), best.x


def fit_envelope(freq, psd, background):
    n = max(3, int(2.0 / np.median(np.diff(freq))))
    smoothed = np.convolve(psd / background, np.ones(n) / n, mode="same")
    use = (freq > 15.0) & (freq < 90.0)
    def sq(theta):
        h, nmx, s = theta
        if h <= 0.0 or s <= 0.0 or not 20.0 < nmx < 75.0:
            return 1e99
        return float(np.sum((smoothed[use] - 1.0 - h * np.exp(-((freq[use] - nmx) ** 2) / (2.0 * s ** 2))) ** 2))
    return minimize(sq, [0.5, 44.6, 6.0], method="Nelder-Mead").x


if __name__ == "__main__":
    freq, psd = power_spectrum()
    RES.mkdir(exist_ok=True)
    np.save(RES / "ps.npy", np.vstack([freq, psd]))
    start = np.array([600.0, 5e4, 8.0, 2e4, 30.0])
    rng = np.random.default_rng(1)
    _, th_bg = fit_background(freq, psd, 22.0, 75.0, 2, ([start * (1.0 if k == 0 else rng.uniform(0.4, 2.5, 5)) for k in range(30)],
                                                       dict(maxiter=60000, maxfev=60000, xatol=1e-7, fatol=1e-7)))
    rng = np.random.default_rng(10)
    rows = []
    for lo, hi in [(18, 75), (22, 75), (25, 70), (28, 65), (30, 62)]:
        for n in (1, 2):
            s0 = np.array([700.0, 17000.0, 40.0] if n == 1 else [700.0, 5000.0, 10.0, 17000.0, 40.0])
            bg, _ = fit_background(freq, psd, lo, hi, n, ([s0 if k == 0 else s0 * rng.uniform(0.35, 2.8, len(s0)) for k in range(8)],
                                                         dict(maxiter=30000, maxfev=30000)))
            h, numax, sigma = fit_envelope(freq, psd, bg)
            rows.append(dict(mask_uHz=[lo, hi], components=n, numax_uHz=float(numax), sigma_uHz=float(sigma)))
            print(f"mask {lo}-{hi} uHz, {n} components: nu_max {numax:.3f}")
    nm = [r["numax_uHz"] for r in rows]
    out = dict(background_theta=th_bg.tolist(), numax_min_uHz=min(nm), numax_max_uHz=max(nm), fits=rows)
    (RES / "seismology.json").write_text(json.dumps(out, indent=2) + "\n")
