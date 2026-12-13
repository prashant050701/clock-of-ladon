from pathlib import Path

import lightkurve as lk
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import least_squares

HERE = Path(__file__).parent
P_HALF = 2.527804
T0 = 2459826.50864 - 2457000.0
DUR = 0.126

lc0 = pd.read_csv(HERE / "data" / "tic259237597_allsectors_lc.csv")
ph = ((lc0["BTJD"].values - 2457000.0 - T0) / P_HALF) % 1.0
ph[ph > 0.5] -= 1.0
ph_d = ph * P_HALF
sel = np.abs(ph_d) < 0.30
edges = np.linspace(-0.30, 0.30, 241)
idx = np.digitize(ph_d[sel], edges) - 1
ff = lc0["Flux_norm"].values[sel]
tmpl_y = np.array([np.nanmedian(ff[idx == k]) if (idx == k).sum() > 5 else np.nan for k in range(240)])
tmpl_x = 0.5 * (edges[:-1] + edges[1:])
g = np.isfinite(tmpl_y)
tmpl_y = tmpl_y[g] - np.nanmedian(tmpl_y[g][np.abs(tmpl_x[g]) > 0.15])
tmpl_x = tmpl_x[g]
depth0 = -tmpl_y.min()
T_int = interp1d(tmpl_x, tmpl_y / depth0, bounds_error=False, fill_value=(tmpl_y[0] / depth0, tmpl_y[-1] / depth0))


def template(dt, texp):
    return np.mean([T_int(dt + o) for o in np.linspace(-0.5, 0.5, 7) * texp], axis=0)


rows = []
for fn in sorted((HERE / "data" / "mastDownload" / "HLSP").glob("*/*lc.fits")):
    lc = lk.read(fn, quality_bitmask="default")
    sec, author = lc.meta.get("SECTOR", -1), lc.meta.get("AUTHOR", fn.name.split("_")[1])
    t = lc.time.value
    f = np.asarray(lc.flux.value, dtype=float)
    m = np.isfinite(t) & np.isfinite(f) & (f > 0)
    t, f = t[m], f[m]
    if len(t) < 100 or sec == 54:
        continue
    texp = np.median(np.diff(t))
    f = f / np.median(f)
    phl = ((t - T0) / P_HALF) % 1.0
    phl[phl > 0.5] -= 1.0
    out = np.abs(phl * P_HALF) >= 0.75 * DUR
    to, fo = t[out], f[out]
    if len(to) < 50:
        continue
    f_flat = f / np.array([np.median(fo[np.abs(to - x) < 0.4]) for x in t])
    for ep in range(int(np.ceil((t.min() - T0) / P_HALF)), int(np.floor((t.max() - T0) / P_HALF)) + 1):
        tc = T0 + ep * P_HALF
        w = np.abs(t - tc) < 0.30
        if w.sum() < max(8, 0.6 * 0.60 / texp):
            continue
        dt = t[w] - tc
        if (np.abs(dt) < 0.35 * DUR).sum() < max(3, 0.6 * 0.7 * DUR / texp):
            continue
        if (dt < -0.7 * DUR).sum() < 2 or (dt > 0.7 * DUR).sum() < 2:
            continue
        y = f_flat[w] - 1.0
        sol = least_squares(lambda p: y - p[1] * depth0 * template(dt - p[0], texp), [0.0, 1.0],
                            bounds=([-0.12, 0.2], [0.12, 3.0]))
        dtm, s = sol.x
        if abs(dtm) > 0.10 or s < 0.3:
            continue
        dof = max(len(y) - 2, 1)
        try:
            err = np.sqrt((np.linalg.inv(sol.jac.T @ sol.jac) * np.sum(sol.fun ** 2) / dof)[0, 0])
        except np.linalg.LinAlgError:
            continue
        if err <= 0 or err > 0.05:
            continue
        rows.append(dict(sector=sec, author=str(author), epoch=ep, tmid=tc + dtm, err=err, scale=s, texp=texp,
                         kind="A" if ep % 2 == 0 else "B"))
    print(f"S{sec:02d} {author}: {sum(r['sector'] == sec for r in rows)} eclipse times")

pd.DataFrame(rows).to_csv(HERE / "data" / "eclipse_times.csv", index=False)
print(len(rows), "eclipse times")
