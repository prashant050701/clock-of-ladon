import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightkurve as lk
import numpy as np
from astropy.coordinates import SkyCoord
from scipy.optimize import least_squares

import ltte as L

HERE = Path(__file__).parent
RA_DEG, DEC_DEG = 292.9784449390513, 69.27197855610414
T0, P = L.et.BASE_T0, L.et.BASE_PERIOD
RV = json.loads((HERE / "results" / "ltte.json").read_text())["rv"]
Q = dict(off=-5.366920334677706, lin=-1.6343979024707203, spoc=1.4589958225791104,
         a=4.900826541945479, b=3.7787068276694145)
PHASES = [0.0, 0.5, 0.17, 0.25, 0.33, 0.67, 0.75, 0.83]
EDGES = np.round(np.arange(-0.15, 0.15 + 1e-9, 0.005), 6)
CENT = 0.5 * (EDGES[1:] + EDGES[:-1])


def extract_target_flux(path):
    tpf = lk.TessTargetPixelFile(str(path), quality_bitmask="default")
    cx, cy = (float(v) for v in tpf.wcs.world_to_pixel(SkyCoord(RA_DEG, DEC_DEG, unit="deg")))
    cube = np.asarray(tpf.flux.value, dtype=float)
    yy, xx = np.mgrid[:cube.shape[1], :cube.shape[2]]
    aperture = np.hypot(xx - cx, yy - cy) < 1.5
    median_image = np.nanmedian(cube, axis=0)
    background = median_image < np.nanpercentile(median_image, 35.0)
    flux = np.nansum(cube[:, aperture], axis=1) - np.nanmedian(cube[:, background], axis=1) * np.sum(aperture)
    time = np.asarray(tpf.time.value, dtype=float)
    good = np.isfinite(time) & np.isfinite(flux) & (flux > 0)
    return int(tpf.sector), time[good], flux[good]


def robust_local_normalize(time, flux, tmid):
    use = np.abs(time - tmid) < 0.22
    if np.sum(use) < 80:
        return None
    dt, y = time[use] - tmid, flux[use]
    finite = np.isfinite(dt) & np.isfinite(y) & (y > 0)
    dt, y = dt[finite], y[finite]
    wing = np.abs(dt) > 0.10
    if np.sum(wing & (dt < 0)) < 12 or np.sum(wing & (dt > 0)) < 12 or np.sum(wing) < 35:
        return None
    yn = y / np.nanmedian(y[wing])
    fit = least_squares(lambda c: yn[wing] - (c[0] + c[1] * dt[wing]), np.array([1.0, 0.0]), loss="soft_l1",
                        f_scale=max(1.4826 * np.nanmedian(np.abs(yn[wing] - 1.0)), 1e-5))
    baseline = fit.x[0] + fit.x[1] * dt
    if np.any(~np.isfinite(baseline)) or np.any(baseline <= 0):
        return None
    return dt, yn / baseline


def delta_min(tl):
    E = L.anomaly(tl, RV["period_d"], RV["tp_BTJD"], RV["e"])
    return Q["off"] + Q["lin"] * (tl - 2500) / 1000 + Q["spoc"] + Q["a"] * np.cos(E) + Q["b"] * np.sin(E)


def per_file(path):
    sector, t, f = extract_target_flux(path)
    out = {c: [] for c in PHASES}
    for c in PHASES:
        for n in range(int(np.floor((t.min() - T0) / P)) - 1, int(np.ceil((t.max() - T0) / P)) + 1):
            tl = T0 + (n + c) * P
            tc = tl + delta_min(np.array([tl]))[0] / 1440
            if not (t.min() + .22 < tc < t.max() - .22):
                continue
            r = robust_local_normalize(t, f, tc)
            if r is None:
                continue
            dt, y = r
            k = np.digitize(dt, EDGES) - 1
            ok = (k >= 0) & (k < len(CENT))
            cnt = np.bincount(k[ok], minlength=len(CENT))
            if (cnt == 0).any():
                continue
            out[c].append((n, tc, np.bincount(k[ok], y[ok] - 1, len(CENT)) / cnt))
    return sector, out


if __name__ == "__main__":
    files = sorted((HERE / "data" / "mastDownload" / "HLSP").glob("hlsp_tess-spoc*tp*/*tp.fits"))
    with ProcessPoolExecutor() as pool:
        R = list(pool.map(per_file, files))
    ev = {c: np.array([p for _, o in R for (_, _, p) in o[c]]) for c in PHASES}
    meta = {c: np.array([(s, n, tc) for s, o in R for (n, tc, _) in o[c]]) for c in PHASES}
    ctrl_c = np.vstack([ev[c] - ev[c].mean(0) for c in PHASES[2:]])
    cov_event = ctrl_c.T @ ctrl_c / (len(ctrl_c) - len(PHASES[2:]))
    np.savez(HERE / "results" / "profiles.npz", centers_d=CENT, edges_d=EDGES, cov_event=cov_event,
             primary=ev[0.0].mean(0), secondary=ev[0.5].mean(0), n_primary=len(ev[0.0]), n_secondary=len(ev[0.5]),
             primary_meta=meta[0.0], secondary_meta=meta[0.5])
    print("primary", len(ev[0.0]), "secondary", len(ev[0.5]), "control windows", len(ctrl_c))
