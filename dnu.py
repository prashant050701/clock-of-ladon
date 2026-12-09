from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.timeseries import LombScargle
from scipy.ndimage import gaussian_filter1d, median_filter

HERE = Path(__file__).parent
DAY2UHZ = 1e6 / 86400.0
P_INNER = 2.0 * 2.5278645
FREQ = np.arange(20.0, 75.0001, 0.01)
DF = float(np.median(np.diff(FREQ)))
PROFILE_T, PROFILE_Y = np.load(HERE / "data" / "stacked_profile.npy")[:2]
PROFILE_Y = PROFILE_Y - 1.0
timings = pd.read_csv(HERE / "data" / "eclipse_times.csv")
EPHEM_P, EPHEM_T0 = (float(v) for v in np.polyfit(timings["epoch"], timings["tmid"], 1))
order = np.argsort(timings["epoch"].to_numpy())
OC_EPOCH = timings["epoch"].to_numpy()[order]
OC_VALUE = (timings["tmid"].to_numpy() - (EPHEM_T0 + EPHEM_P * timings["epoch"].to_numpy()))[order]
SCALE_MEDIAN = float(np.nanmedian(timings["scale"]))


def smeared_profile(dt, exposure):
    return np.mean([np.interp(dt + o, PROFILE_T, PROFILE_Y, left=0.0, right=0.0)
                    for o in np.linspace(-0.5, 0.5, 7) * exposure], axis=0)


def read_light_curve(path, source):
    with fits.open(path, memmap=False) as hdul:
        sector = int(hdul[0].header.get("SECTOR", hdul[1].header.get("SECTOR")))
        data = hdul[1].data
        column = "PDCSAP_FLUX" if source == "SPOC" else ("DET_FLUX" if "DET_FLUX" in data.names else "KSPSAP_FLUX")
        time = np.asarray(data["TIME"], dtype=float)
        quality = np.asarray(data["QUALITY"], dtype=int)
        flux = np.asarray(data[column], dtype=float)
    good = (quality == 0) & np.isfinite(time) & np.isfinite(flux) & (flux > 0)
    return sector, time[good], flux[good] / np.nanmedian(flux[good]) - 1.0


def events(sector, time):
    rows = timings[timings["sector"] == sector]
    measured = {int(r.epoch): (float(r.tmid), float(r.scale)) for r in rows.itertuples()}
    sector_scale = float(np.nanmedian(rows["scale"])) if len(rows) else SCALE_MEDIAN
    sector_scale = float(np.clip(sector_scale, 0.75 * SCALE_MEDIAN, 1.35 * SCALE_MEDIAN))
    out = []
    for epoch in range(int(np.floor((time.min() - EPHEM_T0) / EPHEM_P)) - 1, int(np.ceil((time.max() - EPHEM_T0) / EPHEM_P)) + 2):
        if epoch in measured:
            tmid, scale = measured[epoch]
            scale = float(np.clip(scale, 0.65 * SCALE_MEDIAN, 1.45 * SCALE_MEDIAN))
        else:
            tmid = EPHEM_T0 + EPHEM_P * epoch + float(np.interp(epoch, OC_EPOCH, OC_VALUE))
            scale = sector_scale
        if time.min() - 0.2 < tmid < time.max() + 0.2:
            out.append((tmid, scale))
    return out


def subtract(sector, time, flux):
    exposure = float(np.nanmedian(np.diff(time)))
    corrected = flux.copy()
    nearest = np.full(len(time), np.inf)
    for tmid, scale in events(sector, time):
        dt = time - tmid
        nearest = np.minimum(nearest, np.abs(dt))
        hit = np.abs(dt) < 0.18
        if np.any(hit):
            corrected[hit] -= (scale / SCALE_MEDIAN) * smeared_profile(dt[hit], exposure)
    phase = 2.0 * np.pi * (time - EPHEM_T0) / P_INNER
    design = np.column_stack([np.ones(len(time)), time - np.mean(time)]
                             + [f(h * phase) for h in range(1, 5) for f in (np.sin, np.cos)])
    fit = nearest > 0.13
    for _ in range(5):
        beta = np.linalg.lstsq(design[fit], corrected[fit], rcond=None)[0]
        resid = corrected - design @ beta
        sigma = 1.4826 * np.nanmedian(np.abs(resid[fit] - np.nanmedian(resid[fit])))
        fit = (nearest > 0.13) & (np.abs(resid) < 5.0 * max(sigma, 1e-8))
    residual = corrected - design @ beta
    good = np.isfinite(residual)
    sigma = 1.4826 * np.nanmedian(np.abs(residual[good] - np.nanmedian(residual[good])))
    good &= np.abs(residual) < 6.0 * max(sigma, 1e-8)
    return time[good], residual[good] * 1e6


def spectrum(time, flux):
    power = LombScargle(time, flux, normalization="psd").power(FREQ / DAY2UHZ, method="fast", assume_regular_frequency=True)
    width = max(101, int(round(10.0 / DF)) | 1)
    background = gaussian_filter1d(median_filter(power, size=width, mode="nearest"), 1.0 / DF, mode="nearest")
    ratio = power / np.maximum(background, np.finfo(float).tiny)
    outside = ((FREQ > 22.0) & (FREQ < 30.0)) | ((FREQ > 65.0) & (FREQ < 73.0))
    return ratio / np.nanmedian(ratio[outside])


if __name__ == "__main__":
    out = {}
    for source in ("SPOC", "QLP"):
        curves = []
        for path in sorted((HERE / "data" / "mastDownload" / "HLSP").rglob(f"*{source.lower()}*lc.fits")):
            sector, time, flux = read_light_curve(path, source)
            if len(time) >= 500:
                curves.append(spectrum(*subtract(sector, time, flux)))
        out[source] = np.nanmedian(curves, axis=0)
        print(source, len(curves), "sectors")
    (HERE / "results").mkdir(exist_ok=True)
    np.savez(HERE / "results" / "dnu_spectra.npz", freq=FREQ, **out)
