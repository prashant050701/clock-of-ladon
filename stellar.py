from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).parent
TEFF, TEFF_ERR = 4581.0, 100.0
FEH, FEH_ERR = -0.03, 0.10
NUMAX, NUMAX_ERR = 44.5, 1.0
DNU, DNU_ERR = 4.21, 0.08
AV = 3.1 * 0.1462
COL = {"G": 26, "TESS": 25}
TABS = [np.loadtxt(HERE / "data" / "mist_bc" / f) for f in ("fehm025.UBVRIplus", "fehp000.UBVRIplus", "fehp025.UBVRIplus")]


def bc_interp(col):
    teff, logg, av = (np.unique(TABS[0][:, k]) for k in (0, 1, 3))
    v = np.full((3, len(teff), len(logg), len(av)), np.nan)
    for iz, t in enumerate(TABS):
        v[iz, np.searchsorted(teff, t[:, 0]), np.searchsorted(logg, t[:, 1]), np.searchsorted(av, t[:, 3])] = t[:, col]
    return RegularGridInterpolator((np.array([-.25, 0., .25]), teff, logg, av), v, bounds_error=False, fill_value=np.nan)


BC = {b: bc_interp(c) for b, c in COL.items()}


def absmag(band, teff, logg, feh, rad):
    pts = np.column_stack([np.clip(feh, -.25, .25), teff, logg, np.full_like(teff, AV)])
    return 4.74 - 2.5 * np.log10(rad ** 2 * (teff / 5772.0) ** 4) - BC[band](pts)


def mesa_arrays(path):
    names = ["age", "mass", "feh", "feh_act", "teff", "logg", "rad", "rho", "dage", "dmass", "dfeh", "eep", "fdnu"]
    with h5py.File(path, "r") as grid:
        return {name: np.asarray(grid[name]) for name in names}


def giant_posterior(model, lum, lum_err):
    luminosity = model["rad"] ** 2 * (model["teff"] / 5772.0) ** 4
    model_numax = 3090.0 * (10.0 ** model["logg"] / 27420.010) * (model["teff"] / 5772.0) ** -0.5
    model_dnu = 135.1 * model["fdnu"] * np.sqrt(model["rho"])
    keep = ((np.abs(model["teff"] - TEFF) < 4.0 * TEFF_ERR) & (np.abs(model["feh_act"] - FEH) < 4.0 * FEH_ERR)
            & (np.abs(luminosity - lum) < 4.0 * lum_err) & (np.abs(model_numax - NUMAX) < 4.0 * NUMAX_ERR)
            & (np.abs(model_dnu - DNU) < 4.0 * DNU_ERR))
    idx = np.flatnonzero(keep)
    loglike = (-0.5 * ((model["teff"][idx] - TEFF) / TEFF_ERR) ** 2
               - 0.5 * ((model["feh_act"][idx] - FEH) / FEH_ERR) ** 2
               - 0.5 * ((luminosity[idx] - lum) / lum_err) ** 2
               - 0.5 * ((model_numax[idx] - NUMAX) / NUMAX_ERR) ** 2
               - 0.5 * ((model_dnu[idx] - DNU) / DNU_ERR) ** 2)
    prior_weight = model["dage"][idx] * model["dmass"][idx] * model["dfeh"][idx]
    valid = np.isfinite(loglike) & (prior_weight > 0)
    idx = idx[valid]
    log_weight = loglike[valid] + np.log(prior_weight[valid])
    weight = np.exp(log_weight - np.max(log_weight))
    return idx, weight / np.sum(weight)
