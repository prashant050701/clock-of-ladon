import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from isoclassify.direct import classify as direct_classify
from isoclassify.grid import classify as grid_classify

HERE = Path(__file__).parent
TEFF, TEFF_ERR = 4581.0, 100.0
FEH, FEH_ERR = -0.03, 0.10
NUMAX, NUMAX_ERR = 44.5, 1.0
DNU, DNU_ERR = 4.21, 0.08
BC_LOGG, BC_LOGG_ERR = 2.546, 0.020
KMAG, KMAG_ERR, PAIR_CORRECTION = 6.780, 0.025, 0.015
PARALLAX, PARALLAX_ERR = (1.945483 + 0.055124) * 1e-3, 0.008427e-3
EBV = 0.1462
EXTINCTION = {"av": 3.1000, "aga": 2.789086206092509, "aj": 0.8742, "ah": 0.5890, "ak": 0.3534}


def direct():
    obs = direct_classify.obsdata()
    obs.addspec([TEFF, BC_LOGG, FEH], [TEFF_ERR, BC_LOGG_ERR, FEH_ERR])
    obs.addmag([KMAG + PAIR_CORRECTION], [KMAG_ERR])
    obs.addplx(PARALLAX, PARALLAX_ERR)
    dust = pd.DataFrame({"ra": [292.9784449390513], "dec": [69.27197855610414], "av_1.0": [EBV], "av_10000.0": [EBV]})
    with h5py.File(HERE / "data" / "bcgrid.h5", "r") as bc:
        return direct_classify.stparas(input=obs, bcmodel=bc, dustmodel=dust, useav=-99.0, plot=0, band="kmag", ext=EXTINCTION)


def mesa():
    with h5py.File(HERE / "data" / "mesa.h5", "r") as grid:
        teff, logg, feh_act, rad = (np.asarray(grid[k]) for k in ("teff", "logg", "feh_act", "rad"))
        lum = rad ** 2 * (teff / 5772.0) ** 4
        numax = 3090.0 * (10.0 ** logg / 27420.010) * (teff / 5772.0) ** -0.5
        idx = np.flatnonzero((np.abs(teff - TEFF) < 8.0 * TEFF_ERR) & (np.abs(feh_act - FEH) < 8.0 * FEH_ERR)
                             & (np.abs(numax - NUMAX) < 8.0 * NUMAX_ERR) & (lum > 10.0) & (lum < 100.0))
        names = dict(age="age", mass="mass", feh_init="feh", feh="feh_act", teff="teff", logg="logg", rad="rad", rho="rho",
                     dage="dage", dmass="dmass", dfeh="dfeh", eep="eep", fdnu="fdnu",
                     **{b: b for b in ("bmag", "vmag", "btmag", "vtmag", "gmag", "rmag", "imag", "zmag", "jmag", "hmag",
                                       "kmag", "bpmag", "gamag", "rpmag")})
        model = {k: np.asarray(grid[v])[idx] for k, v in names.items()}
    model["rho"] = np.log10(model["rho"])
    model["lum"] = model["rad"] ** 2 * (model["teff"] / 5772.0) ** 4
    model["avs"] = np.zeros(idx.size)
    model["dis"] = np.zeros(idx.size)
    return model


def grid(model, d):
    obs = grid_classify.obsdata()
    obs.addspec([TEFF, -99.0, FEH], [TEFF_ERR, -99.0, FEH_ERR])
    obs.addlum([d.lum], [0.5 * (d.lumep + d.lumem)])
    obs.addseismo([NUMAX, DNU], [NUMAX_ERR, DNU_ERR])
    return grid_classify.classify(input=obs, model=model, dustmodel=0, plot=0, useav=-99.0, ext=EXTINCTION, band=None)


if __name__ == "__main__":
    d = direct()
    g = grid(mesa(), d)
    q = lambda r, n: dict(median=float(getattr(r, n)), plus=float(getattr(r, n + "ep")), minus=float(getattr(r, n + "em")))
    out = dict(direct={n: q(d, n) for n in ("rad", "lum")},
               grid={n: q(g, n) for n in ("mass", "rad", "age", "logg", "lum", "teff", "feh")})
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "giant.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))
