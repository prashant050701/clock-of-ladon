import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

import stellar as st

HERE = Path(__file__).parent
COL = {"B": 6, "V": 7, "Ks": 12, "TESS": 25, "G": 26, "BP": 27, "RP": 28}
BC = {b: st.bc_interp(c) for b, c in COL.items()}
TEFF, LOGG, FEH = 4581., 2.59, -0.03
SYS = dict(G=9.577725, BP=10.289315, RP=8.732692, Ks=6.780, TESS=8.7685, V=9.92, B=9.92 + 1.42)
COLOURS = [("B", "V"), ("BP", "RP"), ("G", "Ks"), ("TESS", "Ks"), ("V", "Ks"), ("BP", "Ks")]
CEILING = dict(SandF_total=3.1 * 0.1585, SFD_total=3.1 * 0.1843, TIC=0.453)
CASES = (("pair_coeval_T1_6810", .0582, 6810., 3690.), ("pair_observed_scale_T1_5955", .0582, 5955., 3400.),
         ("pair_LC_only_f_7.2pct", .072, 6810., 3690.))


def absmag(b, teff, logg, av, rad):
    return 4.74 - 2.5 * np.log10(rad ** 2 * (teff / 5772.) ** 4) - BC[b]([FEH, teff, logg, av])[0]


def giant_only(fT, T1, T2, av):
    pair = {b: -2.5 * np.log10(10 ** (-.4 * absmag(b, T1, 4.2, av, 1.61)) + 10 ** (-.4 * absmag(b, T2, 4.7, av, 0.52)))
            for b in COL}
    frac = {b: fT * 10 ** (-.4 * ((pair[b] - pair["TESS"]) - (SYS[b] - SYS["TESS"]))) for b in COL}
    return {b: SYS[b] - 2.5 * np.log10(1 - frac[b]) for b in COL}, frac


def root(f, lo, hi):
    return brentq(f, lo, hi) if np.sign(f(lo)) != np.sign(f(hi)) else np.nan


def model_colour(c, teff, av):
    return absmag(c[0], teff, LOGG, av, 1.) - absmag(c[1], teff, LOGG, av, 1.)


if __name__ == "__main__":
    out = {}
    for case, fT, T1, T2 in CASES:
        gm, frac = giant_only(fT, T1, T2, .453)
        row = dict(pair_fraction_by_band=frac)
        for c in COLOURS:
            obs = gm[c[0]] - gm[c[1]]
            av = root(lambda a: model_colour(c, TEFF, a) - obs, 0., 2.)
            row[f"{c[0]}-{c[1]}"] = dict(
                observed_giant=obs, intrinsic_at_PTPS=model_colour(c, TEFF, 0.), A_V_required=av,
                dA_V_per_minus100K=root(lambda a: model_colour(c, TEFF - 100, a) - obs, 0., 2.) - av,
                colour_Teff_at={n: root(lambda t: model_colour(c, t, a) - obs, 3600., 5400.) for n, a in CEILING.items()})
        out[case] = row
    out["ceilings_A_V"] = CEILING
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "colour.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
