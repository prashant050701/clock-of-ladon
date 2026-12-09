import json

import numpy as np

import fit_two_eclipse as F
import light_fraction as lf
import stellar as st

m = lf.model
keep = (m["eep"] < 500) & (m["mass"] >= 0.1) & (m["logg"] > 3.5) & (np.abs(m["feh"]) <= 0.25) & (m["age"] > 0.4) & (m["age"] < 14)
GROUPS = {}
for i in np.flatnonzero(keep):
    GROUPS.setdefault((float(m["feh"][i]), float(m["age"][i])), []).append(i)
GROUPS = {k: np.array(v) for k, v in GROUPS.items() if len(v) >= 4}


def pct(x):
    x = np.asarray(x)[np.isfinite(x)]
    return [float(v) for v in np.percentile(x, [16, 50, 84])] if len(x) else None


def derive(chain, rng):
    n = len(chain)
    f, r1, k, b, J = chain[:, :5].T
    j = rng.integers(0, lf.N, n)
    mb, dm, g = lf.mb[j], lf.dm[j], lf.giant[j]
    a = 215.032 * (mb * (F.P1 / 365.25) ** 2) ** (1 / 3)
    R1, R2 = r1 * a, k * r1 * a
    iso = {q: np.full(n, np.nan) for q in ("m1", "m2", "f_obs", "f_giantscale")}
    keys = np.column_stack([m["feh"][g], m["age"][g]])
    for key in np.unique(keys, axis=0):
        rows = np.flatnonzero((keys == key).all(1))
        d = GROUPS.get((float(key[0]), float(key[1])))
        if d is None:
            continue
        d = d[np.argsort(m["mass"][d])]
        tr = lambda mass, q: np.interp(mass, m["mass"][d], m[q][d], left=np.nan, right=np.nan)
        fluxT = lambda mass: 10 ** (-.4 * st.absmag("TESS", tr(mass, "teff"), tr(mass, "logg"), tr(mass, "feh_act"), tr(mass, "rad")))
        rr, mm = m["rad"][d], m["mass"][d]
        mono = rr >= np.maximum.accumulate(rr)
        m_of_R = lambda R: np.interp(R, rr[mono], mm[mono], left=np.nan, right=np.nan)
        for r in rows:
            a1, a2 = np.array([m_of_R(R1[r])]), np.array([m_of_R(R2[r])])
            fp = fluxT(a1)[0] + fluxT(a2)[0]
            iso["m1"][r], iso["m2"][r] = a1[0], a2[0]
            iso["f_obs"][r] = fp * 10 ** (-.4 * (dm[r] - F.TSYS))
            iso["f_giantscale"][r] = fp / (fp + 10 ** (-.4 * lf.gmag_tess[j[r]]))
    return dict(f=f, a=a, R1=R1, R2=R2, inc=np.degrees(np.arccos(np.clip(b * r1, -1, 1))), M_B=mb,
                iso_m1=iso["m1"], iso_m2=iso["m2"], iso_sum=iso["m1"] + iso["m2"],
                f_over_iso=f / iso["f_obs"], f_over_iso_giantscale=f / iso["f_giantscale"],
                giant_T_model_minus_obs=lf.gmag_tess[j] + dm - (F.TSYS - 2.5 * np.log10(1 - f)))


if __name__ == "__main__":
    fits = json.loads((F.RES / "fit_two_eclipse.json").read_text())
    rng = np.random.default_rng(5)
    out = {}
    for name in fits:
        ch = np.load(F.RES / f"chain_{name}.npz")["chain"]
        ch = ch[rng.choice(len(ch), min(6000, len(ch)), replace=False)]
        out[name] = {q: pct(v) for q, v in derive(ch, rng).items()}
    (F.RES / "derive_physical.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["lc+gaia"], indent=1))
