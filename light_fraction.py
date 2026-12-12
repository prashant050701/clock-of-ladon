import json
from pathlib import Path

import numpy as np

import rv_model as rvm
import stellar as st

HERE = Path(__file__).parent
RES = HERE / "results"
N = 40000
DR4 = dict(a0=(1.4803745, 0.0146088), plx=(1.9454830 + 0.0551240, 0.0084268), inc=(97.195008, 0.488248))
rng = np.random.default_rng(42)


def solve_mb(fm, ma, sini):
    f = fm / sini ** 3
    mb = f + ma + (f * ma ** 2) ** (1 / 3)
    for _ in range(50):
        mb -= (mb ** 3 / (ma + mb) ** 2 - f) / (mb ** 2 * (3 * ma + mb) / (ma + mb) ** 3)
    return mb


def pct(x):
    return [float(v) for v in np.percentile(x, [16, 50, 84])]


lum = json.loads((RES / "giant.json").read_text())["direct"]["lum"]
model = st.mesa_arrays(HERE / "data" / "mesa.h5")
gidx, gw = st.giant_posterior(model, lum["median"], .5 * (lum["plus"] + lum["minus"]))
giant = rng.choice(gidx, N, p=gw)
th = np.load(RES / "samples_combined.npz")["theta"][:, :9]
ph = rvm.physical(th[rng.integers(0, len(th), N)])
fm, asini = ph[:, 7], ph[:, 8]
a0, plx, inc = (rng.normal(*DR4[k], N) for k in ("a0", "plx", "inc"))
sini = np.sin(np.radians(inc))
ma = model["mass"][giant]
mb = solve_mb(fm, ma, sini)
dm = 5 * np.log10(1000 / plx) - 5
gmag_tess = st.absmag("TESS", model["teff"][giant], model["logg"][giant], model["feh_act"][giant], model["rad"][giant])
ratio = a0 / (asini / sini * plx)

if __name__ == "__main__":
    out = dict(M_A=pct(ma), M_B_from_fM_at_DR4_i=pct(mb), a_A_sini_AU=pct(asini), a_A_mas=pct(asini / sini * plx),
               photocentre_over_giant=pct(ratio), beta_G=pct((1 - ratio) * mb / (ma + mb)))
    (RES / "light_fraction.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))
