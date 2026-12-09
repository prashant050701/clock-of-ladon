import json
from pathlib import Path

import astropy.units as u
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table, vstack
from matplotlib.ticker import LogLocator, NullFormatter

HERE = Path(__file__).parent
DATA = HERE / "data" / "population"
WINE, OLIVE, GREY, INK = "#882255", "#999933", "#9A9A9A", "#222222"


def col(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan)


rv = json.loads((HERE / "results" / "rv.json").read_text())["combined"]["parameters"]
p2, e = rv["period_d"][1], rv["eccentricity"][1]
er = np.array([[e - rv["eccentricity"][0]], [rv["eccentricity"][2] - e]])
pr = np.array([[p2 - rv["period_d"][0]], [rv["period_d"][2] - p2]])
gr = json.loads((HERE / "results" / "giant.json").read_text())["grid"]["rad"]
rad, rr = gr["median"], np.array([[gr["minus"]], [gr["plus"]]])

g = Table.read(DATA / "czavalinga2023_x_gaiadr3.ecsv")
snr = col(g, "parallax") / col(g, "parallax_error")
selected = (np.isfinite(col(g, "teff_gspphot")) & np.isfinite(col(g, "logg_gspphot")) & np.isfinite(col(g, "radius_gspphot"))
            & np.isfinite(snr) & (col(g, "parallax_error") > 0) & (snr > 5) & (col(g, "teff_gspphot") < 5600)
            & (col(g, "logg_gspphot") < 3.5) & (col(g, "radius_gspphot") > 4)
            & np.isfinite(col(g, "Per")) & (col(g, "Per") > 0) & np.isfinite(col(g, "ecc")) & (col(g, "ecc") >= 0) & (col(g, "ecc") < 1))

lit = Table.read(DATA / "evolved_tertiaries.csv", format="ascii.csv")
i = np.flatnonzero(np.asarray(lit["name"]) == "TIC 295741342")[0]
lit["radius_rsun"][i], lit["e_outer"][i] = 10.64, .3619
mast = {str(r["ID"]): r for r in json.loads((DATA / "mast_tic_identifier_crossmatch.json").read_text())["response"]["data"]}
gc = SkyCoord(g["RA_ICRS"], g["DE_ICRS"])
right = selected.copy()
for name in lit["name"]:
    name = str(name)
    if name.startswith("TIC "):
        pos = mast[name.split()[-1]]
        seps = gc.separation(SkyCoord(pos["ra"] * u.deg, pos["dec"] * u.deg)).arcsec
        if seps.min() < 2:
            right[int(np.argmin(seps))] = False
    else:
        right[np.asarray(g["Name"]) == {"KIC 7955301": "KIC7955301", "HD 181068": "KIC5952403"}[name]] = False
assert selected.sum() == 26 and right.sum() == 24
k = vstack([Table.read(DATA / f"J_MNRAS_455_4136_table{no}.ecsv")[["KIC", "P1", "P2", "e2"]] for no in (3, 4, 6, 7)],
           metadata_conflicts="silent")

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.3, "font.family": "DejaVu Sans",
                     "mathtext.fontset": "dejavusans", "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                     "ytick.right": True, "axes.linewidth": .65, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.05), sharey=True, gridspec_kw={"wspace": .10})
ax = axs[0]
ax.scatter(col(g, "Per"), col(g, "ecc"), s=7, color=GREY, alpha=.65, lw=0, label=r"$\it{Gaia}$ triple candidates (403)", zorder=1)
ax.scatter(col(k, "P2"), col(k, "e2"), s=13, facecolors="none", edgecolors=WINE, marker="s", lw=.65, label="Kepler timing triples (147)", zorder=2)
ax.scatter(col(g, "Per")[selected], col(g, "ecc")[selected], s=24, facecolors="none", edgecolors=OLIVE, lw=.85, label="Cool giant candidates (26)", zorder=3)
ax.errorbar(p2, e, xerr=pr, yerr=er, fmt="*", ms=8.5, mfc=INK, mec=INK, color=INK, elinewidth=.8, capthick=.7, capsize=1.5, zorder=10)
ax.plot([], [], "*", ms=8.5, color=INK, label="TYC 4444-1116-1 (RV)")
ax.set(xscale="log", xlim=(5, 7000), ylim=(-.025, 1.005), xlabel=r"Outer period $P_2$ [d]", ylabel=r"Outer eccentricity $e_2$")
ax.text(.035, .965, "(a)", ha="left", va="top", transform=ax.transAxes, fontsize=8)
ax.legend(loc="upper left", bbox_to_anchor=(.015, .90), frameon=False, handletextpad=.35, borderpad=.1, labelspacing=.3)
ax = axs[1]
ax.scatter(col(g, "radius_gspphot")[right], col(g, "ecc")[right], s=24, facecolors="none", edgecolors=OLIVE, lw=.85, label="Additional giant candidates (24)", zorder=2)
ax.scatter(lit["radius_rsun"], lit["e_outer"], s=18, color=WINE, marker="s", lw=0, label="Modelled evolved tertiaries (16)", zorder=3)
ax.errorbar(rad, e, xerr=rr, yerr=er, fmt="*", ms=8.5, mfc=INK, mec=INK, color=INK, elinewidth=.8, capthick=.7, capsize=1.5, zorder=10)
ax.set(xscale="log", xlim=(3.5, 50), xlabel=r"Radius [$R_\odot$]")
ax.text(.035, .965, "(b)", ha="left", va="top", transform=ax.transAxes, fontsize=8)
ax.legend(loc="upper left", bbox_to_anchor=(.015, .90), frameon=False, handletextpad=.35, borderpad=.1, labelspacing=.3)
for ax in axs:
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(which="major", length=3, width=.65, labelsize=7)
    ax.tick_params(which="minor", length=1.8, width=.5)
fig.subplots_adjust(left=.078, right=.985, bottom=.16, top=.97)
(HERE / "figures").mkdir(exist_ok=True)
fig.savefig(HERE / "figures" / "population_context.pdf")
fig.savefig(HERE / "figures" / "population_context.png", dpi=350)
