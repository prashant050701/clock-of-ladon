import json
from pathlib import Path

import numpy as np
from astropy.table import Table
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
src = HERE / "data" / "EPOCH_ASTROMETRY_Gaia_DR4_2261505172761087872_table0.ecsv"
nss = HERE / "data" / "nss_two_body_orbit.json"
stem = HERE / "figures" / "gaia_astrometry"
G = {q: (float(v) if isinstance(v, (int, float)) else v) for q, v in json.loads(nss.read_text())["rows"][0].items()}
P, E0, TPER, REF = G["period"], G["eccentricity"], G["t_periastron"], 2457936.875
rows = []
for kk, r in enumerate(Table.read(src, format="ascii.ecsv")):
    use = np.asarray(r["used_by_agis_al"], bool)
    t = 2455197.5 + (np.asarray(r["obs_time_tcb"], float) + float(r["obs_time_bary_corr"])) / 86400e9
    for j in np.flatnonzero(use):
        rows.append((kk, t[j], np.radians(r["scan_pos_angle"][j]), float(r["parallax_factor_al"]),
                     r["centroid_pos_al"][j], r["centroid_pos_error_al"][j]))
k, t, psi, fpl, w, sw = map(np.array, zip(*rows))
k = k.astype(int)
sig = np.hypot(sw, G["astrometric_jitter"])
s, c, dt = np.sin(psi), np.cos(psi), (t - REF) / 365.25


def xy(tt):
    M = 2 * np.pi * (tt - REF - TPER) / P
    Ea = M.copy()
    for _ in range(50):
        Ea = Ea - (Ea - E0 * np.sin(Ea) - M) / (1 - E0 * np.cos(Ea))
    return np.cos(Ea) - E0, np.sqrt(1 - E0 ** 2) * np.sin(Ea)


def wls(D, y):
    return np.linalg.lstsq(D / sig[:, None], y / sig, rcond=None)[0]


X, Y = xy(t)
p = wls(np.column_stack([s, c, fpl, s * dt, c * dt, c * X, s * X, c * Y, s * Y]), w)
A, B, F, Gt = p[5:]
pp, qq = np.hypot(A + Gt, B - F), np.hypot(A - Gt, B + F)
a0, inc = (pp + qq) / 2, np.degrees(np.arccos((pp - qq) / (pp + qq)))
assert abs(p[2] - G["parallax"]) < .03 and abs(a0 / G["semi_major_axis"] - 1) < .05 and abs(inc - G["inclination"]) < 2, (p[2], a0, inc)

i, om, Om = np.radians([G["inclination"], G["arg_periastron"], G["pos_ascending_node"]])
a = G["semi_major_axis"]
A = a * (np.cos(om) * np.cos(Om) - np.sin(om) * np.sin(Om) * np.cos(i))
B = a * (np.cos(om) * np.sin(Om) + np.sin(om) * np.cos(Om) * np.cos(i))
F = a * (-np.sin(om) * np.cos(Om) - np.cos(om) * np.sin(Om) * np.cos(i))
Gt = a * (-np.sin(om) * np.sin(Om) + np.cos(om) * np.cos(Om) * np.cos(i))
orb_e, orb_n = B * X + Gt * Y, A * X + F * Y
orb_al = orb_e * s + orb_n * c
D5 = np.column_stack([s, c, fpl, s * dt, c * dt])
d = w - D5 @ wls(D5, w - orb_al)
wt = 1 / sig ** 2
T = np.unique(k)
mean = lambda v: np.array([np.sum((v * wt)[k == j]) / np.sum(wt[k == j]) for j in T])
d_t, m_t, e_t = mean(d), mean(orb_al), np.array([np.sum(wt[k == j]) ** -.5 for j in T])
s_t, c_t, me, mn = mean(s), mean(c), mean(orb_e), mean(orb_n)
phase = ((mean(t) - REF - TPER) / P) % 1

WINE, TEAL, INK = "#882255", "#009988", "#222222"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "axes.linewidth": .7, "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "pdf.fonttype": 42})
MARK = dict(ms=3.5, mfc="white", mew=.8, elinewidth=.7, capsize=0)
fig = plt.figure(figsize=(7.1, 3.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.45], height_ratios=[2.3, 1], wspace=.3, hspace=.06)
ax = fig.add_subplot(gs[:, 0])
Xe, Ye = xy(REF + TPER + np.linspace(0, 1, 721) * P)
for j in range(len(T)):
    u, nrm = np.array([s_t[j], c_t[j]]), np.array([c_t[j], -s_t[j]])
    foot = np.array([me[j], mn[j]]) + (d_t[j] - m_t[j]) * u
    ax.plot(*(foot[:, None] + nrm[:, None] * np.array([-.25, .25])), color=WINE, lw=.7, alpha=.8, zorder=2,
            label="Single transits" if j == 0 else None)
ax.plot(B * Xe + Gt * Ye, A * Xe + F * Ye, color=TEAL, lw=1.4, zorder=3, label=r"$Gaia$ DR4 orbit")
xp, yp = xy(np.array([REF + TPER]))
ax.plot((B * xp + Gt * yp)[0], (A * xp + F * yp)[0], "o", color=TEAL, mfc="white", mew=1.2, ms=5, zorder=4)
ax.plot(0, 0, "+", color=INK, ms=8, zorder=4)
ax.set_aspect("equal")
ax.invert_xaxis()
ax.set_xlabel(r"$\Delta\alpha^{*}$ (mas)")
ax.set_ylabel(r"$\Delta\delta$ (mas)")
ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.0), frameon=False, handlelength=1.4, borderaxespad=.2)
b1, b2 = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
b1.plot(phase, m_t, "_", color=TEAL, ms=9, mew=1.6, zorder=2, label="Orbit projected on the scan")
b1.errorbar(phase, d_t, e_t, fmt="o", color=WINE, mec=WINE, **MARK, zorder=3, label="Transit means")
b1.set_ylabel("Along-scan offset (mas)")
b1.set_ylim(-1.65, 2.2)
b1.legend(loc="upper left", frameon=False, ncol=2, handlelength=1.2, columnspacing=1)
b1.tick_params(labelbottom=False)
b2.errorbar(phase, d_t - m_t, e_t, fmt="o", color=WINE, mec=WINE, **MARK, zorder=3)
b2.axhline(0, color=INK, lw=.7)
b2.set_ylabel("O$-$C (mas)")
b2.set_xlabel("Orbital phase (0 = periastron)")
for b in (b1, b2):
    b.set_xlim(-.02, 1.02)
for ext in ("pdf", "png"):
    fig.savefig(f"{stem}.{ext}", bbox_inches="tight", dpi=240)
print(json.dumps(dict(n_transits=int(len(T)), n_ccd=int(len(w)), rms_mas=float(np.std(d_t - m_t)),
                      chi2=float(np.sum(((d_t - m_t) / e_t) ** 2)), refit_plx=float(p[2]), refit_a0=float(a0), refit_i=float(inc))))
