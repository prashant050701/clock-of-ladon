import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

HERE = Path(__file__).parent
E2 = json.loads((HERE / "results" / "rv.json").read_text())["combined"]["parameters"]["eccentricity"][1]
M_A, M_B = 1.65, 1.88
NU_SHOW = np.radians(130.0)
WINE, TEAL, INK, MUTED = "#882255", "#009988", "#222222", "#666666"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "dejavuserif"})


def orbit(a, nu, omega=-np.pi / 2):
    r = a * (1 - E2**2) / (1 + E2 * np.cos(nu))
    return -r * np.sin(nu + omega), r * np.cos(nu + omega)


nu = np.linspace(0, 2 * np.pi, 721)
a_B = M_A / M_B
XA, YA = orbit(1.0, nu)
XB, YB = -np.array(orbit(a_B, nu))
xa, ya = orbit(1.0, NU_SHOW)
xb, yb = -np.array(orbit(a_B, NU_SHOW))

fig, ax = plt.subplots(figsize=(3.5, 2.3))
ax.set_aspect("equal")
ax.axis("off")
ax.plot(XA, YA, color=WINE, lw=1.2)
ax.plot(XB, YB, color=TEAL, lw=1.2, ls=(0, (4, 2)))
ax.plot([xa, xb], [ya, yb], color=MUTED, lw=0.6, ls=":")
ax.plot(0, 0, marker="+", color=INK, ms=7, mew=1.0)
ax.annotate("system barycentre", (0, 0), (-0.15, -1.02), color=INK, ha="center", va="top",
            fontsize=7, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=1, shrinkB=3))
ax.add_patch(Circle((xa, ya), 0.11, fc=WINE, ec=INK, lw=0.6, zorder=5))
ax.text(xa, ya + 0.17, "A: red giant", color=INK, ha="center", va="bottom", fontsize=8)
ax.add_patch(Circle((xb - 0.03, yb), 0.048, fc=TEAL, ec=INK, lw=0.5, zorder=5))
ax.add_patch(Circle((xb + 0.065, yb), 0.02, fc=TEAL, ec=INK, lw=0.5, zorder=5))
ax.text(xb + 0.13, yb - 0.08, "B = Ba + Bb\neclipsing pair,\n" + r"$P_1\simeq2.53$ d",
        color=INK, ha="left", va="top", fontsize=8)
ax.text(XB.max(), YB.max() + 0.12, "both outer orbits:\n" + r"$P_2\simeq418$ d", color=INK,
        fontsize=7.5, ha="right", va="bottom")
ax.set_xlim(XA.min() - 0.08, XB.max() + 0.35)
ax.set_ylim(YA.min() - 0.45, YA.max() + 0.42)
fig.tight_layout(pad=0.1)
(HERE / "figures").mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(HERE / "figures" / f"system_schematic.{ext}", dpi=300, bbox_inches="tight")
